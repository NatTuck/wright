"""DeepSeek-V4.1 window KV store: a non-finite input must never reach the FP8 encoder.

`mla_store` writes a chunk's window keys into the **shared** arena through the FP8 encoder with no
guard. e4m3 `0x7F` is the NaN code, and this store writes a whole 128-row window page from one chunk,
so a single non-finite residual leaves a page of NaN codes behind that every later request reusing the
block decodes as NaN -- all-NaN logits, and the sampler's documented answer for an all-NaN column is
token 0, which is exactly the BOS storm of #8.

The dumped arena that closed #8 held **66 page-aligned 65,536-byte runs of 0x7F** (128 rows x 512 bytes
= exactly one window page) at layer offsets 21..42 of one slab, written by the one request whose
residual went non-finite at layer 20; every later request that landed on those pages collapsed to token
0. The latent store (`ds_store_f4`) clamps its scale and could not do this. This store had no guard at
all, and the scale is as dangerous as the values: `token_scale(NaN)` is 1e-30, because `max_b` is
`x >= y ? x : y` so NaN loses, which makes `inv` enormous and a finite product can still overflow;
an `inf` max makes the scale itself non-finite and poisons the scale word.

So the store saturates, as the manual's "saturate at 240, not 448" says: the row max is made finite
(NaN -> 0, inf -> 1e30) and each stored product is clamped to +/-240. `v_f32_max_b(NaN, -240)` is
-240, so the clamp is also the NaN guard.

Three things this file pins, because the change is to a **shared** kernel:

  * the poison set is the whole e4m3 E=15 bin (**0x78..0x7F** and 0xF8..0xFF, manual ch3 SS3.4), not
    just 0x7F: a "saturate at 448" regression writes 0x7E and would pass a 0x7F-only check;
  * all three guarded sites are exercised -- the latent store, and the index store's **partial** 128-byte
    store (`mla_store_i8.c`, the `#ifdef IX8` branch), which a latent-only test never reaches;
  * a **finite** latent is byte-identical before and after the clamp, which is the real risk of touching
    this kernel at all.

The scale is read back as an **f32** (all four arena bytes, `isfinite`), never as one byte: byte 0 of a
little-endian f32 is 0x00 for inf, NaN and every power of two, so a one-byte comparison can never fail.

usage: pytest models/gaudi/tests/test_ds41_mla_store_nan.py -q
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

# e4m3 bytes the DEVICE decodes as inf/NaN: the whole E=15 bin, both signs.
POISON = np.array([*range(0x78, 0x80), *range(0xF8, 0x100)], np.uint8)

PR, NB = 1024, 16


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def finite_latent() -> np.ndarray:
    """A deterministic, finite latent spanning a wide range, with both clamp bounds and zeros in it."""
    rng = np.random.default_rng(7)
    lat = (rng.standard_normal(512) * np.exp2(rng.integers(-10, 11, 512))).astype(np.float32)
    lat[0] = 240.0  # the largest value the store may write
    lat[1] = -240.0
    lat[2] = 1e-8
    lat[3] = 0.0
    lat[4] = -0.0
    lat[5] = np.float32(2.5e6)  # the row max, so the scale lands mid-bin
    return lat


def store(device, recipes, *, node, rows, kn, ix, T=1, d=576, arena_rows=512):
    """One launch of a store kernel; returns the arena as (NB, PR, 512) bytes."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32, U8

    g = Graph(device, f"t_ds41_mla_store_{node}")
    at = g.input("arena", (512, PR, NB), U8)
    g.node(
        node,
        [
            at,
            g.input("rows", (8, T), I32),
            g.input("kn", (d, T), F32),
            g.input("ix", (128, T), F32 if node.endswith("i8_f32") else BF16),
        ],
        [g.input("sink", (64, 1), I32)],
    )
    arrays = {
        "arena": np.zeros((NB, PR, 512), np.uint8),
        "sink": np.zeros((1, 64), np.int32),
        "rows": rows,
        "kn": kn,
        "ix": ix,
    }
    addr = {}
    recipe = recipes.compile(g)
    try:
        for name, a in arrays.items():
            addr[name] = device.malloc(max(a.nbytes, 256))
            device.h2d(addr[name], np.ascontiguousarray(a))
            recipe.bind(name, addr[name])
        recipe.launch()
        device.sync()
        arena = device.d2h(addr["arena"], (NB, PR, 512), np.uint8)
    finally:
        for a in addr.values():
            device.free(a)
        g.destroy()
    return arena


def latent_arrays(bad):
    """Token 0's first latent element set to `bad`; its 512 codes go to row 0, its scale to row 1 byte 0."""
    kn = np.zeros((1, 576), np.float32)
    kn[0, 0] = bad
    kn[0, 1] = 1.0
    rows = np.full((1, 8), -1, np.int32)
    rows[0, 0] = 0  # the latent into row 0
    rows[0, 3] = 1  # its scale into row 1
    rows[0, 4] = 0  # at byte 4 * 0
    return rows, kn, np.zeros((1, 128), np.uint16)


def index_arrays(bad):
    """Token 0's first index key set to `bad`; its 128 codes go to row 0 (unit 0), its scale to row 1."""
    ix = np.zeros((1, 128), np.float32)
    ix[0, 0] = bad
    ix[0, 1] = 1.0
    rows = np.full((1, 8), -1, np.int32)
    rows[0, 2] = 0  # the index key into unit 0 (row 0, bytes 0..127)
    rows[0, 5] = 1  # its scale into row 1
    rows[0, 6] = 0  # at byte 4 * 0
    return rows, np.zeros((1, 512), np.float32), ix


def assert_no_poison(codes, scale_bytes, what, bad):
    """No stored byte may be in the e4m3 E=15 bin, and the scale word must read back finite and positive."""
    poisoned = np.isin(codes, POISON)
    n = int(np.count_nonzero(poisoned))
    assert n == 0, (
        f"{what} of {bad} wrote {n} byte(s) the device decodes as inf/NaN "
        f"(0x78..0x7F / 0xF8..0xFF): {sorted(set(codes[poisoned].tolist()))}; "
        f"the first 8 bytes are {codes[:8].tolist()}"
    )
    scale = float(np.frombuffer(scale_bytes.tobytes(), np.float32)[0])
    assert np.isfinite(scale) and scale > 0.0, (
        f"{what} of {bad} wrote a non-finite row scale {scale!r} "
        f"(bytes {scale_bytes.tolist()}) into the window page"
    )


@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_a_non_finite_latent_writes_no_poison_code(device, recipes, bad):
    """The latent store: a page of 0x7F that every later request on the block decodes as NaN."""
    rows, kn, ix = latent_arrays(bad)
    arena = store(device, recipes, node="rg_mla_store_p2_f32", rows=rows, kn=kn, ix=ix)
    codes, scale_bytes = arena[0, 0].copy(), arena[0, 1, 0:4].copy()
    print(f"\nlatent {bad!r}: {codes[:8].tolist()} scale {scale_bytes.tolist()}", flush=True)
    assert_no_poison(codes, scale_bytes, "a latent", bad)


@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_a_non_finite_index_key_writes_no_poison_code(device, recipes, bad):
    """The index store's partial 128-byte path (`#ifdef IX8`): same clamp, a different store width."""
    rows, kn, ix = index_arrays(bad)
    arena = store(device, recipes, node="rg_mla_store_i8_f32", rows=rows, kn=kn, ix=ix, d=512)
    codes, scale_bytes = arena[0, 0, 0:128].copy(), arena[0, 1, 0:4].copy()
    print(f"\nindex key {bad!r}: {codes[:8].tolist()} scale {scale_bytes.tolist()}", flush=True)
    assert_no_poison(codes, scale_bytes, "an index key", bad)


# What 953a08b's UNCLAMPED kernel wrote for `finite_latent()` -- 512 codes, then the 4-byte scale word.
# Recorded ONCE, from the base kernel (a commit of this tree with `kernels/mla_store.c` at 953a08b), and
# pasted here rather than regenerated: on this branch the unclamped kernel does not exist, and a test that
# rebuilt its own reference from the code under test would be decoration. The clamped kernel reproduces
# these bytes exactly, which is the property being locked in -- the saturation is a no-op on finite input.
FINITE_CODES_SHA256 = "b7ac263580060cf870c2707f63311733255cec1652b944f8becf85a730cd7287"
FINITE_SCALE = bytes.fromhex("00008046")  # 16384.0: the p2 kernel's power-of-two scale for this latent


def test_a_finite_latent_stores_the_same_bytes_as_the_unclamped_kernel(device, recipes):
    """Byte-identity on finite input: the saturation must not move a single code or the scale."""
    kn = np.zeros((1, 576), np.float32)
    kn[0, :512] = finite_latent()
    rows = np.full((1, 8), -1, np.int32)
    rows[0, 0] = 0
    rows[0, 3] = 1
    rows[0, 4] = 0
    arena = store(device, recipes, node="rg_mla_store_p2_f32", rows=rows, kn=kn,
                  ix=np.zeros((1, 128), np.uint16))  # fmt: skip
    codes, scale_bytes = arena[0, 0].copy(), arena[0, 1, 0:4].copy()
    digest = hashlib.sha256(codes.tobytes()).hexdigest()
    print(f"\nfinite latent: {len(set(codes.tolist()))} distinct codes, sha256 {digest}, "
          f"scale {scale_bytes.tobytes().hex()}", flush=True)
    assert digest == FINITE_CODES_SHA256, (
        "the clamp changed the stored codes for a finite latent: "
        f"sha256 {digest} != {FINITE_CODES_SHA256}"
    )
    assert scale_bytes.tobytes() == FINITE_SCALE, (
        f"the clamp changed the scale word: {scale_bytes.tobytes().hex()} != {FINITE_SCALE.hex()}"
    )
