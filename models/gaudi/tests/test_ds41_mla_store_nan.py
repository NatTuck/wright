"""DeepSeek-V4.1 window KV store: a non-finite latent must never reach the FP8 encoder.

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

The scale is read back as an **f32** (all four arena bytes, `isfinite`), never as one byte: byte 0 of a
little-endian f32 is 0x00 for inf, NaN and every power of two, so a one-byte comparison can never fail.

usage: pytest models/gaudi/tests/test_ds41_mla_store_nan.py -q
"""
from __future__ import annotations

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


def store(device, recipes, bad, T=1, PR=1024, NB=16, D=576):
    """One launch of the power-of-two window store with token 0's first latent element ``bad``; returns
    the latent row's 512 codes and the four bytes of the scale word (row 1, byte 0)."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32, U8

    g = Graph(device, f"t_ds41_mla_store_{T}")
    at = g.input("arena", (512, PR, NB), U8)
    g.node(
        "rg_mla_store_p2_f32",
        [
            at,
            g.input("rows", (8, T), I32),
            g.input("kn", (D, T), F32),
            g.input("ix_none", (128, T), BF16),
        ],
        [g.input("sink", (64, 1), I32)],
    )
    kn = np.zeros((T, D), np.float32)
    kn[0, 0] = bad
    kn[0, 1] = 1.0
    rows = np.full((T, 8), -1, np.int32)
    rows[:, 0] = 0  # the latent into row 0
    rows[:, 3] = 1  # its scale into row 1, byte 4 * 0
    rows[:, 4] = 0
    arrays = {
        "arena": np.zeros((NB, PR, 512), np.uint8),
        "sink": np.zeros((1, 64), np.int32),
        "rows": rows,
        "kn": kn,
        "ix_none": np.zeros((T, 128), np.uint16),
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
    return arena[0, 0].copy(), arena[0, 1, 0:4].copy()


@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_a_non_finite_latent_writes_no_nan_code(device, recipes, bad):
    """A latent of inf or NaN must store finite codes and a finite scale, not a page of 0x7F that every
    later request on the block decodes as NaN."""
    codes, scale_bytes = store(device, recipes, bad)
    n = int(np.count_nonzero(codes == 0x7F))
    print(f"\n{bad!r}: {n}/512 bytes are e4m3 0x7F; first 8 = {codes[:8].tolist()}; "
          f"scale bytes = {scale_bytes.tolist()}", flush=True)
    assert n == 0, (
        f"a latent of {bad} wrote {n} e4m3 0x7F (NaN) codes into the window page; "
        f"the first 8 bytes are {codes[:8].tolist()}"
    )
    scale = float(np.frombuffer(scale_bytes.tobytes(), np.float32)[0])
    assert np.isfinite(scale) and scale > 0.0, (
        f"a latent of {bad} wrote a non-finite row scale {scale!r} "
        f"(bytes {scale_bytes.tolist()}) into the window page"
    )
