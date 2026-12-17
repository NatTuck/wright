"""ds_ix_decs (the index dequant) == mx4_decs on the same inputs, byte for byte.

WHY. mx4_dec.c's unit is 2048 elements along dim 0 (`geom_mx4`: is[0] = ceil(dim0 / 2048)); the index dequant
is `dec (128, C * Sp)` -- dim 0 is INDEX_DIM = 128 -- so rg_mx4_decs_f32 decoded a full 2048-element unit per
key and stored only the first 128 rows (16x the work), and read a 256-byte scale chunk for a key that has 4
scale bytes. Measured at 58a4c8d: index_score 89 us for 2.1 MB out, chain 15 us a tile.

`ds_ix_decs` decodes the 128 rows of each key directly (4 blocks of 32, 4 keys a member). The gate is a
differential one: same codes/scales/ktab through both kernels, the fp8 bytes must be identical (the table,
the per-key k clamp and the sign/zero masks are mx4_dec.c's own).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/include/habanalabs/synapse_api.h"), reason="needs SDK")

DIM = 128


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as e:
        pytest.skip(f"no card: {e}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def _upload(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


def _decode(device, recipes, guid: str, M: int, codes, scales, ktab, ids=None):
    """One launch of the dequant: codes (64, M) u8, scales (4, M) u8, ktab (M,) i32 -> out (128, M) f8."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F8, I32, U8

    g = Graph(device, f"t_{guid}_{M}")
    ins = [g.input("codes", (DIM // 2, M), U8), g.input("scales", (DIM // 32, M), U8)]
    if ids is not None:
        ins += [g.input("ids", (M,), I32)]
    ins += [g.input("ktab", (M,), I32)]
    out = g.input("out", (DIM, M), F8)
    if ids is None:
        g.node("rg_ds_ix_decs_f32", ins, [out])
    else:
        g.node("rg_mx4_decs_f32", ins, [out], b"\x00" * 8)  # R = 0, u0 = 0
    b = {
        "codes": _upload(device, codes),
        "scales": _upload(device, scales),
        "ktab": _upload(device, ktab),
        "out": _upload(device, np.zeros((M, DIM), np.uint8)),
    }
    if ids is not None:
        b["ids"] = _upload(device, ids)
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, b[n])
    rec.launch()
    device.sync()
    got = device.d2h(b["out"], (M, DIM), np.uint8).T  # device (128, M) == numpy (M, 128) view
    for a in b.values():
        device.free(a)
    g.destroy()
    return got


@pytest.mark.parametrize("M", [64, 2048, 16384], ids=["M64", "M2048", "M16384"])
def test_ix_decs_matches_mx4_decs(device, recipes, M):
    rng = np.random.default_rng(7 + M)
    codes = rng.integers(0, 256, (DIM // 2, M), dtype=np.uint8)
    scales = rng.integers(120, 136, (DIM // 32, M), dtype=np.uint8)
    # the gather's k: max block scale - 132, floored at 6 - 132
    maxS = scales.max(axis=0).astype(np.int32)
    maxS = np.maximum(maxS, 6)
    ktab = (maxS - 132).astype(np.int32)
    want = _decode(device, recipes, "mx4_decs", M, codes, scales, ktab, ids=np.arange(M, dtype=np.int32))
    got = _decode(device, recipes, "ds_ix_decs", M, codes, scales, ktab)
    assert np.array_equal(got, want), (
        M, "differ at", int(np.argwhere(got != want)[0, 0]), "cols",
        np.flatnonzero((got != want).any(axis=0))[:8].tolist())


def test_ix_decs_matches_mx4_decs_edge_k(device, recipes):
    """k outside the normal range: the clamp branches (bs < 0, bs > 255) must land the same bytes."""
    M = 256
    rng = np.random.default_rng(11)
    codes = rng.integers(0, 256, (DIM // 2, M), dtype=np.uint8)
    scales = rng.integers(0, 256, (DIM // 32, M), dtype=np.uint8)
    ktab = np.array([-400, -200, -132, -10, 0, 6, 50, 100, 130, 140, 141, 142, 200] * 20, dtype=np.int32)[:M]
    want = _decode(device, recipes, "mx4_decs", M, codes, scales, ktab, ids=np.arange(M, dtype=np.int32))
    got = _decode(device, recipes, "ds_ix_decs", M, codes, scales, ktab)
    assert np.array_equal(got, want)
