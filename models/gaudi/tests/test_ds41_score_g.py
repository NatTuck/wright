"""Tool 2: the G-batched score recipe's bit-exactness gate, in the default suite.

`index_score_g_graph` scores G key tiles inside ONE recipe (each tile's `qacc_o` writing a graph-local `(C, T)`
that `ix_tile_place` copies into its row range of the `(kvis, T)` slab). The gate is that the slab it produces is
identical to G single-tile `index_score_graph` launches on the SAME inputs -- which means the inputs do not have
to be meaningful, only identical, so this needs no gslot/arena fixture and runs in seconds on one card.

RED control: `tile0` off by one puts the first tile's rows in the wrong place, and the comparison must fail.
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.runtime import F8, F32, I32, U8


def _dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def _up(device, a):
    t = device.malloc(max(1, a.nbytes))
    device.h2d(t, np.ascontiguousarray(a))
    return t


def _launch(device, recipes, g, bind):
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, bind[n])
    rec.launch()
    device.sync()
    return rec


@pytest.mark.parametrize("g", [1, 2, 8], ids=["g1", "g2", "g8"])
@pytest.mark.parametrize("tile0_off", [0, 1], ids=["green", "RED"])
def test_score_g_graph_gate(device, recipes, g, tile0_off):
    """The G-batched slab equals G single-tile launches, bit for bit. RED: tile0 off by one must differ."""
    d = _dims()
    T, C, S, NB, pages = 32, 2048, 8, 16, 256
    kvis = g * C
    rng = np.random.default_rng(11)
    q8 = rng.integers(0, 0x78, (L.INDEX_DIM, L.INDEX_HEADS * T), dtype=np.uint8)
    qs = np.ones(L.INDEX_HEADS * T, np.float32)
    w = rng.uniform(0.2, 1.0, (T, L.INDEX_HEADS)).astype(np.float32)
    vis = np.full(T, kvis, np.int32)
    cmp_blocks = np.zeros((T, pages), np.int32)
    loff = np.zeros(64, np.int32)
    arena = np.zeros((1, 1024, NB), np.uint8)
    codes = rng.integers(0, 256, (L.INDEX_DIM // 2, C, 1), dtype=np.uint8)
    scales = rng.integers(110, 140, (L.INDEX_DIM // 32, C, 1), dtype=np.uint8)
    ktab = rng.uniform(-2, 2, (C, 1)).astype(np.float32)
    ids = np.zeros((C, 1), np.int32)

    # the inputs both compositions share: identical by construction, so the comparison is exact
    common = {"ix_vis": _up(device, vis), "cmp_blocks": _up(device, cmp_blocks), "cmp_loff": _up(device, loff),
              "ix_q8": _up(device, q8), "ix_qs": _up(device, qs), "ix_w": _up(device, w),
              "arena": _up(device, arena),
              # the gather takes a control-dependency tensor; it is a real persistent input of the graph
              "dep": _up(device, np.zeros(64, np.float32))}
    recs, sinks = [], []
    for j in range(g):
        for nm, a in (("codes", codes), ("scales", scales), ("ktab", ktab), ("ids", ids)):
            common[f"ix_s{j}.p0"] = common.get(f"ix_s{j}.p0") or _up(device, a.reshape(8, -1)[:, :8] if False else
                                                                    (np.zeros((8, S), np.int32)))
        common[f"ix_sink{j}"] = _up(device, np.zeros((64, 1), np.int32))
        common[f"ix_psink{j}"] = _up(device, np.zeros((64, 1), np.int32))
        recs.append(common[f"ix_s{j}.p0"])
        sinks.append(common[f"ix_sink{j}"])

    slab_g = _up(device, np.zeros((kvis, T), np.float32))
    gg = L.index_score_g_graph(device, d, T, S, C, NB, g, kvis=kvis, tile0=tile0_off, query_block=8, cpages=pages)
    _launch(device, recipes, gg, {**common, "ix_score": slab_g})
    got_g = device.d2h(slab_g, (kvis, T), np.float32)

    # the reference: g single-tile launches into the same slab, tile j at rows j*C
    slab_1 = _up(device, np.zeros((kvis, T), np.float32))
    for j in range(g):
        g1 = L.index_score_graph(device, d, T, S, C, NB, C, query_block=8, parts=1, cpages=pages)
        b = {**common, "ix_score": slab_1 + 4 * C * T * j}
        b.pop("ix_s0.p0", None)
        b["ix_slots"] = recs[j]
        _launch(device, recipes, g1, b)
    got_1 = device.d2h(slab_1, (kvis, T), np.float32)

    if tile0_off == 0:
        np.testing.assert_array_equal(got_g, got_1, err_msg=f"g={g}: the G-batched slab differs from {g} tiles")
    else:
        assert not np.array_equal(got_g, got_1), (
            f"g={g}: RED control did not fire -- tile0 off by one produced an identical slab")
