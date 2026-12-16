"""The G-batched score recipe against G single-tile launches, bit-exact on the slab, at g in {1, 2, 8}.

index_score_g_graph (the rows arm's score: G tiles per launch, each tile's qacc_o writing a graph-local (C, T)
that ix_tile_place copies into its row range of the (kvis, T) slab) must produce EXACTLY the slab that G
launches of index_score_graph produce (the chain's own per-tile score, each into a standalone (C, T) tile that
the test lays into the same slab). Inputs are the shared index_fixtures: a real fp4 arena, real gslot records.

RED control: a gb table whose lane 0 starts at tile 1 shifts every tile's row range by C -- the slab must
disagree.
"""

import numpy as np
import pytest
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L


def _gb_table(device, g, first_tile, C):
    """The step's per-tile gb table: 64 i32 a tile, lane 0 = the tile's first key = tile * C."""
    a = np.zeros((g * 64,), np.int32)
    for j in range(g):
        a[j * 64] = (first_tile + j) * C
    return _malloc_upload(device, a)


def _slab_single(device, recipes, fx, g):
    """The reference: g launches of the single-tile score into big[:, i*C:(i+1)*C]."""
    T, S, C, NB, qb, P, pages = fx["T"], fx["S"], fx["C"], fx["NB"], fx["qb"], fx["P"], fx["pages"]
    gscore = L.index_score_graph(device, fx["d"], T, S, C, NB, C, query_block=qb, parts=P, cpages=pages)
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    big = _malloc_upload(device, np.zeros((T, g * C), np.float32))
    snk = _malloc_upload(device, np.zeros((g * P, 64), np.int32))
    rc = recipes.compile(gscore)
    bg = np.zeros((T, g * C), np.float32)
    for i in range(g):
        b = {**fx["addr"], "ix_score": tile, "ix_slots": fx["rec"] + 4 * L.IX_SLOT_STRIDE * S * i, "ix_sink": snk + 256 * i}
        for n in rc.persistent:
            rc.bind(n, b[n])
        rc.launch()
        device.sync()
        bg[:, i * C:(i + 1) * C] = device.d2h(tile, (T, C), np.float32)
    gscore.destroy()
    device.free(tile)
    device.free(big)
    device.free(snk)
    return bg


@pytest.mark.parametrize("g", [1, 2, 8], ids=["g1", "g2", "g8"])
def test_score_g_graph_gate(index_fixtures, g):
    device, recipes = None, None
    fx = index_fixtures(g)
    try:
        device, recipes = fx["device"], fx["recipes"]
        T, S, C, KT = fx["T"], fx["S"], fx["C"], fx["KT"]
        want = _slab_single(device, recipes, fx, g)

        gg = L.index_score_g_graph(device, fx["d"], T, S, C, fx["NB"], g, kvis=KT,
                                   query_block=fx["qb"], cpages=fx["pages"])
        slab = _malloc_upload(device, np.zeros((T, KT), np.float32))
        sinks = []
        gbs = _gb_table(device, g, 0, C)  # tile j's gb lane 0 = j * C (the runtime row offset)
        b = {**fx["addr"], "ix_score": slab}
        for j in range(g):
            b[f"ix_s{j}.p0"] = fx["rec"] + 4 * L.IX_SLOT_STRIDE * S * j
            b[f"ix_gb{j}"] = gbs + 256 * j
            sinks.append(_malloc_upload(device, np.zeros((1, 64), np.int32)))
            b[f"ix_sink{j}"] = sinks[-1]
            sinks.append(_malloc_upload(device, np.zeros((1, 64), np.int32)))
            b[f"ix_psink{j}"] = sinks[-1]
        rc = recipes.compile(gg)
        for n in rc.persistent:
            rc.bind(n, b[n])
        rc.launch()
        device.sync()
        got = device.d2h(slab, (T, KT), np.float32)
        m = float(np.abs(got - want).max())
        print(f"\nSCORE_G_GATE g={g}: max|diff|={m:.3e} (0 = bit-exact); launches {g} -> 1", flush=True)
        assert m == 0.0, f"G-batched slab disagrees with {g} single-tile launches: {m}"
        for s_ in sinks:
            device.free(s_)
        device.free(slab)
        gg.destroy()
    finally:
        if device is not None:
            fx["free"]()


@pytest.mark.parametrize("g", [2], ids=["g2"])
def test_score_g_graph_gate_RED(index_fixtures, g):
    """first_tile=1 in the gb table shifts every tile's row range by C: the slab MUST differ. If this passes,
    the gate is blind."""
    fx = index_fixtures(g)
    device, recipes = fx["device"], fx["recipes"]
    try:
        T, S, C, KT = fx["T"], fx["S"], fx["C"], fx["KT"]
        want = _slab_single(device, recipes, fx, g)
        gg = L.index_score_g_graph(device, fx["d"], T, S, C, fx["NB"], g, kvis=KT,
                                   query_block=fx["qb"], cpages=fx["pages"])
        slab = _malloc_upload(device, np.zeros((T, KT), np.float32))
        sinks = []
        gbs = _gb_table(device, g, 1, C)  # first_tile=1: the gb binding shifts every tile by C
        b = {**fx["addr"], "ix_score": slab}
        for j in range(g):
            b[f"ix_s{j}.p0"] = fx["rec"] + 4 * L.IX_SLOT_STRIDE * S * j
            b[f"ix_gb{j}"] = gbs + 256 * j
            sinks.append(_malloc_upload(device, np.zeros((1, 64), np.int32)))
            b[f"ix_sink{j}"] = sinks[-1]
            sinks.append(_malloc_upload(device, np.zeros((1, 64), np.int32)))
            b[f"ix_psink{j}"] = sinks[-1]
        rc = recipes.compile(gg)
        for n in rc.persistent:
            rc.bind(n, b[n])
        rc.launch()
        device.sync()
        got = device.d2h(slab, (T, KT), np.float32)
        m = float(np.abs(got - want).max())
        print(f"\nSCORE_G_GATE_RED g={g} first_tile=1: max|diff|={m:.3e} (must be nonzero)", flush=True)
        assert m != 0.0, "RED control: a shifted gb produced the reference slab -- the gate cannot see placement"
        for s_ in sinks:
            device.free(s_)
        device.free(slab)
        gg.destroy()
    finally:
        fx["free"]()
