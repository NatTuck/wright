"""The decode rows arm == one-pass full selection, bit-exact (query_block 1, slots T, stride-8 records).

Decode's index path now runs the rows arm: ``index_score_g_graph`` scores g key tiles a recipe (dep-chained
staging, each tile's ``(C, T)`` score placed into its row range of a persistent ``(kvis, T)`` slab by
``ix_tile_place``), then ONE plain one-pass selection (``index_select_plain_graph``) over the slab -- no
running set, no per-tile merge chain. This gate compares the listing (``ix_list``/``ix_lslots``) with the
one-pass selection over a full ``(KT, T)`` score buffer built tile by tile from the same arena/queries/
weights, at T=1 and T=4 (query_block 1, S = T slots, the gslot's stride-8 records as ``ix_rec_stride``
gives them at decode). RED control: perturbing one query must change the listing.

The model's decode wiring is ``rows_arm_graphs`` (kvis = ix_chunks(r)*INDEX_KEYS, one recipe per group SIZE g,
query_block = Shape.qb = 1, cols = T, the tile's row offset a runtime binding: ix_gb{j} = the step's
per-tile ix{r}.gb table) and ``row_ops`` (the plain ``ixr_sel``: the prefilter is prefill-only until a tie
differential proves its 576-block superset identical on a decode slab).

The pattern covers the visibility edges: a full column, vis = 0 (a 1-token prompt at a ratio-2 layer: every
slot live=0, the tiles unwritten, the selection emits group -1 and count 0), vis < INDEX_TOP (100: every
visible key listed, the threshold 1 path), and a partial tail (5000).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/include/habanalabs/synapse_api.h"), reason="needs SDK"
)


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


def _malloc_upload(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


def _dims():
    return L.Dims(
        hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64, experts=4,
        top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0, route_scale=1.5, ranks=1,
    )  # fmt: skip


def _run(device, recipes, graph, bind):
    rc = recipes.compile(graph)
    for n in rc.persistent:
        rc.bind(n, bind[n])
    rc.launch()
    device.sync()


def _fixture(device, recipes, rng, T, B, pattern):
    """Arena (fp4 index keys), page table, stride-8 slot records (gslot), queries; returns the addresses."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    d = _dims()
    C, ID, IH = 2048, L.INDEX_DIM, L.INDEX_HEADS
    S, qb = T, 1
    stride = -(-T // 8) * 8  # model.ix_rec_stride(Shape(T, False)): query blocks rounded to 8
    KT = B * C
    W = IH * T
    PR, NB, PAIR = 1024, 16, 97
    pages = KT // 128
    vis = np.minimum(np.resize(np.array(pattern, np.int32), T), KT).astype(np.int32)
    pos = vis - 1
    blk = np.zeros((T, 2), np.int32)
    blk[:, 0] = pos
    blk[:, 1] = vis
    ixkeys = rng.standard_normal((KT, ID)).astype(np.float32)
    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    loff = np.zeros(64, np.int32)
    q8 = rng.integers(0, 0x78, (W, ID), dtype=np.uint8)
    q8 = np.where(rng.integers(0, 2, (W, ID)), q8 | 0x80, q8).astype(np.uint8)
    ix_w = rng.uniform(0.2, 1.0, (T, IH)).astype(np.float32)

    gstore = Graph(device, "t_rows_store")
    gstore.node(
        "rg_ds_store_f4_f32",
        [gstore.input("arena", (512, PR, NB), U8), gstore.input("rows", (8, KT), I32),
         gstore.input("lat", (512, KT), F32), gstore.input("ix", (ID, KT), F32)],
        [gstore.input("sink", (64, 1), I32)],
    )  # fmt: skip
    sa = {
        n: _malloc_upload(device, a)
        for n, a in {
            "arena": np.zeros((NB, PR, 512), np.uint8),
            "sink": np.zeros((1, 64), np.int32),
            "rows": rows,
            "lat": np.zeros((KT, 512), np.float32),
            "ix": np.ascontiguousarray(ixkeys),
        }.items()
    }
    _run(device, recipes, gstore, sa)
    arena = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    gstore.destroy()

    # the slot records: one group a tile (tp=1), stride-8 record columns (ix_rec_stride at decode)
    gslot = L.index_gslot_graph(device, d, T, stride, 1, 1, T, qb, 1, B, C, L.INDEX_RUN, 128)
    rec = _malloc_upload(device, np.zeros((B * stride * L.IX_SLOT_STRIDE,), np.int32))
    gb = _malloc_upload(device, np.zeros((B, 64), np.int32))
    blk_a = _malloc_upload(device, blk)
    _run(device, recipes, gslot, {"blk": blk_a, "ix_rec": rec, "ix_gbase": gb})
    gslot.destroy()
    device.free(blk_a)

    common = {
        "arena": arena,
        "cmp_blocks": cmp_blocks,
        "cmp_loff": loff,
        "ix_q8": np.ascontiguousarray(q8),
        "ix_qs": np.ones(W, np.float32),
        "ix_w": ix_w,
        "ix_vis": vis,
        "dep": np.zeros(64, np.float32),
    }
    addr = {n: _malloc_upload(device, a) for n, a in common.items()}
    addr["ix_cbase"] = rec  # a device address (the slot-record table), not an upload
    addr["q8"] = q8
    return d, addr, rec, gb, stride, KT, pages, NB, S, qb, vis


@pytest.mark.parametrize("T", [1, 4], ids=["T1", "T4"])
def test_decode_rows_arm_matches_one_pass_selection(device, recipes, T):
    """The rows arm's two-recipe (g=8 + tail) slab selection == the one-pass selection over the full slab."""
    rng = np.random.default_rng(31 + T)
    B = 10  # 8-tile group + a 2-tile tail: the model's score_groups at a 200k ratio-2 layer
    pattern = [B * 2048, 0, 100, 5000, B * 2048 - 1, 3000, 1500, B * 2048 - 200]
    d, addr, rec, gb, stride, KT, pages, NB, S, qb, vis = _fixture(
        device, recipes, rng, T, B, pattern
    )
    C = 2048
    kvis = B * C
    slab = _malloc_upload(device, np.zeros((T, kvis), np.float32))
    lst = _malloc_upload(device, np.zeros((T, L.INDEX_RUN), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    thr = _malloc_upload(device, np.zeros((T, 64), np.int32))
    sinks = [_malloc_upload(device, np.zeros((1, 64), np.int32)) for _ in range(2 * B)]
    big = _malloc_upload(device, np.zeros((T, KT), np.float32))
    lst_r = _malloc_upload(device, np.zeros((T, L.INDEX_RUN), np.int32))
    lsl_r = _malloc_upload(device, np.zeros((T, 8), np.int32))
    tile = _malloc_upload(device, np.zeros((T, C), np.float32))
    q8_new = None

    def rows_arm(q8_addr):
        for k, g in ((0, 8), (1, 2)):
            graph = L.index_score_g_graph(
                device, d, T, S, C, NB, g, kvis=kvis, query_block=qb, cpages=pages, cols=T,
            )  # fmt: skip
            bind = {**addr, "ix_score": slab, "ix_q8": q8_addr}
            for j in range(g):
                tt = k * 8 + j
                bind[f"ix_s{j}.p0"] = rec + 4 * L.IX_SLOT_STRIDE * stride * tt
                bind[f"ix_gb{j}"] = gb + 256 * tt
                bind[f"ix_sink{j}"] = sinks[2 * tt]
                bind[f"ix_psink{j}"] = sinks[2 * tt + 1]
            _run(device, recipes, graph, bind)
            graph.destroy()
        sel = L.index_select_plain_graph(device, d, T, kvis)
        _run(device, recipes, sel, {**addr, "ix_score": slab, "ix_list": lst, "ix_lslots": lsl,
                                    "ix_thr_out": thr})
        sel.destroy()
        return device.d2h(lst, (T, L.INDEX_RUN), np.int32), device.d2h(lsl, (T, 8), np.int32)

    try:
        got, got_slots = rows_arm(addr["ix_q8"])
        # the oracle: each tile's score from index_score_graph (the chain's own body) into a full (KT, T)
        # buffer, then the same one-pass selection over it
        gscore = L.index_score_graph(device, d, T, S, C, NB, C, query_block=qb, parts=1, cpages=pages)
        bg = np.zeros((T, KT), np.float32)
        for i in range(B):
            _run(device, recipes, gscore, {**addr, "ix_slots": rec + 4 * L.IX_SLOT_STRIDE * stride * i,
                                           "ix_score": tile, "ix_sink": sinks[0]})
            bg[:, i * C:(i + 1) * C] = device.d2h(tile, (T, C), np.float32)
        device.h2d(big, np.ascontiguousarray(bg))
        gfull = L.index_select_plain_graph(device, d, T, KT)
        _run(device, recipes, gfull, {**addr, "ix_score": big, "ix_list": lst_r, "ix_lslots": lsl_r,
                                      "ix_thr_out": thr})
        want = device.d2h(lst_r, (T, L.INDEX_RUN), np.int32)
        want_slots = device.d2h(lsl_r, (T, 8), np.int32)
        for c in range(T):
            n = int(want_slots[c, 4])
            assert n == min(int(vis[c]), L.INDEX_RUN), (T, c, n, int(vis[c]))
            assert int(got_slots[c, 4]) == n, (T, c, got_slots[c, 4], n)
            if vis[c] == 0:
                # no visible key: the listing record carries group -1 (nothing listed)
                assert int(got_slots[c, 0]) == -1 and int(want_slots[c, 0]) == -1, (
                    T, c, got_slots[c], want_slots[c])
                continue
            a, b = got[c, :n].tolist(), want[c, :n].tolist()
            assert a == b, (T, c, a[:12], b[:12], len(set(a) ^ set(b)))
        # RED control: zero every query -- the listing must change for a column that sees keys (the
        # comparison is not vacuous)
        q8 = addr["q8"].copy()
        q8[: 32 * T][:] = 0  # all heads of all columns
        q8_new = _malloc_upload(device, q8)
        got2, slots2 = rows_arm(q8_new)
        assert vis[0] > 0, (T, "column 0 must see keys for the RED control")
        assert got2[0, : int(slots2[0, 4])].tolist() != got[0, : int(got_slots[0, 4])].tolist(), (
            "perturbing every query left the listing unchanged"
        )
        gfull.destroy()
        gscore.destroy()
    finally:
        if q8_new is not None:
            device.free(q8_new)
        addrs = [v for k, v in addr.items() if k != "q8"]  # q8 is the numpy copy, not an address
        for a in {slab, lst, lsl, thr, big, lst_r, lsl_r, tile, rec, gb, *sinks, *addrs}:
            device.free(a)
