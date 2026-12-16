"""The sparse decode arm's candidate gather (ix_cgather_f4) and its listing.

cand_list holds NATURAL block indices (the bmax chain's ds_ix_bmax_nat order: block b's keys are positions
8b..8b+7).  ix_cgather_f4 used to transpose the block index (swapping bits 0-2 with 3-5), so the sparse arm
scored a scrambled set of blocks at long-context decode (user layers 24/28/32/36, vis > 16384 keys).  These
gates pin the fixed convention:
  * test_ix_cgather_f4_gathers_the_natural_blocks: cpos == 8*b + e and the gathered codes/scales/sk/ktab are
    the arena bytes at those positions;
  * test_the_sparse_listing_equals_the_exact_candidate_top512: sel[user, sparse] over a compact staging built
    from the gathered cpos lists the exact top-512 over the candidate blocks, positions mapped back.
"""
from __future__ import annotations

import os
import struct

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


def _upload(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


def _dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)  # fmt: skip


def test_ix_cgather_f4_gathers_the_natural_blocks(device, recipes):
    """ix_cgather_f4 on a NATURAL cand_list: entry cc = 8u+e is block cand[u]'s key e (position 8b+e)."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    rng = np.random.default_rng(17)
    PR, NB, PAGES, T, S = 256, 64, 40, 1, 1
    KB, KC, C, ooff, page_rows = 1024, 2048, 2048, 7, 129
    arena = rng.integers(0, 256, (NB, PR, 512), dtype=np.uint8)
    rows = arena.reshape(NB * PR, 512)
    blocks = (200 * (np.arange(PAGES) + 1)).astype(np.int32).reshape(PAGES, 1)
    n = 256
    cand_b = rng.choice(PAGES * 16, n, replace=False)  # NATURAL block indices
    cand = np.zeros((KB, T), np.int32)
    cand[:n, 0] = cand_b
    cslots = np.zeros((8, T), np.int32)
    cslots[4, 0] = n
    loff = np.zeros(64, np.int32)
    loff[0] = ooff
    slots = np.zeros((8, S), np.int32)
    slots[3, 0] = 0  # key0
    slots[5, 0] = 0  # column c
    g = Graph(device, "t_ix_cgather_f4")
    g.node(
        "rg_ix_cgather_f4_f32",
        [g.input("arena", (512, PR, NB), U8), g.input("cand", (KB, T), I32),
         g.input("cslots", (8, T), I32), g.input("blocks", (PAGES, T), I32),
         g.input("loff", (64,), I32), g.input("slots", (8, S), I32), g.input("after", (64,), I32)],
        [g.input("codes", (64, C, S), U8), g.input("scales", (4, C, S), U8),
         g.input("sk", (C, S), F32), g.input("ktab", (C, S), I32), g.input("ids", (C, S), I32),
         g.input("cpos", (KC, T), I32)],
        struct.pack("ii", page_rows, 0),
    )  # fmt: skip
    arr = {
        # the device tensor is (512, PR, NB) FCD-first: flat = (nb*PR + pr)*512 + byte, which is exactly
        # the C-order flat of the (NB, PR, 512) numpy array
        "arena": np.ascontiguousarray(arena),
        "cand": cand, "cslots": cslots, "blocks": blocks, "loff": loff, "slots": slots,
        "after": np.zeros(64, np.int32),
        "codes": np.zeros((S, C, 64), np.uint8), "scales": np.zeros((S, C, 4), np.uint8),
        "sk": np.zeros((S, C), np.float32), "ktab": np.zeros((S, C), np.int32),
        "ids": np.zeros((S, C), np.int32), "cpos": np.full((T, KC), -1, np.int32),
    }  # fmt: skip
    addr = {n: _upload(device, a) for n, a in arr.items()}
    try:
        rc = recipes.compile(g)
        for n_ in rc.persistent:
            rc.bind(n_, addr[n_])
        rc.launch()
        device.sync()
        got_cpos = device.d2h(addr["cpos"], (T, KC), np.int32)[0]
        got_codes = device.d2h(addr["codes"], (S, C, 64), np.uint8)[0]
        got_scales = device.d2h(addr["scales"], (S, C, 4), np.uint8)[0]
        got_sk = device.d2h(addr["sk"], (S, C), np.float32)[0]
        got_ktab = device.d2h(addr["ktab"], (S, C), np.int32)[0]
    finally:
        for a in addr.values():
            device.free(a)
        g.destroy()

    want_pos = np.zeros(KC, np.int64)
    for u, b in enumerate(cand_b):
        want_pos[8 * u: 8 * u + 8] = 8 * b + np.arange(8)
    np.testing.assert_array_equal(got_cpos[:KC], want_pos)
    for u, b in enumerate(cand_b):
        page, row_in_page = int(b) >> 4, int(b) & 15
        r0 = int(blocks[page, 0]) + ooff + page_rows
        for e in range(8):
            cc = 8 * u + e
            key = 8 * row_in_page + e
            rr = r0 + row_in_page
            want_codes = arena[rr // PR, rr % PR, (key & 7) * 64:(key & 7) * 64 + 64]
            sr = r0 + 16
            want_scales = arena[sr // PR, sr % PR, 4 * key:4 * key + 4]
            assert got_codes[cc].tolist() == want_codes.tolist(), ("codes", u, e, int(b))
            assert got_scales[cc].tolist() == want_scales.tolist(), ("scales", u, e, int(b))
            maxS = max(6, int(want_scales.max()))
            assert int(got_ktab[cc]) == maxS - 132
            assert got_sk[cc] == np.array([(maxS - 5) << 23], np.uint32).view(np.float32)[0]


def test_the_sparse_listing_equals_the_exact_candidate_top512(device, recipes):
    """sel[user, sparse]: the top-512 compact entries, mapped back to their positions == the exact top-512
    set over the candidate blocks (score desc, position asc; the listing order is compact-entry order)."""
    rng = np.random.default_rng(23)
    T, KC, TOP, VIS = 1, 16384, 512, 12000
    n = KC // 8
    cand_b = rng.choice(40000, n, replace=False)
    pos = np.zeros(KC, np.int64)
    for u, b in enumerate(cand_b):
        pos[8 * u: 8 * u + 8] = 8 * b + np.arange(8)
    score = rng.standard_normal((T, KC)).astype(np.float32)
    # a few exact ties at the cut so the tie rule is exercised
    score[0, 100:110] = 5.0
    vis = np.array([VIS], np.int32)
    visc = np.array([KC], np.int32)
    g = L.index_select_graph(device, _dims(), T, KC, "user", n, sparse=True)
    arr = {
        "ix_score": np.ascontiguousarray(score),
        "ix_cpos": np.ascontiguousarray(pos.reshape(T, KC).astype(np.int32)),
        "ix_vis": vis, "ix_visc": visc,
        "ix_cbase": np.zeros((L.IX_SLOT_STRIDE, 1), np.int32),
        "ix_list": np.zeros((T, TOP), np.int32),
        "ix_lslots": np.zeros((T, 8), np.int32),
    }
    addr = {n_: _upload(device, a) for n_, a in arr.items()}
    try:
        rc = recipes.compile(g)
        for n_ in rc.persistent:
            rc.bind(n_, addr[n_])
        rc.launch()
        device.sync()
        got = device.d2h(addr["ix_list"], (T, TOP), np.int32)[0]
        slots = device.d2h(addr["ix_lslots"], (T, 8), np.int32)[0]
    finally:
        for a in addr.values():
            device.free(a)
        g.destroy()

    # oracle: the visible entries' (score, position) under the total order (score desc, position asc)
    keep = pos < VIS
    sc = score[0][keep]
    pp = pos[keep]
    order = np.lexsort((pp, -sc))  # score desc, position asc
    top = order[:TOP]
    want_positions = pp[top]
    cnt = int(slots[4])
    assert cnt == TOP, cnt
    # the listing is the exact top-512 SET; its order is ascending COMPACT entry index (the candidate list
    # order), not position order -- the attention gather is order-invariant over the listed keys
    assert sorted(got[:cnt].tolist()) == sorted(want_positions.tolist()), (
        "sparse listing != exact candidate top-512",
        "setdiff", sorted(set(got[:cnt].tolist()) ^ set(want_positions.tolist()))[:10])
