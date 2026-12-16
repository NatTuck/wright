"""index_cand_src_graph: the candidate source's block list published from the rows-arm score slab.

The sparse decode arm's user layers read cand_list/cand_slots; with the rows arm for the source layers, the
candidate source (layer 20) publishes them from the slab with ds_ix_bmax_nat + ix_thr(KS=cand_blocks) +
ix_bcnt + ix_list.  The gate: cand_list == the top-cand_blocks blocks of 8 by (block max desc, block index
asc) over each column's visible entries (natural block order, the newest visible block pinned, blocks past
visibility -3e38), cand_slots[4] == min(visb, cand_blocks).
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


@pytest.mark.parametrize("K, T, vis, top", [(16384, 2, [12000, 16384], 512), (8192, 1, [3000], 2048)],
                         ids=["K16k_T2", "K8k_T1"])
def test_cand_src_publishes_the_top_blocks_of_the_slab(device, recipes, K, T, vis, top):
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32

    rng = np.random.default_rng(31)
    score = rng.standard_normal((T, K)).astype(np.float32)
    score[0, 40:60] = 7.0  # a plateau of equal maxima (tie rule at the cut)
    vis_a = np.array(vis, np.int32)
    KB = K // 8
    # the fill's per-column block count: ceil(ceil(vis/8)/64)*64, capped at the slab's block count
    visb_a = np.array([min(((v + 7) // 8 + 63) // 64 * 64, KB) for v in vis], np.int32)

    g = L.index_cand_src_graph(device, _dims(), T, K, top)
    arr = {
        "ix_score": np.ascontiguousarray(score),
        "ix_vis": vis_a,
        "ix_visb": visb_a,
        "ix_none": np.zeros(64, np.int32),
        "ix_cbase": np.zeros((L.IX_SLOT_STRIDE, 1), np.int32),
        "cand_bmax": np.zeros((T, KB), np.float32),
        "cand_thr": np.zeros((T, 64), np.int32),
        "cand_list": np.zeros((T, top), np.int32),
        "cand_slots": np.zeros((T, 8), np.int32),
    }
    addr = {n: _upload(device, a) for n, a in arr.items()}
    try:
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, addr[n])
        rc.launch()
        device.sync()
        got_list = device.d2h(addr["cand_list"], (T, top), np.int32)
        got_slots = device.d2h(addr["cand_slots"], (T, 8), np.int32)
    finally:
        for a in addr.values():
            device.free(a)
        g.destroy()

    for c in range(T):
        v = int(vis[c])
        sc = score[c].copy()
        sc[v:] = -3.0e38
        bm = sc.reshape(KB, 8).max(axis=1)
        bm[(v - 1) // 8] = 3.0e38  # the newest visible block is pinned
        order = np.lexsort((np.arange(KB), -bm))  # max desc, block index asc
        # ix_list's listing rule: the entries strictly above the threshold (the top-th largest value) in
        # ascending block index, then the ties at the threshold in ascending block index, up to top
        thr = bm[order[min(top, KB) - 1]]
        strict = np.flatnonzero(bm > thr)
        ties = np.flatnonzero(bm == thr)
        want = np.concatenate([strict, ties])[:top]
        cnt = int(got_slots[c, 4])
        assert cnt == min(int(visb_a[c]), top), (c, cnt, int(visb_a[c]), top)
        assert got_list[c, :cnt].tolist() == want[:cnt].tolist(), (
            c, "cand_list != top blocks", "setdiff",
            sorted(set(got_list[c, :cnt].tolist()) ^ set(want[:cnt].tolist()))[:10])
