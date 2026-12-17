"""Differential gate for the vectorised cntm scan in ``rg_moe_pages_f32`` / ``rg_moe_asg_f32``.

The two kernels compute the routing tables of the paged MoE path (po/pe/tot from moe_pages, gidx/bm from
moe_asg) from ``cntm (E, 24)``.  The vectorised scan reads ``cntm`` 64 experts at a time along its
contiguous dim 0; the scalar reference below follows the original kernels line by line (the same block
boundaries, the same page cap at P, the same per-member row assignment and padding fills).  Every output
is compared bit for bit on four routing shapes: uniform, overflow past P, padding columns (n_real < T),
and an expert count that is not a multiple of 64 (the scalar tail path)."""

from __future__ import annotations

import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

NW = 24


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


def reference(T, K, E, P, PS, ids, n_real):
    """The scalar kernels' output: (tot, po, pe, gidx, bm); ids is the numpy (T, 64) route table."""
    cntm = np.zeros((NW, E), np.int32)  # numpy (24, E) is the graph's cntm (E, 24)
    for j in range(NW):  # the kernels' block boundaries: t in [T*j//NW, T*(j+1)//NW)
        for t in range(T * j // NW, min(T * (j + 1) // NW, n_real)):
            for k in range(K):
                e = int(ids[t, k])
                if 0 <= e < E:
                    cntm[j, e] += 1
    tot = cntm.sum(axis=0, dtype=np.int32)
    po = np.zeros(E, np.int32)
    pe = np.full(P, -1, np.int32)
    nxt = 0
    for e in range(E):
        po[e] = nxt
        pg = (int(tot[e]) + PS - 1) // PS
        for _ in range(pg):
            if nxt >= P:
                break
            pe[nxt] = e
            nxt += 1
    S = PS * P
    gidx = np.full(S, T, np.int32)
    bm = np.full((T, 64), -1, np.int32)
    cur = np.zeros((NW, E), np.int32)
    cur[1:] = np.cumsum(cntm[:-1], axis=0)
    for j in range(NW):
        curm = cur[j].copy()
        lim = np.zeros(E, np.int32)
        used = 0
        for e in range(E):
            p0 = int(po[e])
            last = min(p0 + (int(tot[e]) + PS - 1) // PS, P)
            used = max(used, last)
            curm[e] += PS * p0
            lim[e] = PS * last
            if e % NW == j:
                a, b = PS * p0 + int(tot[e]), PS * last
                if b > a:
                    gidx[a:b] = T
        R = S
        r0 = PS * used + (R - PS * used) * j // NW
        r1 = PS * used + (R - PS * used) * (j + 1) // NW
        gidx[r0:r1] = T
        t0 = T * j // NW
        t1 = min(T * (j + 1) // NW, n_real)
        for t in range(max(t0, t1), T * (j + 1) // NW):
            bm[t, :] = -1
        for t in range(t0, t1):
            row = np.full(64, -1, np.int32)
            for k in range(K):
                e = int(ids[t, k])
                if e < 0 or e >= E:
                    continue
                r = int(curm[e])
                curm[e] += 1
                if r < lim[e]:
                    gidx[r] = t
                    row[k] = r
            bm[t, :] = row
    return tot, po, pe, gidx, bm


def run_case(device, recipes, *, T, K, E, P, PS, ids, n_real):
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import I32, NUMPY_DTYPE

    psh = int(np.log2(PS))
    S = PS * P
    g = Graph(device, f"moe_routing_scan_{T}_{K}_{E}_{P}_{PS}_{n_real}")
    ids_t = g.input("ids", (64, T), I32)
    meta_t = g.input("meta", (4,), I32)
    cntm = g.tensor((E, NW), I32)
    g.node("rg_moe_cnt_f32", [ids_t, meta_t], [cntm], struct.pack("ii", 0, K))
    po, pe, tot = (
        g.input("po", (E,), I32),
        g.input("pe", (P,), I32),
        g.input("tot", (E,), I32),
    )
    g.node("rg_moe_pages_scan_f32", [cntm], [tot])
    g.node("rg_moe_pages_f32", [tot], [po, pe], struct.pack("i", psh))
    gidx, bm = g.input("gidx", (S,), I32), g.input("bm", (64, T), I32)
    cur = g.tensor((E, NW), I32)
    g.node("rg_moe_asg_scan_f32", [cntm], [cur])
    g.node(
        "rg_moe_asg_f32",
        [ids_t, meta_t, po, pe, tot, cur],
        [gidx, bm],
        struct.pack("iii", 0, K, psh),
    )
    recipe = recipes.compile(g)
    inputs = {
        "ids": ids.astype(np.int32),
        "meta": np.array([0, n_real, 0, 0], np.int32),
    }
    stale = {
        "po": np.zeros((E,), np.int32),
        "pe": np.full((P,), 5, np.int32),
        "tot": np.zeros((E,), np.int32),
        "gidx": np.full((S,), 7, np.int32),
        "bm": np.full((T, 64), 9, np.int32),
    }
    allocated = []
    try:
        for name, array in inputs.items():
            a = np.ascontiguousarray(array)
            address = device.malloc(max(a.nbytes, 256))
            allocated.append(address)
            device.h2d(address, a)
            recipe.bind(name, address)
        bound = {}
        for name in stale:
            t = recipe.persistent[name]
            address = device.malloc(max(t.nbytes, 256))
            allocated.append(address)
            device.h2d(address, np.ascontiguousarray(stale[name]))
            recipe.bind(name, address)
            bound[name] = (address, t)
        recipe.launch()
        device.sync()
        out = {
            name: device.d2h(a, tuple(reversed(t.shape)), NUMPY_DTYPE[t.dtype])
            for name, (a, t) in bound.items()
        }
    finally:
        for address in allocated:
            device.free(address)
        g.destroy()
    return out


CASES = [
    # uniform random top-6 at T=512 (P = ceil(T K / PS) + E, the paged_shape formula)
    dict(name="uniform", T=512, K=6, E=384, PS=64, P=-(-512 * 6 // 64) + 384, n_real=512, overflow=False),
    # concentrated routing past a small page budget: routes past P are dropped (bm = -1)
    dict(name="overflow", T=256, K=6, E=384, PS=64, P=8, n_real=256, overflow=True),
    # padding columns: only n_real tokens count, the rest read bm = -1
    dict(name="padding", T=256, K=6, E=384, PS=64, P=-(-256 * 6 // 64) + 384, n_real=100, overflow=False),
    # expert count not a multiple of 64: the scalar tail path
    dict(name="tail", T=128, K=4, E=200, PS=64, P=-(-128 * 4 // 64) + 200, n_real=120, overflow=False),
]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_moe_routing_scan_matches_reference(device, recipes, case):
    rng = np.random.default_rng(11 + case["T"] + case["E"])
    T, K, E = case["T"], case["K"], case["E"]
    ids = np.full((T, 64), -1, np.int32)
    for t in range(T):
        if case["overflow"]:
            ids[t, :K] = np.arange(K)  # many pages per expert, far past P
        else:
            ids[t, :K] = rng.choice(E, K, replace=False)
    if E > 10:  # a shard's view: non-local ids are skipped by cnt and asg
        ids[0, 0] = -1
        ids[1, 0] = E + 3
    got = run_case(
        device, recipes, T=T, K=K, E=E, P=case["P"], PS=case["PS"], ids=ids, n_real=case["n_real"]
    )
    tot, po, pe, gidx, bm = reference(T, K, E, case["P"], case["PS"], ids, case["n_real"])
    np.testing.assert_array_equal(got["tot"], tot, err_msg="tot")
    np.testing.assert_array_equal(got["po"], po, err_msg="po")
    np.testing.assert_array_equal(got["pe"], pe, err_msg="pe")
    np.testing.assert_array_equal(got["gidx"], gidx, err_msg="gidx")
    np.testing.assert_array_equal(got["bm"], bm, err_msg="bm")
