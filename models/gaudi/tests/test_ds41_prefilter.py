"""The candidate-pruned (prefilter) selection: PROVABLY exact under the tie contract, and 4.9x cheaper.

The prefilter replaces the one-pass selection over all K visible keys with: block maxima (8 keys per block),
the top-``NBL`` blocks by max, the entries of those blocks packed into ``(8*NBL, T)``, then the same
threshold/bisect/list over the packed slab. Its exactness rests on a BOUND, not on a sample:

  **Claim.** Let ``cut`` be the column's 512th-largest score (over its ``vis`` visible keys) and let ``NBL`` be
  the number of blocks kept, with ``NBL >= INDEX_TOP = 512``. Then every key whose score is *strictly greater*
  than ``cut`` lies in a kept block.

  *Proof.* Suppose an above-cut key ``k`` sits in a dropped block ``b``. ``max(b) >= score(k) > cut``. Dropping
  ``b`` means ``NBL`` other blocks have ``max >= max(b) > cut`` (the kept set is the top ``NBL`` by max), and
  each of those contains at least one key with score ``>= max > cut``. That is ``NBL + 1 >= 513`` keys strictly
  above ``cut`` -- but a 512th-largest value ``cut`` admits at most 511 of them. Contradiction. QED.

  Keys *equal* to ``cut`` are not covered, and cannot be: with more than 512 keys tied at ``cut`` any 512 of
  them is a valid top-512, so the two paths may list different tied keys. That is the tie contract this test
  asserts: the above-cut sets are equal, and neither list over-counts.

The RED control breaks the bound (``NBL = 64 < 512``) and must make the above-cut sets disagree -- otherwise the
gate cannot see the failure mode it exists for.

  usage: pytest models/gaudi/tests/test_ds41_prefilter.py -q
         python models/gaudi/tests/test_ds41_prefilter.py        # the cost table, one card, no boot
"""
from __future__ import annotations

import time

import numpy as np
import pytest
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.runtime import open_device

PREFILTER_BLOCKS = 576   # the model's value (model.py: PREFILTER_BLOCKS); the bound needs >= 512
BOUND_MIN = L.INDEX_TOP  # 512


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def _visb(vis, K):
    """The fill's per-column block count: ceil(ceil(vis/8)/64)*64 (crates/resin-gaudi/src/ds41/mod.rs:828)."""
    return np.minimum(((np.asarray(vis) + 7) // 8 + 63) // 64 * 64, K // 8).astype(np.int32)


def _slab(rng, T, K, vis=None, spread=1.0):
    """A score slab (T columns x K keys, f32) with the (K, T) FCD layout the graph declares, and a visibility
    vector. `spread` scales the noise so the top-512 can be made to sit in many blocks or few."""
    s = (rng.standard_normal((T, K)) * spread).astype(np.float32)
    if vis is None:
        vis = np.full(T, K, np.int32)
    for t in range(T):
        if vis[t] < K:
            s[t, int(vis[t]):] = -np.inf
    return s, np.asarray(vis, np.int32)


def _run(device, recipes, graph, binds):
    rec = recipes.compile(graph)
    for n in rec.persistent:
        rec.bind(n, binds[n])
    rec.launch()
    device.sync()
    out = device.d2h(binds["ix_list"], (binds["_T"], L.INDEX_TOP), np.int32)
    lslots = device.d2h(binds["ix_lslots"], (binds["_T"], 8), np.int32)
    graph.destroy()
    return out, lslots


def _selection(device, recipes, d, T, K, score, vis, prefilter=0):
    """One launch of the plain selection (prefilter=0) or the prefiltered one (prefilter=NBL)."""
    if prefilter:
        g = L.index_select_graph(device, d, T, K, prefilter=prefilter)
        KC = 8 * prefilter
        extra = {"ix_visb": _malloc_upload(device, _visb(vis, K)),
                 "ix_visc": _malloc_upload(device, np.full(T, KC, np.int32))}
    else:
        g = L.index_select_plain_graph(device, d, T, K)
        # the plain graph publishes its threshold for the dense arm's mask; binding it is
        # required for the launch (it was missing, so every prefilter test died in bind)
        extra = {"ix_thr_out": _malloc_upload(device, np.zeros((T, 64), np.int32))}
    binds = {"ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
             "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
             "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32)), "_T": T, **extra}
    try:
        return _run(device, recipes, g, binds)
    finally:
        for k, a in binds.items():
            if k != "_T":
                device.free(a)


def _contract(score, vis, want, got):
    """The tie contract, per column: the sets of keys listed with a score STRICTLY above the column's 512th
    largest must be identical, and neither list may exceed the visible count."""
    T, K = score.shape
    bad = []
    for t in range(T):
        w = [k for k in want[t].tolist() if k >= 0]
        g = [k for k in got[t].tolist() if k >= 0]
        n = min(L.INDEX_TOP, int(vis[t]))
        ranked = sorted(w, key=lambda k: -score[t, k])
        cut = score[t, ranked[n - 1]] if n and len(ranked) >= n else -np.inf
        wa = {k for k in w if score[t, k] > cut}
        ga = {k for k in g if score[t, k] > cut}
        if wa != ga:
            bad.append((t, "above-cut", len(ga - wa), len(wa - ga)))
        elif len(g) > n:
            bad.append((t, "over-count", len(g), n))
    return bad


# K must be a production-legal key count: a multiple of INDEX_TILE=2048, which makes the block count a
# multiple of 256. `rg_ix_bmax_f32`'s member grid is floor(K/512), so a K that is not a multiple of 512 leaves
# its last blocks unwritten -- a property of the test's slab, not of the prefilter (the model's kvis is always
# a multiple of 2048).
@pytest.mark.parametrize("K,T", [(16384, 128), (102400, 64)], ids=["K16k", "K100k"])
def test_prefilter_matches_plain(device, recipes, K, T):
    """The bound, exercised: the prefiltered list equals the plain list above the cut, on every column."""
    d = dims()
    rng = np.random.default_rng(5)
    score, vis = _slab(rng, T, K)
    want, _ = _selection(device, recipes, d, T, K, score, vis)
    got, _ = _selection(device, recipes, d, T, K, score, vis, prefilter=PREFILTER_BLOCKS)
    bad = _contract(score, vis, want, got)
    print(f"\nPREFILTER K={K} T={T} NBL={PREFILTER_BLOCKS}: {T - len(bad)}/{T} columns agree above the cut; "
          f"bad={bad[:3]}", flush=True)
    assert not bad, f"prefilter disagrees above the cut on {len(bad)} columns: {bad[:3]}"


@pytest.mark.parametrize("K,T", [(16384, 64)], ids=["K16k"])
def test_prefilter_spread_bound_witness(device, recipes, K, T):
    """The bound's own witness, per column: the number of DISTINCT blocks holding the above-cut keys must be
    <= NBL. This is the quantity the proof is about, measured instead of argued."""
    d = dims()
    rng = np.random.default_rng(9)
    score, vis = _slab(rng, T, K)
    want, _ = _selection(device, recipes, d, T, K, score, vis)
    worst = 0
    for t in range(T):
        n = min(L.INDEX_TOP, int(vis[t]))
        ranked = sorted([k for k in want[t].tolist() if k >= 0], key=lambda k: -score[t, k])
        cut = score[t, ranked[n - 1]]
        blocks = {k // 8 for k in range(int(vis[t])) if score[t, k] > cut}
        worst = max(worst, len(blocks))
    print(f"\nBOUND WITNESS K={K}: worst column needs {worst} distinct blocks for its above-cut keys "
          f"(NBL={PREFILTER_BLOCKS}, floor {BOUND_MIN})", flush=True)
    assert worst <= PREFILTER_BLOCKS
    assert PREFILTER_BLOCKS >= BOUND_MIN, "the production NBL is below the bound's floor"


@pytest.mark.parametrize("K,T", [(16384, 64)], ids=["K16k"])
def test_prefilter_RED_breaks_the_bound(device, recipes, K, T):
    """RED control: NBL = 64 < 512 breaks the bound, so the above-cut sets MUST differ. If this passes, the gate
    is blind to the failure mode it exists for (a dropped block carrying an above-cut key)."""
    d = dims()
    rng = np.random.default_rng(11)
    # a spread slab: the top entries are scattered over many blocks, which is what makes a small NBL lose them
    score, vis = _slab(rng, T, K)
    want, _ = _selection(device, recipes, d, T, K, score, vis)
    got, _ = _selection(device, recipes, d, T, K, score, vis, prefilter=64)
    bad = _contract(score, vis, want, got)
    print(f"\nPREFILTER RED (NBL=64): {len(bad)}/{T} columns disagree above the cut (must be > 0); "
          f"first={bad[:2]}", flush=True)
    assert bad, "RED control: NBL=64 reproduced the plain list -- the gate cannot see a broken bound"


def _time(device, recipes, d, T, K, score, vis, prefilter):
    if prefilter:
        g = L.index_select_graph(device, d, T, K, prefilter=prefilter)
        KC = 8 * prefilter
        extra = {"ix_visb": _malloc_upload(device, _visb(vis, K)),
                 "ix_visc": _malloc_upload(device, np.full(T, KC, np.int32))}
    else:
        g = L.index_select_plain_graph(device, d, T, K)
        # the plain graph publishes its threshold for the dense arm's mask; binding it is
        # required for the launch (it was missing, so every prefilter test died in bind)
        extra = {"ix_thr_out": _malloc_upload(device, np.zeros((T, 64), np.int32))}
    binds = {"ix_score": _malloc_upload(device, score), "ix_vis": _malloc_upload(device, vis),
             "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
             "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32)), **extra}
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, binds[n])
    for _ in range(2):
        rec.launch()
    device.sync()
    best = 1e18
    for _ in range(5):
        t0 = time.perf_counter_ns()
        rec.launch()
        device.sync()
        best = min(best, time.perf_counter_ns() - t0)
    for a in binds.values():
        device.free(a)
    g.destroy()
    return best / 1e3


def main() -> None:
    """The cost table: plain vs prefilter at the prefix lengths a chunk can see, T = 2048 columns."""
    import pathlib

    from resin_models_gaudi.synapse.graph import RecipeCache

    device = open_device(None)
    d = dims()
    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))
    print(f"{'visible keys':>13} {'plain ms':>9} {'pf ms':>8} {'ratio':>6} {'plain us/col':>13} "
          f"{'pf us/col':>10}")
    for K in (4096, 16384, 65536, 93184, 400000):
        T = 2048
        rng = np.random.default_rng(3)
        score, vis = _slab(rng, T, K)
        plain = _time(device, recipes, d, T, K, score, vis, 0)
        pf = _time(device, recipes, d, T, K, score, vis, PREFILTER_BLOCKS)
        print(f"{K:13d} {plain / 1e3:9.2f} {pf / 1e3:8.2f} {plain / pf:6.2f} {plain / T:13.2f} "
              f"{pf / T:10.2f}", flush=True)


if __name__ == "__main__":
    main()
