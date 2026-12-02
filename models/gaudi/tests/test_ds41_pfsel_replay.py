"""RED gate for the candidate-pruned selection: positions, not just scores.

The existing ``test_ds41_prefilter.py`` compares the prefiltered list against the PLAIN
selection over the same pipeline, with ``vis == K`` on every column. That cannot see a
position-mapping defect: both sides share ``rg_ix_bgather_f32``'s ``cpos``, and with every
key visible ``rg_ix_cfix_f32`` masks nothing.

This test uses a NUMPY oracle and the production shape the model actually runs:

* the slab is sized for the whole context (``K`` keys) while each column sees only
  ``vis[t] < K`` keys, so the entries past ``vis`` hold values that are NOT ``-inf`` --
  exactly the stale slab the engine keeps between steps;
* ``vis`` varies per column and several values are not multiples of 8, so the block
  gather's masking and its position arithmetic both have to be right;
* a listed position must be inside ``[0, vis[t])`` AND carry a score above the column's
  512th largest. The second check is what catches a wrong ``cpos``: a mis-mapped position
  points at a slab entry that is not one of the column's top scores.

usage: pytest models/gaudi/tests/test_ds41_pfsel_replay.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from test_ds41_index_chain import _malloc_upload
from test_ds41_prefilter import PREFILTER_BLOCKS, _run, _selection, _visb, dims


def _sel(device, recipes, d, T, K, score, vis, prefilter=0):
    """``_selection`` plus the plain graph's own ``ix_thr_out`` publish, which the shared
    helper does not bind (``index_select_plain_graph`` writes it for the dense arm's mask)."""
    if prefilter:
        return _selection(device, recipes, d, T, K, score, vis, prefilter=prefilter)
    g = L.index_select_plain_graph(device, d, T, K)
    binds = {
        "ix_score": _malloc_upload(device, score),
        "ix_vis": _malloc_upload(device, vis),
        "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
        "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32)),
        "ix_thr_out": _malloc_upload(device, np.zeros((T, 64), np.int32)),
        "_T": T,
    }
    try:
        return _run(device, recipes, g, binds)
    finally:
        for k, a in binds.items():
            if k != "_T":
                device.free(a)


def _oracle(score: np.ndarray, vis: np.ndarray, t: int) -> tuple[set[int], float]:
    """The column's top-``min(512, vis)`` positions by score, and the cut value."""
    n = min(L.INDEX_TOP, int(vis[t]))
    order = np.argsort(-score[t, : int(vis[t])])[:n]
    cut = float(score[t, order[-1]])
    return {int(p) for p in order if score[t, p] > cut}, cut


def _check(score, vis, got):
    """Per column: in range, and above-cut positions identical to numpy's."""
    T = score.shape[0]
    bad = []
    for t in range(T):
        want, cut = _oracle(score, vis, t)
        listed = [int(p) for p in got[t].tolist() if p >= 0]
        out = [p for p in listed if p >= int(vis[t])]
        if out:
            bad.append((t, "out-of-range", out[:3], int(vis[t])))
            continue
        above = {p for p in listed if score[t, p] > cut}
        if above != want:
            bad.append((t, "above-cut", len(above - want), len(want - above), int(vis[t])))
    return bad


@pytest.mark.parametrize("K,T", [(16384, 128), (32768, 64)], ids=["K16k", "K32k"])
def test_prefilter_positions_match_numpy(device, recipes, K, T):
    """vis < K on every column, values past vis are live noise, positions must be exact."""
    d = dims()
    rng = np.random.default_rng(11)
    # every key has a score, including the ones past each column's visibility: the engine's
    # slab is persistent, so those entries are stale rather than -inf.
    score = rng.standard_normal((T, K)).astype(np.float32)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    # several columns whose visibility is not a multiple of 8, so cfix must mask something
    vis[:8] = (vis[:8] // 7) * 7 + 3
    vis = np.minimum(vis, K).astype(np.int32)

    got, _ = _sel(device, recipes, d, T, K, score, vis, prefilter=PREFILTER_BLOCKS)
    bad = _check(score, vis, got)
    print(f"\nPOSITIONS K={K} T={T} NBL={PREFILTER_BLOCKS}: {T - len(bad)}/{T} columns exact; "
          f"bad={bad[:3]}", flush=True)
    assert not bad, f"{len(bad)}/{T} columns disagree with numpy: {bad[:3]}"


@pytest.mark.parametrize("K,T", [(16384, 8)], ids=["K16k"])
def test_bgather_packs_scores_and_positions(device, recipes, K, T):
    """ix_bgather on its own: entry 8j+k of cs must be score[key] and of cpos must be key,
    for key = blist[t, j]*8 + k. This is the stage that carries both the score and the
    position, so a mismatch here is the mis-mapping, without any selection in the way."""
    from resin_models_gaudi.synapse.runtime import F32, I32

    d = dims()
    NBL = PREFILTER_BLOCKS
    rng = np.random.default_rng(23)
    score = rng.standard_normal((T, K)).astype(np.float32)
    bmax = score.reshape(T, K // 8, 8).max(axis=2)
    blocks = np.argsort(-bmax, axis=1)[:, :NBL]  # block numbers, best first
    # ix_bmax stores block b of a group of 64 at lane 8*(b%8) + b//8, so a blist entry is that
    # lane position, not the block number.
    blist = (64 * (blocks // 64) + 8 * (blocks % 8) + (blocks // 8) % 8).astype(np.int32)

    lg = L.LayerGraph(device, f"bg_T{T}_K{K}", d, T)
    s_in = lg.input("score", (K, T), F32)
    b_in = lg.input("blist", (NBL, T), I32)
    cs = lg.input("cs", (8 * NBL, T), F32)
    cpos = lg.input("cpos", (8 * NBL, T), I32)
    lg.node("rg_ix_bgather_f32", [s_in, b_in], [cs, cpos])

    binds = {
        "score": _malloc_upload(device, score),
        "blist": _malloc_upload(device, blist),
        "cs": _malloc_upload(device, np.zeros((T, 8 * NBL), np.float32)),
        "cpos": _malloc_upload(device, np.zeros((T, 8 * NBL), np.int32)),
        "_T": T,
    }
    try:
        rec = recipes.compile(lg.g)
        for n in rec.persistent:
            rec.bind(n, binds[n])
        rec.launch()
        device.sync()
        got_cs = device.d2h(binds["cs"], (T, 8 * NBL), np.float32)
        got_cpos = device.d2h(binds["cpos"], (T, 8 * NBL), np.int32)
    finally:
        for k, a in binds.items():
            if k != "_T":
                device.free(a)
        lg.g.destroy()

    bad = []
    for t in range(T):
        for j in range(NBL):
            for k in range(8):
                b = (8 * ((int(blist[t, j]) & 63) & 7) + ((int(blist[t, j]) & 63) >> 3)) \
                    + 64 * (int(blist[t, j]) >> 6)
                key = b * 8 + k
                e = 8 * j + k
                if int(got_cpos[t, e]) != key:
                    bad.append((t, j, k, "cpos", int(got_cpos[t, e]), key))
                    break
                if got_cs[t, e] != score[t, key]:
                    bad.append((t, j, k, "cs", float(got_cs[t, e]), float(score[t, key])))
                    break
            if bad:
                break
    print(f"\nBGATHER K={K} T={T} NBL={NBL}: {len(bad)} mismatches; first={bad[:2]}", flush=True)
    assert not bad, f"ix_bgather mis-maps: {bad[:2]}"


@pytest.mark.parametrize("K,T", [(16384, 64)], ids=["K16k"])
def test_plain_positions_match_numpy(device, recipes, K, T):
    """The plain selection on its own. It never calls ix_bgather or ix_cfix, so if this is
    also RED the defect is upstream of the prefilter stage and lives in the shared listing."""
    d = dims()
    rng = np.random.default_rng(17)
    score = rng.standard_normal((T, K)).astype(np.float32)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    vis[:8] = (vis[:8] // 7) * 7 + 3
    vis = np.minimum(vis, K).astype(np.int32)

    got, _ = _sel(device, recipes, d, T, K, score, vis)
    bad = _check(score, vis, got)
    print(f"\nPLAIN POSITIONS K={K} T={T}: {T - len(bad)}/{T} columns exact; bad={bad[:3]}", flush=True)
    assert not bad, f"plain selection disagrees with numpy on {len(bad)}/{T}: {bad[:3]}"


@pytest.mark.parametrize("K,T", [(16384, 64)], ids=["K16k"])
def test_prefilter_positions_match_plain(device, recipes, K, T):
    """The prefiltered list must equal the plain list's above-cut positions, same shape."""
    d = dims()
    rng = np.random.default_rng(13)
    score = rng.standard_normal((T, K)).astype(np.float32)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    vis[:8] = (vis[:8] // 7) * 7 + 3
    vis = np.minimum(vis, K).astype(np.int32)

    plain, _ = _sel(device, recipes, d, T, K, score, vis)
    pf, _ = _sel(device, recipes, d, T, K, score, vis, prefilter=PREFILTER_BLOCKS)
    bad = []
    for t in range(T):
        _, cut = _oracle(score, vis, t)
        a = {int(p) for p in plain[t].tolist() if p >= 0 and score[t, p] > cut}
        b = {int(p) for p in pf[t].tolist() if p >= 0 and score[t, p] > cut}
        if a != b:
            bad.append((t, len(b - a), len(a - b), int(vis[t])))
    print(f"\nPLAIN-vs-PREFILTER K={K} T={T}: {T - len(bad)}/{T} columns agree; bad={bad[:3]}", flush=True)
    assert not bad, f"prefilter and plain disagree on {len(bad)} columns: {bad[:3]}"
