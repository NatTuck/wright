"""Which stage drops the above-cut keys? Two hypotheses, both cheap.

H1 stale-block contamination: the slab past each column's `vis` holds live values (in the
   engine, the previous step's scores). `ix_visb` pads the block count up to a multiple of
   64, so up to 63 blocks of that stale data are scanned and can enter the kept top-NBL,
   displacing blocks that hold above-cut keys. Test: poison the region past vis with huge
   values -- if the failure rate jumps, that is it.
H2 the kept-block count is simply too small at these shapes. Test: raise NBL.
"""
from __future__ import annotations

import numpy as np
import pytest
from test_ds41_prefilter import PREFILTER_BLOCKS, _selection, dims

from resin_models_gaudi.deepseek_v41 import layers as L


def _check(score, vis, got):
    T = score.shape[0]
    bad = []
    for t in range(T):
        n = min(L.INDEX_TOP, int(vis[t]))
        order = np.argsort(-score[t, : int(vis[t])])[:n]
        cut = float(score[t, order[-1]])
        want = {int(p) for p in order if score[t, p] > cut}
        listed = [int(p) for p in got[t].tolist() if p >= 0]
        if any(p >= int(vis[t]) for p in listed):
            bad.append((t, "out-of-range", int(vis[t])))
            continue
        above = {p for p in listed if score[t, p] > cut}
        if above != want:
            bad.append((t, len(above - want), len(want - above), int(vis[t])))
    return bad


def _case(seed, K, T, poison):
    rng = np.random.default_rng(seed)
    score = rng.standard_normal((T, K)).astype(np.float32)
    vis = rng.integers(1000, K + 1, T).astype(np.int32)
    vis[:8] = (vis[:8] // 7) * 7 + 3
    vis = np.minimum(vis, K).astype(np.int32)
    if poison:
        for t in range(T):
            score[t, int(vis[t]):] = poison  # stale slab, as the engine leaves it
    return score, vis


@pytest.mark.parametrize("poison", [None, 1e6], ids=["clean-tail", "stale-tail"])
def test_h1_stale_tail(device, recipes, poison):
    d, K, T = dims(), 16384, 128
    score, vis = _case(11, K, T, poison)
    got, _ = _selection(device, recipes, d, T, K, score, vis, prefilter=PREFILTER_BLOCKS)
    bad = _check(score, vis, got)
    print(f"\nH1 poison={poison}: {T - len(bad)}/{T} exact; bad={bad[:3]}", flush=True)
    assert not bad, f"H1 poison={poison}: {len(bad)}/{T} columns wrong: {bad[:3]}"


@pytest.mark.parametrize("nbl", [PREFILTER_BLOCKS, 1024, 4096], ids=["nbl576", "nbl1024", "nbl4096"])
def test_h2_block_count(device, recipes, nbl):
    d, K, T = dims(), 16384, 128
    score, vis = _case(11, K, T, None)
    got, _ = _selection(device, recipes, d, T, K, score, vis, prefilter=nbl)
    bad = _check(score, vis, got)
    print(f"\nH2 NBL={nbl}: {T - len(bad)}/{T} exact; bad={bad[:3]}", flush=True)
    assert not bad, f"H2 NBL={nbl}: {len(bad)}/{T} columns wrong: {bad[:3]}"
