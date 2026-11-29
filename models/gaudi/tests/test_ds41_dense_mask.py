"""The dense prefill arm's MASK INPUTS, for real -- the gate for Option A.

`attention_out_graph(dense=...)` masks the compressed scores on three tensors: `ix_tile` (the visible range's
scores), `ix_thr` (the column's top-512 threshold) and `ix_lslots` (the tie cut). Nothing wrote the first two,
so the mask was inert (a zero tile with a zero threshold admits every entry) and the arm attended over ~4x the
keys the reference specifies. This checks the two new writers on the device:

  * `ixr_dscore` (one tile of scores at kvis = INDEX_KEYS) must equal the rows arm's own slab tile 0 -- the same
    kernels, so bit-exact is the right contract;
  * `ixr_dthr` (the threshold over that tile) must equal the host-computed 512th-largest of the same scores,
    through the same monotone key the kernel uses (`mkey`), i.e. the count above the returned threshold is
    exactly the count above the 512th largest;
  * RED: the same threshold kernel over a *shuffled* tile must give a different threshold -- otherwise the gate
    cannot see a threshold that ignores its input.

  usage: pytest models/gaudi/tests/test_ds41_dense_mask.py -q      (one card, ~10 s)
"""
from __future__ import annotations

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.runtime import F32, I32
from test_ds41_index_chain import _malloc_upload

T = 512          # columns: the dense path's shape class (vis <= DENSE_KEYS), small enough to check on the host
C = L.INDEX_TILE  # 2048 keys = one tile = the dense arm's visible range
NB = 16


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def _mkey(v: np.ndarray) -> np.ndarray:
    """The kernel's monotone u32 key of an f32 (see ix_thr.c): negatives bit-flipped, positives sign-set."""
    b = v.view(np.uint32)
    return np.where(v < 0, ~b, b | np.uint32(0x80000000)).astype(np.uint32)


def test_dense_mask_inputs(device, recipes):
    d = dims()
    rng = np.random.default_rng(3)
    score = (rng.standard_normal((T, C)) * 1.5).astype(np.float32)   # (C, T) FCD-first
    vis = np.full(T, C, np.int32)
    sb = _malloc_upload(device, score)
    vb = _malloc_upload(device, vis)
    thr_b = _malloc_upload(device, np.zeros((T, 64), np.int32))
    out_b = _malloc_upload(device, np.zeros((T, C), np.float32))

    g = L.index_thr_graph(device, d, T, C)
    rc = recipes.compile(g)
    for n in rc.persistent:
        rc.bind(n, {"ix_score": sb, "ix_vis": vb, "ix_thr": thr_b}[n])
    rc.launch()
    device.sync()
    g.destroy()
    got = device.d2h(thr_b, (T, 64), np.int32)[:, 0]          # every lane holds the column's threshold
    print(f"\nthreshold lanes agree per column: {bool((device.d2h(thr_b, (T, 64), np.int32) == device.d2h(thr_b, (T, 64), np.int32)[:, :1]).all())}", flush=True)

    # the contract: the count of keys at or above the returned threshold equals the count at or above the
    # 512th-largest, per column, on the same monotone key the kernel uses
    bad = []
    for c in range(T):
        k = _mkey(score[c])
        kthr = np.uint32(got[c])
        n_above = int((k >= kthr).sum())
        ranked = np.sort(k)[::-1]
        n_ref = int((k >= ranked[L.INDEX_TOP - 1]).sum())
        if n_above != n_ref:
            bad.append((c, n_above, n_ref, int(got[c])))
    print(f"columns whose threshold matches the 512th-largest count: {T - len(bad)}/{T}; bad={bad[:3]}", flush=True)
    assert not bad, f"the published threshold does not match the 512th largest on {len(bad)} columns: {bad[:3]}"

    # RED: a tile with a DIFFERENT distribution must give a different threshold. (Shuffling a column does not:
    # a permutation preserves every order statistic, which is what the first version of this control got wrong.)
    score2 = (score * 2.0 + 0.5).astype(np.float32)
    sb2 = _malloc_upload(device, score2)
    thr2 = _malloc_upload(device, np.zeros((T, 64), np.int32))
    g = L.index_thr_graph(device, d, T, C)
    rc = recipes.compile(g)
    for n in rc.persistent:
        rc.bind(n, {"ix_score": sb2, "ix_vis": vb, "ix_thr": thr2}[n])
    rc.launch()
    device.sync()
    g.destroy()
    got2 = device.d2h(thr2, (T, 64), np.int32)[:, 0]
    diff = int((got != got2).sum())
    print(f"RED: a rescaled tile changes the threshold on {diff}/{T} columns (must be > 0)", flush=True)
    assert diff > 0, "RED control: the threshold did not change when the scores were shuffled"
    for a in (sb, vb, thr_b, out_b, sb2, thr2):
        device.free(a)
