"""The CP4 round's ROUTED MoE span, on one card, against a complete numpy oracle.

`cp4_routed_graph` is the one sub-layer of a round whose card output no host reproduction has been able to
confirm: the full-engine comparison gave a routed term of 6.87 where the host's own operands gave 20.32, and
every full-engine probe of it was confounded by a per-layer buffer (they are one buffer each, overwritten by
every layer). This test isolates it: real geometry, synthetic checkpoint-format MXFP4 expert slots and a
synthetic FP8 token quantization, the round's own graph, and the numpy reference from
`test_ds41_ffn_composition._numpy_reference`'s routed loop -- no collapse, no router, no shared expert, no
combine, so a failure cannot be anything but the routed path.

Expected: `cp4_moe_acc` equals `sum_k wts[k,t] * y2[k,t]` to well under 1e-2 relative, the bar
`test_genuine_ffn_graph_matches_numpy` uses for the whole ffn.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_ds41_kernels import (
    Run,
    bf16_round,
    fp8_byte,
    fp8_value,
    mx4_values,
    pow2_scale,
)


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


H, E, K, W, LIM, RSCALE, EPS = 5120, 384, 6, 576, 10.0, 1.5, 1e-20


def _bf16(codes: np.ndarray) -> np.ndarray:
    """BF16 codes as float64: the routed product is bf16 since the reduce-scatter is bf16 (the reference's
    own arithmetic), so the oracle's relative error carries one bf16 rounding of the output."""
    return (codes.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _case(seed: int, T: int):
    """Synthetic MXFP4 expert slots (device layout) + the four routed tables, and the numpy truth."""
    from resin_models_gaudi.deepseek_v41.weights import (
        even_odd_rows,
        expert_k,
        slot_rows,
    )

    rng = np.random.default_rng(seed)
    w0 = W // 128 * 128
    t = W - w0
    which, rows = slot_rows(W)
    order = even_odd_rows(H)

    c13 = np.empty((E, 2 * W, H // 2), np.uint8)
    s13 = np.empty((E, 2 * W, H // 32), np.uint8)
    c2n = np.empty((E, H, W // 2), np.uint8)
    s2n = np.empty((E, H, W // 32), np.uint8)
    for e in range(E):
        base = 120 + (e % 6)
        for m in range(2):
            pick = rows[which == m]
            c13[e, which == m] = rng.integers(0, 256, (W, H // 2), dtype=np.uint8)[pick]
            s13[e, which == m] = rng.integers(base, base + 5, (W, H // 32), dtype=np.uint8)[pick]
        c2n[e] = rng.integers(0, 256, (H, W // 2), dtype=np.uint8)
        s2n[e] = rng.integers(base, base + 5, (H, W // 32), dtype=np.uint8)
    k13 = expert_k(s13.reshape(E, -1))
    k2 = expert_k(s2n.reshape(E, -1))
    c2 = np.ascontiguousarray(c2n[:, order]).reshape(E, -1)
    s2 = np.ascontiguousarray(s2n[:, order]).reshape(E, -1)
    x13c = np.repeat(np.exp2(k13.astype(np.float32))[:, None], 2 * W, 1)  # (E, 2w)
    x2c = np.repeat(np.exp2(k2.astype(np.float32))[:, None], H, 1)  # (E, H)

    # the token quantization the round's gather carries: per token over the full H, power-of-two scale
    xs = np.array([pow2_scale(float(np.abs(rng.standard_normal(H)).max())) for _ in range(T)], np.float32)
    xq = np.empty((H, T), np.uint8)
    for i in range(T):
        xq[:, i] = fp8_byte(rng.standard_normal(H) / xs[i], np.zeros(H, np.int64))

    # the routes: K experts a token, weights summing to rscale
    ids = np.zeros((64, T), np.int32)
    wts = np.zeros((64, T), np.float32)
    for i in range(T):
        pick = rng.choice(E, K, replace=False)
        ids[:K, i] = pick
        ww = rng.random(K).astype(np.float64)
        wts[:K, i] = RSCALE * ww / ww.sum()

    # THE UPLOAD CONVENTION: `Run` hands a numpy array over as raw bytes, and a recipe tensor is
    # DIM-0-CONTIGUOUS (flat index i + rows*t for a (rows, T) tensor), so a (H, T) or (64, T) tensor takes a
    # (T, H) / (T, 64) numpy array -- the TRANSPOSE of the tensor's (row, col) view. `Run` returns persistent
    # tensors shape-reversed for the same reason (hence `.T` on the downloads). Passing the untransposed
    # arrays scrambled every input: exact norms, cos ~0, rel sqrt(2) -- and the page-size gate's scramble
    # changes with T, which is why PS64 vs PS128 differed by a permutation too.
    dev = {
        "meta": np.array([0, T, 0, 0], np.int32),
        "cp4_xq": np.ascontiguousarray(xq.T), "cp4_xs": xs.reshape(1, T),
        "cp4_ids": np.ascontiguousarray(ids.T), "cp4_wts": np.ascontiguousarray(wts.T),
        "cp4_moe_acc": np.zeros((T, H), np.uint16),  # bf16: the combine writes bf16 (bf16 reduce-scatter)
        "cp4_zero_b": np.zeros((T, H), np.uint16), "cp4_zero": np.zeros((1, T), np.float32),
        "x13": c13.reshape(E, -1), "x13.s": s13.reshape(E, -1), "x13.k": k13, "x13.c": x13c,
        "x2": c2, "x2.s": s2, "x2.k": k2, "x2.c": x2c,
        "cp4_dbg_gidx": np.zeros(1, np.int32), "cp4_dbg_bm": np.zeros((T, 64), np.int32),
        "cp4_dbg_cntm": np.zeros((E, 24), np.int32), "cp4_dbg_po": np.zeros(E, np.int32),
        "cp4_dbg_pe": np.zeros(1, np.int32),
        # NO `cp4_dbg_hq` / `cp4_dbg_hsl`: those two are `capture=True` keeps, and `cp4_routed_graph` is built
        # with `capture=False`, so its recipe does not declare them (`Run` rejects an input the recipe has no
        # slot for).
    }

    truth = np.zeros((H, T), np.float64)
    stage = {}  # per (token, route) the SwiGLU'd activation and its scale, for the first few tokens
    # GROUPED BY EXPERT, ONE DEQUANT A EXPERT. The dequant of both expert matrices (8.8 M values) was inside
    # the token x route loop (T * K = 24,576 iterations): the oracle took tens of minutes and OOM'd, which
    # kept the routed-MoE gates from running. One dequant a expert (E = 384) and one matmul a expert over its
    # (token, route) pairs is the same arithmetic -- every pair is a column, and the K routes of a token are
    # distinct experts, so no column repeats inside a group.
    xq_f = fp8_value(xq) * xs[None, :]  # (H, T) float64: the token quantization the round's gather carries
    pairs: dict[int, list[tuple[int, int]]] = {}
    for i in range(T):
        for k in range(K):
            pairs.setdefault(int(ids[k, i]), []).append((i, k))
    for e, plist in pairs.items():
        cols = np.array([i for i, _ in plist], np.int64)
        ks_ = np.array([k for _, k in plist], np.int64)
        W13 = mx4_values(c13[e].reshape(2 * W, H // 2), s13[e].reshape(2 * W, H // 32))
        yy = bf16_round((W13 @ xq_f[:, cols]).astype(np.float32))  # (2W, m)
        gate = np.concatenate([yy[:w0], yy[2 * w0 : 2 * w0 + t]], axis=0)
        up = np.concatenate([yy[w0 : 2 * w0], yy[2 * w0 + t :]], axis=0)
        g = np.minimum(gate.astype(np.float64), LIM)
        u = np.clip(up.astype(np.float64), -LIM, LIM)
        hsw = g * (1.0 / (1.0 + np.exp(-g))) * u  # (W, m)
        sc = np.array(
            [pow2_scale(float(np.abs(hsw[:, j]).max())) for j in range(hsw.shape[1])], np.float64
        )
        hv = (
            fp8_value(fp8_byte(hsw / sc[None, :], np.zeros(hsw.shape, np.int64))) * sc[None, :]
        )  # (W, m)
        W2 = mx4_values(c2n[e].reshape(H, W // 2), s2n[e].reshape(H, W // 32))
        y2k = bf16_round((W2 @ hv).astype(np.float32))  # (H, m)
        truth[:, cols] += y2k * wts[ks_, cols][None, :].astype(np.float64)
        for j, (i, k) in enumerate(plist):
            if i < 3:
                stage[(i, k)] = (hsw[:, j], sc[j], y2k[:, j])
    return dev, truth, stage


def _dims():
    """The round's own dims: the REAL checkpoint geometry, with the test's limit and scaling factor.

    Built the way the composition oracle builds its own (`L.Dims(...)` directly), not by hand-constructing a
    `DeepSeekV41Config` -- which has fifty fields and no defaults, and which a hand-built copy got wrong.
    """
    from resin_models_gaudi.deepseek_v41 import layers as L

    return L.Dims(
        hidden=H, heads=64, head_dim=512, q_lora=1536, o_lora=1024, groups=8,
        expert=W, experts=E, top=K, vocab=129280, eps=EPS, hc_iters=20, hc_eps=1e-6,
        limit=LIM, route_scale=RSCALE, ranks=4,
    )


@pytest.mark.parametrize("seed", [7])
def test_cp4_routed_matches_numpy(device, recipes, seed):
    """`cp4_routed_graph` at the round's real geometry (G = 4096, psh 7 / PS 128) against numpy.

    The output is BF16 (the combine writes bf16 for the bf16 reduce-scatter), so the bar stays 1e-2: a bf16
    rounding of the output is ~0.4 % at most."""
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41.weights import even_odd_rows

    T = 4096
    dev, truth, _stage = _case(seed, T)
    g = L.cp4_routed_graph(device, _dims(), T, min_page=64)
    # `Run` reads a persistent tensor with its shape REVERSED (dim 0 is the contiguous one), so the (H, T)
    # accumulator comes back as (T, H)
    got = _bf16(Run(device, recipes, g)(dev, ["cp4_moe_acc"])["cp4_moe_acc"]).T
    # THE ACCUMULATOR IS IN SIGMA ORDER. `ds_xcomb`'s BF16_OUT stores `pack_sigma(a0, a1)` (stored[2i] = row i,
    # stored[2i+1] = row 64+i) -- the layout the bf16 -> f32 widening un-permutes, which is the only mapping it
    # has -- so the natural rows come back as `got[argsort(even_odd_rows)]`.
    got = np.ascontiguousarray(got[np.argsort(even_odd_rows(H))])
    rel = float(np.linalg.norm(got - truth) / (np.linalg.norm(truth) + 1e-30))
    print(f"cp4_routed T={T}: |truth| {np.linalg.norm(truth):.4f} |got| {np.linalg.norm(got):.4f} "
          f"rel {rel:.3e}")
    assert rel < 1e-2, f"cp4_routed_graph differs from numpy by {rel:.3e}"


@pytest.mark.parametrize("seed", [7])
def test_cp4_routed_page_size_does_not_change_the_result(device, recipes, seed):
    """The same 2048 tokens at PS 64 (T = 2048) and PS 128 (T = 4096, the rest weighted to zero)."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    dev, truth, _stage = _case(seed, 2048)
    small = _bf16(Run(device, recipes, L.cp4_routed_graph(device, _dims(), 2048, min_page=64))(
        dev, ["cp4_moe_acc"]
    )["cp4_moe_acc"]).T

    big_dev = {k: v for k, v in dev.items()}
    big_dev["meta"] = np.array([0, 4096, 0, 0], np.int32)
    # the (T, ...) inputs grow along dim 0 (the token axis, which is the numpy row axis under the convention
    # above); the (1, T) scalars grow along dim 1
    for name in ("cp4_xq", "cp4_ids", "cp4_wts", "cp4_moe_acc", "cp4_zero_b", "cp4_dbg_bm"):
        a = np.zeros((4096,) + dev[name].shape[1:], dev[name].dtype)
        a[:2048] = dev[name]
        big_dev[name] = a
    for name in ("cp4_xs", "cp4_zero"):
        a = np.zeros((1, 4096), dev[name].dtype)
        a[:, :2048] = dev[name]
        big_dev[name] = a
    from resin_models_gaudi.glm5_3_flash.layers import paged_shape

    _psh, _P, _S = paged_shape(4096, K, E, min_ps=64)
    big_dev["cp4_dbg_gidx"] = np.zeros(_S, np.int32)
    big_dev["cp4_dbg_pe"] = np.zeros(_P, np.int32)
    big_dev["cp4_dbg_cntm"] = np.zeros((E, 24), np.int32)
    big_dev["cp4_dbg_po"] = np.zeros(E, np.int32)
    big = _bf16(Run(device, recipes, L.cp4_routed_graph(device, _dims(), 4096, min_page=64))(
        big_dev, ["cp4_moe_acc"]
    )["cp4_moe_acc"]).T[:, :2048]
    rel = float(np.linalg.norm(big - small) / (np.linalg.norm(small) + 1e-30))
    print(f"page size: |PS64| {np.linalg.norm(small):.4f} |PS128| {np.linalg.norm(big):.4f} rel {rel:.3e}")
    assert rel < 1e-2, f"the page size changes the routed product by {rel:.3e}"


# ------------------------------------------------------------------ the paged MoE at the round's geometry
@pytest.mark.parametrize("expert,experts,tokens", [(576, 24, 20), (576, 384, 512), (288, 384, 512), (288, 24, 20)])
def test_paged_moe_is_the_slots_path_at_the_rounds_geometry(device, recipes, expert, experts, tokens):
    """`ffn_graph(paged=True)` against `ffn_graph(paged=False)` on identical inputs -- no numpy oracle.

    `test_paged_experts_match_slots` pins this at (expert 288, E 24, T 20), i.e. the F32 product dtype at the
    smallest geometry. A round runs expert 576 (BF16, the four-rank width), E 384 and T 512, and every one of
    those three is a place the page machinery could part company. Measured: bit-identical (rel 0.0) in all four.
    """
    from dataclasses import replace

    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import NUMPY_DTYPE

    rng = np.random.default_rng(12)
    d = L.Dims(hidden=H, heads=8, head_dim=512, q_lora=1024, o_lora=1024, groups=1, expert=expert,
               experts=experts, top=K, vocab=16160, eps=1e-6, hc_iters=20, hc_eps=1e-6, limit=LIM,
               route_scale=RSCALE, ranks=1)
    graphs = [L.ffn_graph(device, d, tokens), L.ffn_graph(device, replace(d), tokens, paged=True)]
    runs = [Run(device, recipes, g) for g in graphs]
    inputs: dict[str, np.ndarray] = {}
    for name, t in runs[1].recipe.persistent.items():
        if name in inputs or name in ("p_out", "X_out", "c_out"):
            continue
        shape, dtype = tuple(reversed(t.shape)), NUMPY_DTYPE[t.dtype]
        if name == "meta":
            a = np.array([0, tokens, 0, 0], np.int32)
        elif name.endswith(".k"):
            a = np.full(shape, -10, np.int32)
        elif name.endswith((".c", "one")) or name.endswith("_scale"):
            a = np.full(shape, 2.0**-10 if name.endswith(".c") else 1.0, np.float32)
        elif name in ("x13.s", "x2.s"):
            a = rng.integers(118, 124, shape).astype(np.uint8)
        elif dtype == np.uint8:
            a = rng.integers(0, 256, shape).astype(np.uint8)
            if name in ("sh_w13", "sh_w2"):
                a = np.where((a & 0x78) == 0x78, 0, a).astype(np.uint8)
        elif name == "c":
            a = np.zeros(shape, np.float32)
            a[0] = 1.0
            a[8 + np.arange(4) * 5] = 1.0
        elif name.endswith(".s"):
            a = np.full(shape, 2.0**-8, np.float32)
        else:
            a = (0.1 * rng.standard_normal(shape)).astype(dtype)
        inputs[name] = a
    outs = [run({k: v for k, v in inputs.items() if k in run.recipe.persistent},
                ["p_out", "X_out", "c_out"])["p_out"] for run in runs]
    for g in graphs:
        g.destroy()
    rel = np.linalg.norm(outs[1] - outs[0]) / (np.linalg.norm(outs[0]) + 1e-30)
    cos = float(outs[1].ravel() @ outs[0].ravel() /
                (np.linalg.norm(outs[1]) * np.linalg.norm(outs[0]) + 1e-30))
    live = int(np.count_nonzero(np.abs(outs[0]).sum(axis=1)))
    print(f"({expert}, E={experts}, T={tokens}): rel {rel:.3e} cos {cos:+.6f} nonzero cols {live}/{tokens}")
    assert np.linalg.norm(outs[0]) > 0
    assert live == tokens, "the slots path produced zero for some column"
    assert rel < 1e-5, f"paged vs slots {rel:.3e}"


# ------------------------------------------------------------------ the shared expert at full width vs sharded
@pytest.mark.parametrize("seed", [11])
def test_cp4_route_graph_shared_expert_matches_the_four_shards(device, recipes, seed):
    """`cp4_route_graph`'s shared expert at the round's FULL width (w = 2304) against the ordinary path's four
    TP4 shards (w = 576 each) summed -- the ordinary arm's own `allreduce` arithmetic.

    The weights are built through the arena's gather layout (`cp4.arena_slots`): `sh_w13` is `[w1 | w3]` with
    each half the four ranks' row-shards concatenated, `sh_w2` is the four ranks' COLUMN shards concatenated and
    then row-permuted by `even_odd_rows` -- so this exercises the repacking as well as the GEMM. The ordinary
    side runs `ffn_graph(paged=True)` with `route_scale = 0`, which zeroes every route weight and leaves
    `p_out = sh * shs` exactly, one run a shard.
    """
    from dataclasses import replace

    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41.weights import (
        even_odd_rows,
        mx8_rows,
        row_scale_of,
    )
    from resin_models_gaudi.loading.convert import kperm

    T, WF, RANKS = 512, 2304, 4
    WS = WF // RANKS  # 576
    rng = np.random.default_rng(seed)

    def raw8(rows, cols):
        """Raw MXFP8 codes and 32x32 scales, BEFORE `mx8_rows`: the loader slices the columns first and only
        then permutes K into tau order, so a K-shard must be cut from the raw codes."""
        b = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
        b[(b & 0x7F) == 0x7F] = 0
        # |w| ~ 2^-19 .. 2^-14: the SwiGLU clamp (limit 10) stays clear, so `shs` is a real scale rather
        # than the clamp ceiling (at 2^-7 every lane saturated and shs was 0.5 everywhere)
        sc = rng.integers(108, 114, (rows // 32, cols // 32), dtype=np.uint8)
        return b, sc

    w1b, w1s = raw8(WF, H)
    w3b, w3s = raw8(WF, H)
    w2b, w2s = raw8(H, WF)
    order = even_odd_rows(H)
    # w1/w3 are sharded by ROWS, which is safe after the tau permutation: K is the contiguous 5120 axis and
    # 5120 = 20 * 256, so the permutation never crosses a shard boundary
    full1, full3 = mx8_rows(w1b, w1s), mx8_rows(w3b, w3s)
    sh_w13 = np.concatenate([full1.bytes, full3.bytes])
    sh_w13_s = np.concatenate([full1.row_scales, full3.row_scales])
    # w2 is sharded by COLUMNS, i.e. along K, and 576 is NOT a multiple of 256 -- slicing after `tperm` grabs
    # tau-interleaved columns from neighbouring 256-blocks, which is what made this test red. Each shard is cut
    # from the RAW codes and quantized with the FULL-row scale, exactly as weights.py does, and the arena's
    # tensor is the concatenation of those four (what arena_slots' gather produces).
    rs_full = row_scale_of(w2b, w2s)
    # THE ARENA'S TENSOR IS THE UNSHARDED QUANTIZATION. It cannot be assembled from the TP4 shards: 576 is not a
    # multiple of 256, so a shard pads to 768 columns before the tau permutation, and the unsharded
    # permutation's 256-column blocks straddle the 576-column shard boundaries. `cp4.arena_slots` marks the
    # slot `gather=False` and `_cp4_replicate` uploads this exact tensor, so the test builds it the same way.
    full2 = mx8_rows(w2b, w2s, row_scale=rs_full)
    sh_w2 = np.ascontiguousarray(full2.bytes[order])
    sh_w2_s = full2.row_scales[order]
    # the ordinary arm keeps its own TP4 shard, quantized as the engine does (padded 576 -> 768, read as 576)
    w2_shards = []
    for _r in range(RANKS):
        _c = slice(_r * WS, (_r + 1) * WS)
        w2_shards.append(
            mx8_rows(np.ascontiguousarray(w2b[:, _c]),
                     np.ascontiguousarray(w2s[:, _c.start // 32 : _c.stop // 32]))
        )

    X = np.zeros((4 * H, T), np.float32)
    X[:H] = (0.5 * rng.standard_normal((H, T))).astype(np.float32)
    c = np.zeros((T, 24), np.float32)
    c[:, 0] = 1.0
    for j in range(4):
        c[:, 8 + 5 * j] = 1.0
    p = (0.1 * rng.standard_normal((H, T))).astype(np.float32)
    ffn_norm = (1.0 + 0.02 * rng.standard_normal(H)).astype(np.float32)
    gate = (0.02 * rng.standard_normal((E, H))).astype(np.float32)
    bias = (0.3 * rng.standard_normal(E)).astype(np.float32)

    shared = L.Dims(hidden=H, heads=64, head_dim=512, q_lora=1536, o_lora=1024, groups=8, expert=WF,
                    experts=E, top=K, vocab=16160, eps=1e-20, hc_iters=20, hc_eps=1e-6, limit=LIM,
                    route_scale=RSCALE, ranks=RANKS, gather_tokens=0)
    tp = replace(shared, expert=WS)

    common = {"X": X, "c": c, "p": p, "ffn_norm": ffn_norm, "router": kperm(gate),
              "router_bias": bias, "meta": np.array([0, T, 0, 0], np.int32),
              "one": np.ones(1, np.float32), "dep": np.zeros(64, np.float32),
              "rt": np.zeros((64, T), np.float32),
              "hcf_fn": np.zeros((4 * H, 32), np.float32), "hcf_base": np.zeros(24, np.float32),
              "hcf_scale": np.ones(3, np.float32)}
    runA = Run(device, recipes, L.cp4_route_graph(device, shared, T))
    inA = {**common, "sh_w13": sh_w13, "sh_w13.s": sh_w13_s, "sh_w2": sh_w2, "sh_w2.s": sh_w2_s,
           "cp4_xq": np.zeros((H, T), np.uint8), "cp4_xs": np.zeros((1, T), np.float32),
           "cp4_ids": np.zeros((64, T), np.int32), "cp4_wts": np.zeros((64, T), np.float32),
           "cp4_sh": np.zeros((H, T), np.uint16), "cp4_sh_s": np.zeros((1, T), np.float32)}
    got = runA({k: v for k, v in inA.items() if k in runA.recipe.persistent},
               ["cp4_sh", "cp4_sh_s", "cp4_xq", "cp4_xs", "cp4_ids", "cp4_wts", "X_out", "c_out"])
    sh = (got["cp4_sh"].astype(np.uint32) << 16).view(np.float32).T
    shs = got["cp4_sh_s"].astype(np.float32).reshape(-1)
    # THE RAW PRODUCT IS ROW-PERMUTED. `fp8_gemm_bf16` writes tensor row j to output row j, and the loader
    # row-permutes `sh_w2` by `even_odd_rows`, so the product's rows are `even_odd_rows` order; the ordinary
    # arm's `p_out` is `ds_xsum`'s OUTPUT, whose bf16 widening (the inverse of `pack_sigma`) lands them back in
    # natural order. Undo the permutation here so the two arms are compared in the same order.
    sh = np.ascontiguousarray(sh[np.argsort(order)])

    # the ordinary arm: four TP4 shards, route weights zeroed so p_out is exactly sh*shs
    tpr = replace(tp, route_scale=0.0)
    total = np.zeros((H, T), np.float64)
    for r in range(RANKS):
        rows = slice(r * WS, (r + 1) * WS)
        # the shard's own slice of the SAME weights the round gathers: rows of w1/w3, columns of w2 (already
        # row-permuted above), so a wrong shard placement cannot cancel out
        g = L.ffn_graph(device, tpr, T, paged=True)
        runB = Run(device, recipes, g)
        inB = {**common, "sh_w13": np.concatenate([full1.bytes[rows], full3.bytes[rows]]),
             "sh_w13.s": np.concatenate([full1.row_scales[rows], full3.row_scales[rows]]),
             # THE LOADER'S OWN LAYOUT: `weights.py` row-permutes a bf16 product's weight by
             # `even_odd_rows` so that `ds_xsum`'s widening (`v_convert_bf16_to_f32_all_b`) needs no shuffle.
             # Handing this arm natural-order bytes while permuting its scales made the two arms disagree by a
             # row permutation and cost five device runs to see.
             "sh_w2": np.ascontiguousarray(w2_shards[r].bytes[order]),
             "sh_w2.s": w2_shards[r].row_scales[order],
             "x13": np.zeros((2 * WS * H // 2, E), np.uint8),
             "x13.s": np.zeros((2 * WS * H // 32, E), np.uint8),
             "x13.k": np.full(E, -10, np.int32),
             "x13.c": np.full((2 * WS, E), 2.0**-10, np.float32),
             "x2": np.zeros((H * WS // 2, E), np.uint8),
             "x2.s": np.zeros((H * WS // 32, E), np.uint8),
             "x2.k": np.full(E, -10, np.int32),
             "x2.c": np.full((H, E), 2.0**-10, np.float32)}
        out = runB({k: v for k, v in inB.items() if k in runB.recipe.persistent},
                   ["p_out", "X_out", "c_out"])["p_out"].astype(np.float64).T
        total += out
        g.destroy()

    def cmp(name, a, b):
        a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        print(f"  {name:10s} |round| {np.linalg.norm(a):.4f} |ordinary| {np.linalg.norm(b):.4f} "
              f"rel {rel:.3e} cos {cos:+.6f}")
        return rel, cos

    print(f"shared expert: |sh| {np.linalg.norm(sh):.4f} shs {shs[0]:.8g} "
          f"|sh*shs| {np.linalg.norm(sh * shs[None, :]):.4f}")
    rel, cos = cmp("sh*shs", sh * shs[None, :], total)
    assert cos > 0.999 and rel < 1e-2, f"shared expert differs: rel {rel:.3e} cos {cos:+.6f}"
