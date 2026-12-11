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
from test_ds41_kernels import Run, bf16_round, fp8_byte, fp8_value, mx4_values, pow2_scale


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


def _case(seed: int, T: int):
    """Synthetic MXFP4 expert slots (device layout) + the four routed tables, and the numpy truth."""
    from resin_models_gaudi.deepseek_v41.weights import even_odd_rows, expert_k, slot_rows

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

    dev = {
        "meta": np.array([0, T, 0, 0], np.int32),
        "cp4_xq": xq, "cp4_xs": xs.reshape(1, T), "cp4_ids": ids, "cp4_wts": wts,
        "cp4_moe_acc": np.zeros((H, T), np.float32),
        "cp4_zero_b": np.zeros((H, T), np.uint16), "cp4_zero": np.zeros((1, T), np.float32),
        "x13": c13.reshape(E, -1), "x13.s": s13.reshape(E, -1), "x13.k": k13, "x13.c": x13c,
        "x2": c2, "x2.s": s2, "x2.k": k2, "x2.c": x2c,
        "cp4_dbg_gidx": np.zeros(1, np.int32), "cp4_dbg_bm": np.zeros((64, T), np.int32),
        "cp4_dbg_cntm": np.zeros((E, 24), np.int32), "cp4_dbg_po": np.zeros(E, np.int32),
        "cp4_dbg_pe": np.zeros(1, np.int32),
        "cp4_dbg_hq": np.zeros(1, np.uint8), "cp4_dbg_hsl": np.zeros(1, np.float32),
    }

    truth = np.zeros((H, T), np.float64)
    stage = {}  # per (token, route) the SwiGLU'd activation and its scale, for the first few tokens
    for i in range(T):
        xv = fp8_value(xq[:, i]) * xs[i]
        for k in range(K):
            e = int(ids[k, i])
            W13 = mx4_values(c13[e].reshape(2 * W, H // 2), s13[e].reshape(2 * W, H // 32))
            yy = bf16_round((W13 @ xv).astype(np.float32))
            gate = np.concatenate([yy[:w0], yy[2 * w0 : 2 * w0 + t]])
            up = np.concatenate([yy[w0 : 2 * w0], yy[2 * w0 + t :]])
            g = np.minimum(gate.astype(np.float64), LIM)
            u = np.clip(up.astype(np.float64), -LIM, LIM)
            hsw = g * (1.0 / (1.0 + np.exp(-g))) * u
            sc = pow2_scale(float(np.abs(hsw).max()))
            hv = fp8_value(fp8_byte(hsw / sc, np.zeros(W, np.int64))) * sc
            W2 = mx4_values(c2n[e].reshape(H, W // 2), s2n[e].reshape(H, W // 32))
            y2k = bf16_round((W2 @ hv).astype(np.float32))
            truth[:, i] += float(wts[k, i]) * y2k
            if i < 3:
                stage[(i, k)] = (hsw, sc, y2k)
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
    """`cp4_routed_graph` at the round's real geometry (G = 4096, psh 7 / PS 128) against numpy."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    T = 4096
    dev, truth, _stage = _case(seed, T)
    g = L.cp4_routed_graph(device, _dims(), T, min_page=64)
    # `Run` reads a persistent tensor with its shape REVERSED (dim 0 is the contiguous one), so the (H, T)
    # accumulator comes back as (T, H)
    got = Run(device, recipes, g)(dev, ["cp4_moe_acc"])["cp4_moe_acc"].astype(np.float64).T
    rel = float(np.linalg.norm(got - truth) / (np.linalg.norm(truth) + 1e-30))
    print(f"cp4_routed T={T}: |truth| {np.linalg.norm(truth):.4f} |got| {np.linalg.norm(got):.4f} "
          f"rel {rel:.3e}")
    assert rel < 1e-2, f"cp4_routed_graph differs from numpy by {rel:.3e}"


@pytest.mark.parametrize("seed", [7])
def test_cp4_routed_page_size_does_not_change_the_result(device, recipes, seed):
    """The same 2048 tokens at PS 64 (T = 2048) and PS 128 (T = 4096, the rest weighted to zero)."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    dev, truth, _stage = _case(seed, 2048)
    small = Run(device, recipes, L.cp4_routed_graph(device, _dims(), 2048, min_page=64))(
        dev, ["cp4_moe_acc"]
    )["cp4_moe_acc"].astype(np.float64).T

    big_dev = {k: v for k, v in dev.items()}
    big_dev["meta"] = np.array([0, 4096, 0, 0], np.int32)
    for name in ("cp4_xq", "cp4_moe_acc"):
        a = np.zeros((H, 4096), big_dev[name].dtype)
        a[:, :2048] = dev[name]
        big_dev[name] = a
    for name in ("cp4_xs", "cp4_zero"):
        a = np.zeros((1, 4096), big_dev[name].dtype)
        a[:, :2048] = dev[name]
        big_dev[name] = a
    for name in ("cp4_ids", "cp4_wts", "cp4_zero_b", "cp4_dbg_bm"):
        a = np.zeros((64, 4096), big_dev[name].dtype) if name != "cp4_zero_b" else np.zeros((H, 4096), big_dev[name].dtype)
        a[:, :2048] = dev[name]
        big_dev[name] = a
    from resin_models_gaudi.glm5_3_flash.layers import paged_shape

    _psh, _P, _S = paged_shape(4096, K, E, min_ps=64)
    big_dev["cp4_dbg_gidx"] = np.zeros(_S, np.int32)
    big_dev["cp4_dbg_pe"] = np.zeros(_P, np.int32)
    big_dev["cp4_dbg_hq"] = np.zeros((W, 1, _S), np.uint8)
    big_dev["cp4_dbg_hsl"] = np.zeros((1, _S), np.float32)
    big_dev["cp4_dbg_cntm"] = np.zeros((E, 24), np.int32)
    big_dev["cp4_dbg_po"] = np.zeros(E, np.int32)
    big = Run(device, recipes, L.cp4_routed_graph(device, _dims(), 4096, min_page=64))(
        big_dev, ["cp4_moe_acc"]
    )["cp4_moe_acc"].astype(np.float64).T[:, :2048]
    rel = float(np.linalg.norm(big - small) / (np.linalg.norm(small) + 1e-30))
    print(f"page size: |PS64| {np.linalg.norm(small):.4f} |PS128| {np.linalg.norm(big):.4f} rel {rel:.3e}")
    assert rel < 1e-2, f"the page size changes the routed product by {rel:.3e}"
