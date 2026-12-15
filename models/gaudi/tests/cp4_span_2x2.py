"""The 2x2: `cp4_routed_graph` (the round) and `_paged_experts` (the ordinary paged path) on the SAME
synthetic weights and inputs, against one numpy oracle.

Sparse truth (a handful of columns), float32 accumulation, and the expert scales scaled so the SwiGLU clamp is
not saturated on every lane -- `sc = 0.5` on every route in the first version meant `max|hsw|` was pinned at the
clamp ceiling, which made the scale agree even when the direction was wrong.
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, "/home/nat/DeepseekFlash/wright-cp4/models/gaudi/tests")

import numpy as np
from test_ds41_kernels import (
    Run,
    bf16_round,
    fp8_byte,
    fp8_value,
    mx4_values,
    pow2_scale,
)

H, E, K, W, LIM, RSCALE = 5120, 384, 6, 576, 10.0, 1.5


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def case(seed, T):
    from resin_models_gaudi.deepseek_v41.weights import (
        EXACT_SPREAD,
        even_odd_rows,
        expert_k,
        slot_rows,
    )
    from resin_models_gaudi.glm5_3_flash.layers import paged_shape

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
        base = 117 + (e % 6)          # |w| ~ 2^-19..2^-14: |yy| O(1..10), the clamp stays clear
        for m in range(2):
            pick = rows[which == m]
            c13[e, which == m] = rng.integers(0, 256, (W, H // 2), dtype=np.uint8)[pick]
            s13[e, which == m] = rng.integers(base, base + 5, (W, H // 32), dtype=np.uint8)[pick]
        c2n[e] = rng.integers(0, 256, (H, W // 2), dtype=np.uint8)
        s2n[e] = rng.integers(base, base + 5, (H, W // 32), dtype=np.uint8)
    k13, k2 = expert_k(s13.reshape(E, -1)), expert_k(s2n.reshape(E, -1))
    log(f"EXACT_SPREAD {EXACT_SPREAD} spread s13 {int(s13.max()) - int(s13.min())} "
        f"s2n {int(s2n.max()) - int(s2n.min())} k13 {np.unique(k13).tolist()} k2 {np.unique(k2).tolist()} "
        f"k13==k2 {bool((k13 == k2).all())}")
    c2 = np.ascontiguousarray(c2n[:, order]).reshape(E, -1)
    s2 = np.ascontiguousarray(s2n[:, order]).reshape(E, -1)
    x13c = np.repeat(np.exp2(k13.astype(np.float32))[:, None], 2 * W, 1)
    x2c = np.repeat(np.exp2(k2.astype(np.float32))[:, None], H, 1)

    xs = np.array([pow2_scale(float(np.abs(rng.standard_normal(H)).max())) for _ in range(T)], np.float32)
    xq = np.empty((H, T), np.uint8)
    for i in range(T):
        xq[:, i] = fp8_byte(rng.standard_normal(H) / xs[i], np.zeros(H, np.int64))
    ids = np.zeros((64, T), np.int32)
    wts = np.zeros((64, T), np.float32)
    for i in range(T):
        pick = rng.choice(E, K, replace=False)
        ids[:K, i] = pick
        ww = rng.random(K)
        wts[:K, i] = RSCALE * ww / ww.sum()

    _psh, _P, _S = paged_shape(T, K, E, min_ps=64)
    dev = {
        "meta": np.array([0, T, 0, 0], np.int32),
        "cp4_xq": xq, "cp4_xs": xs.reshape(1, T), "cp4_ids": ids, "cp4_wts": wts,
        "cp4_moe_acc": np.zeros((H, T), np.uint16),  # bf16
        "cp4_zero_b": np.zeros((H, T), np.uint16), "cp4_zero": np.zeros((1, T), np.float32),
        "x13": c13.reshape(E, -1), "x13.s": s13.reshape(E, -1), "x13.k": k13, "x13.c": x13c,
        "x2": c2, "x2.s": s2, "x2.k": k2, "x2.c": x2c,
        "cp4_dbg_gidx": np.zeros(_S, np.int32), "cp4_dbg_bm": np.zeros((64, T), np.int32),
        "cp4_dbg_cntm": np.zeros((E, 24), np.int32), "cp4_dbg_po": np.zeros(E, np.int32),
        "cp4_dbg_pe": np.zeros(_P, np.int32),
        # no cp4_dbg_hq/cp4_dbg_hsl: `capture=False`, so the routed graph does not declare them
    }
    cols = sorted({0, 1, 2, min(511, T - 1), T // 2, max(0, T - 2), T - 1})
    truth, stage = {}, {}
    for i in cols:
        xv = (fp8_value(xq[:, i]) * xs[i]).astype(np.float32)
        acc = np.zeros(H, np.float32)
        for k in range(K):
            e = int(ids[k, i])
            W13 = mx4_values(c13[e].reshape(2 * W, H // 2), s13[e].reshape(2 * W, H // 32)).astype(np.float32)
            yy = bf16_round((W13 @ xv).astype(np.float32))
            gate = np.concatenate([yy[:w0], yy[2 * w0 : 2 * w0 + t]])
            up = np.concatenate([yy[w0 : 2 * w0], yy[2 * w0 + t :]])
            g = np.minimum(gate.astype(np.float64), LIM)
            u = np.clip(up.astype(np.float64), -LIM, LIM)
            hsw = g * (1.0 / (1.0 + np.exp(-g))) * u
            sc = pow2_scale(float(np.abs(hsw).max()))
            hv = (fp8_value(fp8_byte(hsw / sc, np.zeros(W, np.int64))) * sc).astype(np.float32)
            W2 = mx4_values(c2n[e].reshape(H, W // 2), s2n[e].reshape(H, W // 32)).astype(np.float32)
            y2k = bf16_round((W2 @ hv).astype(np.float32))
            acc += np.float32(wts[k, i]) * y2k
            stage[(i, k)] = (hsw, sc, y2k)
        truth[i] = acc.astype(np.float64)
    return dev, truth, stage, xq, xs, cols


def main():
    T = int(os.environ.get("SPAN_T", "512"))
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.graph import RecipeCache
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32, open_device

    log("building the case")
    dev, truth, stage, xq, xs, cols = case(7, T)
    log(f"case built, cols {cols}, |truth[0]| {np.linalg.norm(truth[0]):.4f}")
    dev0 = open_device(int(os.environ.get("RESIN_GAUDI_CARD", "0")))
    recipes = RecipeCache(dev0, tempfile.mkdtemp())
    d = L.Dims(hidden=H, heads=64, head_dim=512, q_lora=1536, o_lora=1024, groups=8, expert=W,
               experts=E, top=K, vocab=129280, eps=1e-20, hc_iters=20, hc_eps=1e-6,
               limit=LIM, route_scale=RSCALE, ranks=4)

    def report(name, got):
        rel = [float(np.linalg.norm(got[:, i] - truth[i]) / (np.linalg.norm(truth[i]) + 1e-30)) for i in cols]
        cos = [float(got[:, i] @ truth[i] / (np.linalg.norm(got[:, i]) * np.linalg.norm(truth[i]) + 1e-30))
               for i in cols]
        log(f"{name}: rel {np.round(rel, 4).tolist()}")
        log(f"{name}: cos {np.round(cos, 4).tolist()}")

    log("=== cp4_routed_graph")
    run = Run(dev0, recipes, L.cp4_routed_graph(dev0, d, T, min_page=64))
    got = ((run(dev, ["cp4_moe_acc"])["cp4_moe_acc"].astype(np.uint32) << 16).view(np.float32)
           .astype(np.float64).T)
    # sigma order -> natural (see `ds_xcomb`'s BF16_OUT)
    got = np.ascontiguousarray(got[np.argsort(even_odd_rows(H))])
    report("cp4_routed", got)

    log("=== CONTROL A: _paged_experts (the ordinary paged path, same weights and inputs)")
    lg = L.LayerGraph(dev0, f"ctl_paged_{T}", d, T)
    h32 = lg.input("h32", (H, T), F32)
    ids_i = lg.input("ids", (64, T), I32)
    wts_i = lg.input("wts", (64, T), F32)
    sh_i = lg.input("sh", (H, T), BF16)
    shs_i = lg.input("shs", (1, T), F32)
    L._paged_experts(lg, h32, ids_i, wts_i, sh_i, shs_i)
    # only the names `_paged_experts`' recipe declares
    adev = {
        "h32": (fp8_value(xq) * xs[None, :]).astype(np.float32),
        "ids": dev["cp4_ids"], "wts": dev["cp4_wts"],
        "sh": np.zeros((H, T), np.uint16), "shs": np.zeros((1, T), np.float32),
        "meta": dev["meta"],
        "x13": dev["x13"], "x13.s": dev["x13.s"], "x13.k": dev["x13.k"], "x13.c": dev["x13.c"],
        "x2": dev["x2"], "x2.s": dev["x2.s"], "x2.k": dev["x2.k"], "x2.c": dev["x2.c"],
    }
    gotA = Run(dev0, recipes, lg.g)(adev, ["p_out"])["p_out"].astype(np.float64).T
    report("paged_experts", gotA)


main()
