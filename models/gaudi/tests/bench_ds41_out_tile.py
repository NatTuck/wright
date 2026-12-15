#!/usr/bin/env python3
"""The prefill attention output tile, one card, geometry sweep: what the block count costs.

No engine boot, no server, one card (``RESIN_GAUDI_CARD``). The production prefill shape: ``T = 2048``
columns of one chunk, ``D = 512`` latent dim, ``nh = 16`` heads on this rank (TP4 of 64), the unified
640-key stream = one window block (``WINDOW = 128`` keys, fp8) + the listed set (``INDEX_TOP = 512`` keys,
fp4). The only thing that changes between cases is the BLOCKING of that stream and the query-tile width --
the same keys, the same queries, the same kernels.

Why blocking is the question: each block round-trips the loop-carried ``acc_o (D, nh, Q)`` f32 accumulator
and adds one serialized gather -> dequant -> QK -> softmax -> PV -> acc step. The shipping geometry
(``f20406e``) blocks the stream at a shared ``B = 128``, so the listed set is FOUR blocks and the recipe is
5 blocks / 10 GEMMs per query tile. OneCat's short-context reference
(``vllm_gaudi/ops/deepseek_v41_prefill_mla.py``) instead gathers all <=640 keys once per query tile and runs
ONE wide QK / softmax / PV -- N = 640, not 128. This bench prices that difference on the real kernels.

usage: bench_ds41_out_tile.py [--reps 9] [--json out.json]

The projection to tok/s at 4k uses the decomposition in
``measurements/prefill-pipeline/ATTRIBUTION.md`` + the ``f20406e`` ladder: at 4k the wall is 1 234 ms for
4 037 tokens, and ``out_tile`` is the visible-independent per-chunk term (``(T/Q) * 38 layers`` launches).
So a launch-time change moves the wall by ``2 chunks * 38 layers * (T/Q) * delta_ms``.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import numpy as np

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import open_device

T = 2048  # columns of one prefill chunk (the production bucket)
NB = 64  # arena blocks the fixture allocates (the tile gather only walks the pages it is given)
CPAGES = 64  # cmp_blocks rows
WP = 4096  # win_pages entries
LAYERS = 38  # compressed layers that run out_tile per chunk (compress_ratios 2..39)
WALL_4K = 1234.0  # ms, f20406e ladder: 4037 tokens at 3272 tok/s
TOK_4K = 4037
CHUNKS_4K = 2  # 4037 tokens at prefill_chunk_size 2048
# The production out_tile milliseconds per chunk at 4k. THIS is the number a ratio must be applied to --
# the bench's own ms/launch cannot be used directly, because `timeit` syncs after every launch and so
# inflates the ABSOLUTE by ~2.4x (see the deflation print below). Two independent derivations agree:
# ATTRIBUTION.md's per-chunk shares deflated by 1.64 give 351 ms/chunk, and the 32k device trace's
# uninstrumented TPC union normalised against the ladder's fitted per-chunk floor gives ~279. The
# 2026-11-29 4k boot settled it: -25.4% of 260 ms/chunk x 2 chunks = -132 ms, and the wall moved
# 1234 -> 1100 ms (-134), i.e. 3 222 -> 3 686 tok/s.
REAL_OUT_TILE = 260.0  # ms/chunk at 4k

_device_sync = None


def dims():
    return L.Dims(hidden=256, heads=16, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def set_geometry(win_blk: int, list_blk: int) -> None:
    """The three module globals the tile graph reads. ``attention_out_tile_graph`` resolves them at build
    time, so patching them is exactly the production knob."""
    L.ATTN_WIN_BLK, L.ATTN_LIST_BLK = win_blk, list_blk
    L.ATTN_WIN_BLOCKS = L.WINDOW // win_blk
    L.ATTN_LIST_BLOCKS = L.INDEX_TOP // list_blk
    L.ATTN_BLOCKS = L.ATTN_WIN_BLOCKS + L.ATTN_LIST_BLOCKS


def timeit(fn, reps):
    """min of `reps` launch+sync walls. min, not mean: the first rep pays the recipe's first-launch path and
    a co-tenant's noise is one-sided."""
    fn()
    _device_sync()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _device_sync()
        samples.append(time.perf_counter() - t0)
    return min(samples) * 1e3, statistics.median(samples) * 1e3


def fill(shape, dtype):
    """A buffer of the right size for a persistent input; values are irrelevant to timing, and the kernels
    only need the arena/tables to be addressable."""
    if dtype == L.F32:
        return np.zeros(shape, np.float32)
    if dtype == L.I32:
        return np.zeros(shape, np.int32)
    if dtype == L.U8:
        return np.zeros(shape, np.uint8)
    if dtype == L.BF16:
        return np.zeros(shape, np.uint16)
    if dtype == L.F8:
        return np.zeros(shape, np.uint8)
    raise SystemExit(f"bench: no fixture for dtype {dtype}")


def dense_band(device, recipes, d, Q, reps):
    """The dense-band window GEMM pair against the window block's batched pair.

    Design: /tmp/managerial-jay/dense-band-window-design.md. For a query tile of ``Q`` columns the window
    keys of all columns are ONE contiguous band of ``Q + 127`` positions (383 at ``Q = 256``, padded to
    ``N = 384``), where the current window block gathers ``Q * 128`` key-columns (85.6x redundant) and runs
    both GEMMs batched over ``Q`` at ``M = nh``.

      batched (today)  QK  batch=Q, M=nh,   N=128, K=D     PV  batch=Q, M=nh,   N=D, K=128
      dense band       QK  batch=1, M=nh*Q, N=384, K=D     PV  batch=1, M=nh*Q, N=D, K=384

    The dense pair does 3x the FLOPs (384 vs 128 keys) and pays only if its FLOP RATE is >= ~4x the
    batched pair's, i.e. if the dense pair's milliseconds are <= 0.75x the batched pair's. The kernels are
    the existing ``batch_gemm`` (no new GEMM kernel), which is why this is a bench and not a build.
    """
    D, nh = d.head_dim, d.heads
    out = {}

    def run(label, g, flops):
        rc = recipes.compile(g)
        addr = {}
        try:
            for name, t in rc.persistent.items():
                a = fill(t.shape, t.dtype)
                addr[name] = device.malloc(max(int(a.nbytes), 256))
                device.h2d(addr[name], np.ascontiguousarray(a))
                rc.bind(name, addr[name])
            ms, med = timeit(rc.launch, reps)
            tflops = flops / (ms * 1e-3) / 1e12
            out[label] = {"min_ms": round(ms, 4), "median_ms": round(med, 4),
                          "flops": flops, "tflops": round(tflops, 1),
                          "workspace_mib": round(rc.workspace / 2**20, 1)}
            print(f"  {label:22s} {ms:7.4f} ms  {tflops:6.1f} TFLOP/s  "
                  f"ws {rc.workspace / 2**20:7.1f} MiB", flush=True)
            return ms
        finally:
            for a in addr.values():
                device.free(a)
            g.destroy()

    # EVERY TENSOR IS A BOUND INPUT (the "in-place persistent output" pattern the tile graphs use): a graph
    # tensor with no producer is not allocated and the compile fails with status 26, and an unconsumed GEMM
    # output could be dropped. Here `sc` (the QK output) and `pv` (the PV output) are the gemms' persistent
    # outputs, and `P` (the softmax's bf16 probabilities, which the bench does not compute) is a bound input.
    # the batched window pair (today): one node pair, batch = Q, N = 128
    lg = L.LayerGraph(device, f"bench_band_batched_Q{Q}", d, Q)
    qt = lg.view(lg.input("q", (D, nh * Q), L.BF16), (D, nh, Q))
    ks = lg.input("ks", (D, 128, Q), L.BF16)
    sc = lg.input("sc", (128, nh, Q), L.F32)
    lg.node("batch_gemm", [qt, ks], [sc], L.GEMM_NT)
    P = lg.input("P", (128, nh, Q), L.BF16)
    pv = lg.input("pv", (D, nh, Q), L.F32)
    lg.node("batch_gemm", [P, ks], [pv], L.GEMM_NN)
    batched_flops = 2 * (nh * Q) * 128 * D * 2  # QK + PV
    batched = run("batched_N128", lg.g, batched_flops)

    # the dense band pair: batch = 1, M = nh * Q, N = 384 (Q + 127 padded to 128)
    N = ((Q + 127 + 127) // 128) * 128
    lg = L.LayerGraph(device, f"bench_band_dense_Q{Q}", d, Q)
    qa = lg.view(lg.input("q", (D, nh * Q), L.BF16), (D, nh * Q, 1))
    kb = lg.view(lg.input("ks", (D, N), L.BF16), (D, N, 1))
    sc = lg.input("sc", (N, nh * Q, 1), L.F32)
    lg.node("batch_gemm", [qa, kb], [sc], L.GEMM_NT)
    P = lg.input("P", (N, nh * Q, 1), L.BF16)
    pv = lg.input("pv", (D, nh * Q, 1), L.F32)
    lg.node("batch_gemm", [P, kb], [pv], L.GEMM_NN)
    dense_flops = 2 * (nh * Q) * N * D * 2
    dense = run(f"dense_N{N}", lg.g, dense_flops)

    out["_verdict"] = {
        "Q": Q, "N": N, "batched_ms": round(batched, 4), "dense_ms": round(dense, 4),
        "ms_ratio": round(dense / batched, 3),
        "tflops_ratio": round(out[f"dense_N{N}"]["tflops"] / out["batched_N128"]["tflops"], 2),
        "build_if_ms_ratio_le": 0.75,
        "go": bool(dense / batched <= 0.75),
    }
    print(f"  -> dense/batched ms ratio {dense / batched:.3f} "
          f"(FLOP-rate ratio {out[f'dense_N{N}']['tflops'] / out['batched_N128']['tflops']:.2f}x); "
          f"build the band kernels if the ms ratio is <= 0.75: "
          f"{'GO' if dense / batched <= 0.75 else 'NO-GO'}", flush=True)
    return out


def stages(device, recipes, d, Q, reps):
    """Which sub-term of the tile the milliseconds are in, at a FIXED total key count (640) and Q.

    The geometry sweep says what a blocking change buys; this says what it cannot touch. Both arms of each
    pair move the same keys and the same queries, so the difference is the shape of the work, not its size:

      gemm   the QK+PV pair over 640 keys as 1 wide GEMM each (N=640)  vs  5 GEMMs each (N=128)
      online+acc  the online softmax and the accumulator over 640 keys as 2 blocks vs 5
      ldec   the fp4 -> bf16 dequant of the SAME 640 keys (this change does not touch it)
      gather the listed gather of the SAME 640 keys (this change does not touch it)

    ``ldec`` and ``gather`` are the pair that no blocking choice can move, so they are the ceiling on what
    the block collapse can win -- and the case for (or against) attacking the fp4 store instead.
    """
    import struct as _struct

    D, nh = d.head_dim, d.heads
    out = {}

    def run(label, g, bind):
        rc = recipes.compile(g)
        addr = {}
        try:
            for name, t in rc.persistent.items():
                a = fill(t.shape, t.dtype)
                addr[name] = device.malloc(max(int(a.nbytes), 256))
                device.h2d(addr[name], np.ascontiguousarray(a))
                rc.bind(name, addr[name])
            ms, med = timeit(rc.launch, reps)
            out[label] = {"min_ms": round(ms, 3), "median_ms": round(med, 3),
                          "workspace_mib": round(rc.workspace / 2**20, 1)}
            print(f"  {label:26s} {ms:7.3f} ms", flush=True)
            return ms
        finally:
            for a in addr.values():
                device.free(a)
            g.destroy()

    # ---- the QK+PV pair, wide (1 block of 640) against blocked (5 of 128)
    for label, blocks in (("gemm_wide_1x640", [640]), ("gemm_blocked_5x128", [128] * 5)):
        lg = L.LayerGraph(device, f"bench_tile_gemm_{label}", d, Q)
        q_tile = lg.input("q", (D, nh * Q), L.BF16)
        qt = lg.view(q_tile, (D, nh, Q))
        for i, b in enumerate(blocks):
            # every tensor that no node PRODUCES has to be a bound input: a non-persistent graph tensor
            # with no producer is not allocated, and the compile fails with status 26 (which is generic
            # and reads as an OOM -- it is not).
            ks = lg.input(f"ks{i}", (D, b, Q), L.BF16)
            sc = lg.tensor((b, nh, Q), L.F32)
            lg.node("batch_gemm", [qt, ks], [sc], L.GEMM_NT)
            P = lg.tensor((b, nh, Q), L.BF16)
            lg.node("rg_ds_attn_online_f32",
                    [sc, lg.input(f"mx{i}", (nh, Q), L.F32), lg.input(f"sm{i}", (nh, Q), L.F32),
                     lg.input(f"idx{i}", (b, Q), L.I32)],
                    [P, lg.tensor((nh, Q), L.F32), lg.tensor((nh, Q), L.F32),
                     lg.tensor((nh, Q), L.F32)],
                    _struct.pack("fii", d.scale, nh, b))  # fmt: skip
            pv = lg.tensor((D, nh, Q), L.F32)
            lg.node("batch_gemm", [P, ks], [pv], L.GEMM_NN)
            lg.node("rg_ds_attn_acc_f32", [lg.input(f"acc{i}", (D, nh, Q), L.F32),
                                          lg.input(f"ss{i}", (nh, Q), L.F32), pv],
                    [lg.input(f"accout{i}", (D, nh, Q), L.F32)])  # fmt: skip
        run(label, lg.g, {})

    # ---- the dequant alone, over the same 640 keys (one launch, the collapsed shape)
    lg = L.LayerGraph(device, f"bench_tile_ldec_Q{Q}", d, Q)
    codes = lg.input("codes", (D // 2, 640 * Q), L.U8)
    scales = lg.input("scales", (D // 16, 640 * Q), L.U8)
    ks2 = lg.tensor((D, 640 * Q), L.BF16)
    lg.node("rg_ds_ldec_f4_f32", [codes, scales], [ks2])
    lg.node("reshape", [lg.view(ks2, (D * 640 * Q,))], [lg.input("sink", (D * 640 * Q,), L.BF16)])
    run("ldec_640keys", lg.g, {})

    # ---- the listed gather alone, over the same 640 keys
    lg = L.LayerGraph(device, f"bench_tile_gather_Q{Q}", d, Q)
    codes = lg.tensor((D // 2, 640, Q), L.U8)
    scales = lg.tensor((D // 16, 640, Q), L.U8)
    idx = lg.tensor((640, Q), L.I32)
    lg.node("rg_ds_gather_list_blk_f4_f32",
            [lg.arena(NB), lg.input("ix_list", (L.INDEX_TOP, T), L.I32),
             lg.input("cmp_blocks", (CPAGES, T), L.I32), lg.input("cmp_loff", (64,), L.I32),
             lg.input("ix_lslots", (8, T), L.I32), lg.input("tile_off", (1,), L.I32), lg.dep()],
            [codes, scales, idx], _struct.pack("iiii", 0, 640, Q, 0))  # fmt: skip
    lg.node("reshape", [lg.view(codes, (D // 2 * 640 * Q,))],
            [lg.input("csink", (D // 2 * 640 * Q,), L.U8)])  # fmt: skip
    run("gather_640keys", lg.g, {})
    return out


def main() -> None:
    global _device_sync
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--json", default="")
    ap.add_argument("--stages", action="store_true", help="also run the fixed-key-count stage ablation")
    ap.add_argument("--dense-band", action="store_true",
                    help="also time the dense-band window GEMM pair against the batched pair")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    _device_sync = device.sync
    import pathlib

    recipes = RecipeCache(device, pathlib.Path("/tmp/track-b-4k/bench-recipes"))
    d = dims()
    out = {}

    cases = [
        # (label, win_blk, list_blk, Q)  -- the control is the shipping geometry at f20406e
        ("5blk_128_Q256", 128, 128, 256),
        ("2blk_512_Q256", 128, 512, 256),
        ("3blk_256_Q256", 128, 256, 256),
        ("2blk_512_Q128", 128, 512, 128),
        ("5blk_128_Q128", 128, 128, 128),
        ("5blk_128_Q512", 128, 128, 512),
        ("2blk_512_Q512", 128, 512, 512),
    ]

    for label, win_blk, list_blk, Q in cases:
        set_geometry(win_blk, list_blk)
        g = L.attention_out_tile_graph(device, d, T, NB, CPAGES, win_slots=1, win_keys=2048,
                                       win_pages=WP, tile_q=Q)
        rc = recipes.compile(g)
        addr = {}
        try:
            for name, t in rc.persistent.items():
                a = fill(t.shape, t.dtype)
                addr[name] = device.malloc(max(int(a.nbytes), 256))
                device.h2d(addr[name], np.ascontiguousarray(a))
            for name in rc.persistent:
                rc.bind(name, addr[name])
            ms, med = timeit(rc.launch, args.reps)
            launches = (T // Q) * LAYERS
            chunk = launches * ms
            out[label] = {"min_ms": round(ms, 3), "median_ms": round(med, 3), "workspace_mib":
                          round(rc.workspace / 2**20, 1), "nodes": len(g.tensors), "blocks": L.ATTN_BLOCKS,
                          "Q": Q, "launches_per_chunk": launches, "out_tile_ms_per_chunk": round(chunk, 1)}
            print(f"{label:16s} {ms:7.3f} ms/launch  ws {rc.workspace / 2**20:7.1f} MiB  "
                  f"blocks {L.ATTN_BLOCKS}  launches/chunk {launches:4d}  "
                  f"out_tile {chunk:7.1f} ms/chunk", flush=True)
        finally:
            for a in addr.values():
                device.free(a)
            g.destroy()

    # ---- the projection. Everything except out_tile is unchanged, so the wall moves by CHUNKS_4K times the
    # per-chunk delta.
    #
    # THE RATIO TRANSFERS, THE MILLISECONDS DO NOT. `timeit` syncs after every launch, so every absolute here
    # carries the same multiplicative inflation f, and the bench's own delta carries f too. Projecting with the
    # bench's milliseconds therefore overstates the win by f -- which is exactly what this bench did on its
    # first run (it predicted 4 410 tok/s and the 4k boot delivered 3 686, a factor 2.4 that is f). Use
    # ratio x REAL_OUT_TILE. f is printed so the inflation is visible rather than assumed away.
    base = out["5blk_128_Q256"]["out_tile_ms_per_chunk"]
    f = base / REAL_OUT_TILE
    print(f"\n4k projection (wall {WALL_4K:.0f} ms = {CHUNKS_4K} chunks; production out_tile "
          f"{REAL_OUT_TILE:.0f} ms/chunk; bench inflation f = {f:.2f}x):")
    for label, r in out.items():
        ratio = r["out_tile_ms_per_chunk"] / base
        wall = WALL_4K - CHUNKS_4K * REAL_OUT_TILE * (1.0 - ratio)
        out[label]["projected_4k_tok_s"] = round(TOK_4K / wall * 1e3)
        out[label]["ratio_vs_production"] = round(ratio, 4)
        print(f"  {label:16s} {100 * (ratio - 1):+5.1f}% vs production  ws {r['workspace_mib']:6.1f} MiB"
              f"  -> wall {wall:7.0f} ms = {TOK_4K / wall * 1e3:5.0f} tok/s")

    if args.stages:
        print("\n=== stage ablation at a fixed 640 keys/tile (what a blocking change cannot touch) ===")
        st = stages(device, recipes, d, 256, args.reps)
        out["_stages"] = st
        wide, blocked = st["gemm_wide_1x640"]["min_ms"], st["gemm_blocked_5x128"]["min_ms"]
        print(f"  -> blocking the GEMM pair alone costs {blocked - wide:+.3f} ms/launch "
              f"({100 * (wide / blocked - 1):+.1f}% for the wide form)")
        print(f"  -> the dequant ({st['ldec_640keys']['min_ms']:.3f} ms) and the gather "
              f"({st['gather_640keys']['min_ms']:.3f} ms) are geometry-independent: "
              f"{st['ldec_640keys']['min_ms'] + st['gather_640keys']['min_ms']:.3f} ms of every launch "
              f"that no blocking choice removes")

    if args.dense_band:
        print("\n=== dense-band window GEMM pair vs the batched window pair ===")
        out["_dense_band"] = dense_band(device, recipes, d, 256, args.reps)

    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
