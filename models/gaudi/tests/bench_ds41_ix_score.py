#!/usr/bin/env python3
"""The index score tile, stage by stage, on one card: where the milliseconds of one tile actually go.

No engine boot, no server, one card (``RESIN_GAUDI_CARD``). The tile is the production prefill shape:
``C = INDEX_KEYS = 2048`` keys x ``T = 2048`` columns, ``S = ix_slots = 16`` slots of ``qb = 128`` columns,
``INDEX_HEADS = 32`` heads of ``INDEX_DIM = 128`` dims, ``parts = 4``.

The score path of one tile is four stages (``index_score_graph``'s prefill branch):

  gather   rg_ds_ix_gather_f4_f32   arena fp4 rows -> (codes, scales, sk, ktab, ids)
  dequant  rg_mx4_decs_f32          fp4 -> fp8, per-32 e8m0 scale folded into the exponent
  gemm     batch_gemm (MME)         (D, M, S) fp8 x (D, C, S) fp8 -> (C, M, S) bf16   [per-head products]
  qacc     rg_ds_ix_qacc_tile_f32   relu + weighted head reduce -> (C, T) f32          [TPC]

Each case below is measured with the production ops and shapes; the only thing that changes between cases is
WHICH ops are in the graph, so the differences are the stages' own costs.

  usage: bench_ds41_ix_score.py [--reps 9] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import time

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import Graph, RecipeCache
from resin_models_gaudi.synapse.runtime import F8, F32, I32, U8, open_device

T = 2048          # columns of one prefill chunk (the production bucket)
QB = 128          # QUERY_BLOCK
C = L.INDEX_TILE  # 2048 keys per tile (INDEX_KEYS in model.py)
S = 16            # ix_slots at T=2048
P = 4             # parts
SP = S // P       # slots per part
NH, D = L.INDEX_HEADS, L.INDEX_DIM   # 32 heads of 128 dims
M = NH * QB       # 4096 (head, token) pairs per slot
NB = 16           # arena blocks the fixture builds
PR = 1024         # rows per arena block
PAIR = 97         # arena row stride per 128-key page (the fixture's)

_device_sync = None


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def timeit(fn, reps):
    """min of `reps` launch+sync walls: the launch is ~44 us against millisecond stages, so a wall is the
    stage. min, not mean -- the first rep pays the recipe's first-launch path and co-tenant noise is one-sided."""
    fn()
    _device_sync()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _device_sync()
        samples.append(time.perf_counter() - t0)
    return min(samples) * 1e3, statistics.median(samples) * 1e3


def main() -> None:
    global _device_sync
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    _device_sync = device.sync
    import pathlib

    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))
    d = dims()
    out = {}

    # ---- inputs: a real fp4 arena (rg_ds_store_f4_f32) and on-device slot records, exactly as the prefill
    # fill builds them for one tile whose columns sit at the end of the tile's key range.
    rng = np.random.default_rng(7)
    pages = C // 128
    pos = np.arange(T) + (C - T)
    vis = (pos + 1).astype(np.int32)
    blk = np.zeros((2, T), np.int32)  # FCD-first: lane 0 = the block position, lane 1 = its visible count
    for b in range(T // QB):
        blk[0, b * QB] = pos[b * QB]
        blk[1, b * QB] = vis[b * QB + QB - 1]
    ixkeys = (rng.standard_normal((C, D)) * 3.0).astype(np.float32)
    rows = np.full((8, C), -1, np.int32)
    rows[0] = (np.arange(C) // 128) * PAIR
    rows[1] = np.arange(C) % 128
    cmp_blocks = np.full((T, pages), -1, np.int32)
    for c in range(T):
        npg = -(-int(vis[c]) // 128)
        cmp_blocks[c, :npg] = np.arange(npg) * PAIR
    q8 = rng.integers(0, 0x78, (D, NH * T), dtype=np.uint8)
    q8 = np.where(rng.integers(0, 2, (D, NH * T)), q8 | 0x80, q8).astype(np.uint8)
    qs = np.ones(NH * T, np.float32)
    w = rng.uniform(0.2, 1.0, (NH, T)).astype(np.float32)

    store = Graph(device, "bench_store")
    at = store.input("arena", (512, PR, NB), U8)
    store.node("rg_ds_store_f4_f32",
               [at, store.input("rows", (8, C), I32), store.input("lat", (512, C), F32),
                store.input("ix", (D, C), F32)], [store.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((NB, PR, 512), np.uint8), "sink": np.zeros((1, 64), np.int32), "rows": rows,
        "lat": np.zeros((C, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(store)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena_np = device.d2h(sa["arena"], (NB, PR, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    store.destroy()

    addr = {n: _malloc_upload(device, a) for n, a in {
        "arena": arena_np, "cmp_blocks": cmp_blocks, "cmp_loff": np.zeros(64, np.int32),
        "ix_q8": np.ascontiguousarray(q8), "ix_qs": qs, "ix_w": w, "ix_vis": vis, "blk": blk,
        "dep": np.zeros(64, np.float32)}.items()}
    # slot records built on the HOST with the production semantics: slot s is query block s (columns
    # s*QB .. s*QB+QB-1), sees the tile's whole key range [0, C) at ratio 1, and starts at key 0.
    # (The device gslot kernel builds the same thing from `blk`; the bench does not need it, and a wrong
    # `blk` layout silently produced all-zero records -- which made the first run of this bench 10x too fast.)
    rec_np = np.zeros((S, 8), np.int32)
    rec_np[:, 0] = 0
    rec_np[:, 2] = np.arange(S) * QB   # qpos0
    rec_np[:, 3] = 0                    # key0 (the tile's first key)
    rec_np[:, 4] = C                    # klen (the whole tile is visible)
    rec_np[:, 5] = np.arange(S) * QB   # tok0 (the slot's first column)
    rec_np[:, 6] = 1                    # ratio
    rec = _malloc_upload(device, rec_np)
    gb = _malloc_upload(device, np.zeros((1, 64), np.int32))
    print(f"slot records (S={S}): key0={rec_np[:, 3].tolist()} klen={rec_np[:, 4].tolist()} "
          f"tok0={rec_np[:, 5].tolist()}", flush=True)

    allocs = list(addr.values()) + [rec, gb]

    def run(name, graph, bind, keep):
        rc = recipes.compile(graph)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        ms, med = timeit(rc.launch, args.reps)
        out[name] = {"min_ms": round(ms, 3), "median_ms": round(med, 3), "reps": args.reps}
        print(f"{name:22s} {ms:8.3f} ms  (median {med:8.3f})", flush=True)
        graph.destroy()
        for a in keep:
            device.free(a)
        return ms

    # ---- 1. the production tile: gather + dequant + gemm + qacc
    score_buf = _malloc_upload(device, np.zeros((C, T), np.float32))
    sink = _malloc_upload(device, np.zeros((2 * P, 64), np.int32))
    g = L.index_score_graph(device, d, T, S, C, NB, C, query_block=QB, parts=P, cpages=pages)
    bind = {**addr, "ix_score": score_buf}
    for p in range(P):
        bind[f"ix_slots.p{p}"] = rec + 4 * 8 * SP * p
        bind[f"ix_sink.p{p}"] = sink + 256 * p
    full = run("full_tile", g, bind, [score_buf, sink])

    # ---- 2. the MME GEMM alone: per-head products (C, M, S) bf16, one batch per slot
    qs_b = _malloc_upload(device, np.zeros((D, M, S), np.uint8))
    ks_b = _malloc_upload(device, np.zeros((D, C, S), np.uint8))
    sc_b = _malloc_upload(device, np.zeros((C, M, S), np.uint16))  # bf16 bits
    lg = L.LayerGraph(device, f"bench_gemm_S{S}", d, T)
    a, b = lg.input("qs", (D, M, S), F8), lg.input("ks", (D, C, S), F8)
    sc = lg.input("sc", (C, M, S), L.BF16)
    lg.node("batch_gemm", [a, b], [sc], L.GEMM_NT)
    gemm = run("gemm_only", lg.g, {"qs": qs_b, "ks": ks_b, "sc": sc_b}, [qs_b, ks_b, sc_b])

    # ---- 3. the TPC head reduce alone, reading the same (C, M, S) bf16 slab
    sc_r = _malloc_upload(device, np.zeros((C, M, S), np.uint16))
    w_b = _malloc_upload(device, w)
    sq_b = _malloc_upload(device, np.zeros((M, S), np.float32))
    sk_b = _malloc_upload(device, np.zeros((C, S), np.float32))
    sc_out = _malloc_upload(device, np.zeros((C, T), np.float32))
    sink2 = _malloc_upload(device, np.zeros((1, 64), np.int32))
    lg = L.LayerGraph(device, f"bench_qacc_S{S}", d, T)
    lg.node("rg_ds_ix_qacc_tile_f32",
            [lg.input("sc", (C, M, S), L.BF16), lg.input("w", (NH, T), F32),
             lg.input("slots", (8, S), I32), lg.input("score", (C, T), F32),
             lg.input("sq", (M, S), F32), lg.input("sk", (C, S), F32)],
            [lg.input("sink", (64, 1), I32)], struct.pack("f", L.INDEX_SCALE))
    qacc = run("qacc_only", lg.g, {"sc": sc_r, "w": w_b, "slots": rec, "score": sc_out,
                                   "sq": sq_b, "sk": sk_b, "sink": sink2},
               [sc_r, w_b, sq_b, sk_b, sc_out, sink2])

    # ---- 4. gather + dequant alone, kept alive by copies of sk and the fp8 keys to persistent tensors
    sk_out = _malloc_upload(device, np.zeros((C * SP,), np.float32))
    dec_out = _malloc_upload(device, np.zeros((D * C * SP,), np.uint8))
    lg = L.LayerGraph(device, f"bench_gather_S{S}", d, T)
    codes = lg.tensor((D // 2, C, SP), U8)
    scales = lg.tensor((D // 32, C, SP), U8)
    sk = lg.tensor((C, SP), F32)
    ktab = lg.tensor((C, SP), I32)
    ids = lg.tensor((C, SP), I32)
    lg.node("rg_ds_ix_gather_f4_f32",
            [lg.arena(NB), lg.input("cmp_blocks", (pages, T), I32), lg.input("slots", (8, SP), I32),
             lg.dep(), lg.input("cmp_loff", (64,), I32)], [codes, scales, sk, ktab, ids],
            struct.pack("i", 128))
    dec = lg.tensor((D, C * SP), F8)
    lg.node("rg_mx4_decs_f32",
            [lg.view(codes, (D // 2, C * SP)), lg.view(scales, (D // 32, C * SP)),
             lg.view(ids, (C * SP,)), lg.view(ktab, (C * SP,))], [dec], struct.pack("ii", 0, 0))
    lg.node("reshape", [lg.view(sk, (C * SP,))], [lg.input("skout", (C * SP,), F32)])
    lg.node("reshape", [lg.view(dec, (D, C * SP))], [lg.input("decout", (D * C * SP,), F8)])
    gath = run("gather_dequant", lg.g,
               {"arena": addr["arena"], "cmp_blocks": addr["cmp_blocks"], "cmp_loff": addr["cmp_loff"],
                "slots": rec, "dep": addr["dep"], "skout": sk_out, "decout": dec_out},
               [sk_out, dec_out])

    flop = 2 * C * (NH * T) * D            # one tile: keys x (heads x columns) x dims
    bf16_bytes = C * (NH * T) * S * 2      # per-head products written, and read again by qacc
    print(f"\nfull {full:.3f} ms = gemm {gemm:.3f} + qacc {qacc:.3f} + gather {gath:.3f} = "
          f"{gemm + qacc + gath:.3f} ms (residual {full - gemm - qacc - gath:+.3f})", flush=True)
    print(f"tile FLOPs {flop / 1e9:.2f} G -> {flop / (gemm * 1e-3) / 1e12:.2f} TFLOP/s on the MME stage",
          flush=True)
    print(f"per-head slab {bf16_bytes / 2**20:.1f} MiB written, read again by qacc: "
          f"{2 * bf16_bytes / (qacc * 1e-3) / 1e12:.2f} TB/s on the TPC stage", flush=True)
    for a in allocs:
        device.free(a)
    if args.json:
        out["_flop_per_tile"] = flop
        out["_slab_bytes"] = bf16_bytes
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
