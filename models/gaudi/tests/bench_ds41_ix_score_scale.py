#!/usr/bin/env python3
"""Trust check for bench_ds41_ix_score.py: does each stage's time SCALE with the data it must touch?

A stage that reads 268 MiB in 37 us is reading at 7 TB/s, i.e. it is not reading. This script runs the two
stages whose cost is in doubt (the MME per-head GEMM and the TPC head reduce) at three tile widths and prints
the scaling exponent. Linear in C = the work is real; flat = the launch is what was measured.

  usage: bench_ds41_ix_score_scale.py [--reps 7]
"""
from __future__ import annotations

import argparse
import struct
import time

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import F8, F32, I32, open_device

QB, S, P = 128, 16, 4
NH, D = L.INDEX_HEADS, L.INDEX_DIM
M = NH * QB


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    device = open_device(None)
    d = dims()
    import pathlib

    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))

    def timeit(fn):
        fn()
        device.sync()
        xs = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn()
            device.sync()
            xs.append(time.perf_counter() - t0)
        return min(xs) * 1e3

    print(f"{'C':>7} {'gemm ms':>9} {'qacc ms':>9} {'gemm GiB/s':>11} {'qacc GiB/s':>11}")
    rows = []
    for C in (512, 2048, 8192):
        T = 2048
        qs_b = _malloc_upload(device, np.zeros((D, M, S), np.uint8))
        ks_b = _malloc_upload(device, np.zeros((D, C, S), np.uint8))
        sc_b = _malloc_upload(device, np.zeros((C, M, S), np.uint16))
        lg = L.LayerGraph(device, f"scale_gemm_C{C}", d, T)
        lg.node("batch_gemm", [lg.input("qs", (D, M, S), F8), lg.input("ks", (D, C, S), F8)],
                [lg.input("sc", (C, M, S), L.BF16)], L.GEMM_NT)
        rc = recipes.compile(lg.g)
        for n in rc.persistent:
            rc.bind(n, {"qs": qs_b, "ks": ks_b, "sc": sc_b}[n])
        gemm_ms = timeit(rc.launch)
        lg.g.destroy()

        # a valid slot record: every slot sees keys [0, C), 128 columns each, ratio 1. (IX_SLOT_STRIDE, S):
        # the graphs declare `ix_slots` (IX_SLOT_STRIDE, S) and the kernels address it as {lanes, slot}.
        rec = np.zeros((L.IX_SLOT_STRIDE, S), np.int32)
        rec[0, :] = 0
        rec[2, :] = np.arange(S) * QB      # qpos0
        rec[3, :] = 0                      # key0
        rec[4, :] = C                      # klen
        rec[5, :] = np.arange(S) * QB      # tok0
        rec[6, :] = 1
        rec_b = _malloc_upload(device, rec)
        w_b = _malloc_upload(device, np.full((NH, T), 0.5, np.float32))
        sq_b = _malloc_upload(device, np.ones((M, S), np.float32))
        sk_b = _malloc_upload(device, np.ones((C, S), np.float32))
        out_b = _malloc_upload(device, np.zeros((C, T), np.float32))
        snk = _malloc_upload(device, np.zeros((1, 64), np.int32))
        lg = L.LayerGraph(device, f"scale_qacc_C{C}", d, T)
        lg.node("rg_ds_ix_qacc_tile_f32",
                [lg.input("sc", (C, M, S), L.BF16), lg.input("w", (NH, T), F32),
                 lg.input("slots", (L.IX_SLOT_STRIDE, S), I32), lg.input("score", (C, T), F32),
                 lg.input("sq", (M, S), F32), lg.input("sk", (C, S), F32)],
                [lg.input("sink", (64, 1), I32)], struct.pack("f", L.INDEX_SCALE))
        rc = recipes.compile(lg.g)
        for n in rc.persistent:
            rc.bind(n, {"sc": sc_b, "w": w_b, "slots": rec_b, "score": out_b, "sq": sq_b,
                        "sk": sk_b, "sink": snk}[n])
        qacc_ms = timeit(rc.launch)
        lg.g.destroy()
        slab = C * M * S * 2
        flop = 2 * C * (NH * T) * D
        print(f"{C:7d} {gemm_ms:9.3f} {qacc_ms:9.3f} {slab / (gemm_ms * 1e-3) / 2**30:11.1f} "
              f"{2 * slab / (qacc_ms * 1e-3) / 2**30:11.1f}", flush=True)
        print(f"        gemm {flop / (gemm_ms * 1e-3) / 1e12:6.1f} TFLOP/s, slab {slab / 2**20:.0f} MiB",
              flush=True)
        rows.append((C, gemm_ms, qacc_ms))
        for a in (qs_b, ks_b, sc_b, rec_b, w_b, sq_b, sk_b, out_b, snk):
            device.free(a)
    if len(rows) >= 2:
        (c0, g0, q0), (c1, g1, q1) = rows[0], rows[-1]
        print(f"\nscaling C {c0}->{c1} (x{c1 / c0}): gemm x{g1 / g0:.2f}, qacc x{q1 / q0:.2f}")


if __name__ == "__main__":
    main()
