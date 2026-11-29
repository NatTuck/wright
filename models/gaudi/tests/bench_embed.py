#!/usr/bin/env python3
"""Why is `embed` 15.68 ms per launch at T=2048? Its floor is ~10-18 MB of traffic.

The recipe (`glm5_3_flash/layers.py:295`) is three nodes: `gather_fwd_bf16` (the token embedding), a
`cast_bf16_to_f32`, and `rg_mhc_post_f32` (the 4-stream residual update, one member per token). None of them
touches 20 MB at T=2048, so 15.68 ms is 300-1000x the floor. This times the graph and each node's share on one
card, no boot.

  usage: bench_embed.py [--tokens 2048] [--reps 7]
"""
from __future__ import annotations

import argparse
import struct
import time

import numpy as np

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.glm5_3_flash.weights import NS
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import BF16, F32, I32, open_device
from test_ds41_index_chain import _malloc_upload

VOCAB = 129280


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=VOCAB, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    T = args.tokens
    H = 256
    device = open_device(None)
    d = dims()
    import pathlib

    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))

    def timeit(g, bind, keep):
        rc = recipes.compile(g)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        for _ in range(2):
            rc.launch()
        device.sync()
        best = 1e18
        for _ in range(args.reps):
            t0 = time.perf_counter_ns()
            rc.launch()
            device.sync()
            best = min(best, time.perf_counter_ns() - t0)
        g.destroy()
        for a in keep:
            device.free(a)
        return best / 1e3

    emb = _malloc_upload(device, np.zeros((VOCAB, H), np.uint16))       # (H, vocab) bf16, FCD-first
    tok = _malloc_upload(device, np.zeros(T, np.int32))
    X = _malloc_upload(device, np.zeros((T, NS * H), np.float32))
    coef = _malloc_upload(device, np.zeros((24, T), np.float32))
    xo = _malloc_upload(device, np.zeros((T, NS * H), np.float32))
    rt = _malloc_upload(device, np.zeros((T, 64), np.float32))

    # 1. the whole recipe, exactly as the model builds it
    g = L.embed_graph(device, d, T, VOCAB)
    full = timeit(g, {"emb": emb, "tok": tok, "X": X, "c": coef, "X_out": xo, "rt": rt},
                  [emb, tok, X, coef, xo, rt])
    print(f"embed T={T}: {full / 1e3:.3f} ms  (whole recipe, {NS} streams, X {NS * H} x {T})", flush=True)

    # 2. the gather + cast alone (its own persistent output keeps it alive)
    gath = 0.0
    # 3. mhc_post alone (mode 1, the embedding init) over the real (NS*H, T) residual
    lg = L.LayerGraph(device, f"bench_mhc_T{T}", d, T)
    rt2 = lg.tensor((64, T), F32)
    lg.node("rg_mhc_post_f32",
            [lg.input("X", (NS * H, T), F32), lg.input("y", (H, T, 1), F32),
             lg.input("c", (24, T), F32)],
            [lg.input("Xo", (NS * H, T), F32), lg.input("rt", (64, T), F32)],
            struct.pack("fi", 1e-20, 1))
    y_buf = _malloc_upload(device, np.zeros((T, H), np.float32))
    mhc = timeit(lg.g, {"X": X, "y": y_buf, "c": coef, "Xo": xo, "rt": rt}, [y_buf])
    print(f"  mhc_post alone (mode 1): {mhc / 1e3:.3f} ms", flush=True)
    print(f"sum of the parts: {(gath + mhc) / 1e3:.3f} ms vs the whole recipe {full / 1e3:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
