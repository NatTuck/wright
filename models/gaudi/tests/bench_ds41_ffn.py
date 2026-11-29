#!/usr/bin/env python3
"""The MoE recipe at T=2048, one card, per launch: is 154 ms/chunk real?

The 4k STEP_PROF table puts `ffn` at 36.5 % of a 423 ms chunk = **154 ms/chunk**. Two independent numbers say
that cannot be the MoE at T=2048:

  * the weight-read floor: 384 experts x 3 x 5120 x (2304/4) x 0.5 B ~ 68 GB/chunk, / 2147 GB/s ~ **32 ms**;
  * the 93k profile, same T=2048: `ffn` ~**25 ms/chunk**.

A shorter context cannot make the same GEMM 6x dearer. So either the table double-counts `ffn` (per-rank
recipe-id collisions -- already established for `out_tile`), or ~154 ms of the 4k chunk is real and is NOT the
MoE. This measures the recipe directly: one launch of the production graph, min of N, launch+sync.

It is a PROXY, and the caveats are stated so the number is read correctly:
  * launch+sync per sample inflates the absolute (the `out_tile` bench was 2.42x high) -- the DELTA between
    arms is sound, the absolute is an upper bound;
  * the fixture's weights are zeros of the right shape, so the launch reads real bytes at real addresses but
    computes nothing meaningful -- fine for a bandwidth/launch bound, and this path is exactly that;
  * one card, no TP4 co-tenant, no collectives (the recipe itself has none).

usage: bench_ds41_ffn.py [--reps 9] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import time

import numpy as np

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32, U8, open_device

T = 2048
FLOOR_MS = 32.0  # the weight-read floor per chunk at T=2048, from the config's own dimensions

_device_sync = None


def dims():
    """The TP4 production dimensions: 384 experts, top-6, intermediate 2304 per rank, hidden 5120."""
    return L.Dims(hidden=5120, heads=16, head_dim=512, q_lora=1536, o_lora=1024, groups=1,
                  expert=2304, experts=384, top=6, vocab=129280, eps=1e-20, hc_iters=2, hc_eps=1e-6,
                  limit=10.0, route_scale=1.5, ranks=4)


def timeit(fn, reps):
    fn()
    _device_sync()
    s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _device_sync()
        s.append(time.perf_counter() - t0)
    return min(s) * 1e3, statistics.median(s) * 1e3


def fill(shape, dtype):
    n = int(np.prod(shape))
    if dtype == F32:
        return np.zeros(shape, np.float32)
    if dtype == I32:
        return np.zeros(shape, np.int32)
    if dtype == U8 or dtype == F8:
        return np.zeros(shape, np.uint8)
    if dtype == BF16:
        return np.zeros(shape, np.uint16)
    raise SystemExit(f"bench: no fixture for dtype {dtype}")


def main() -> None:
    global _device_sync
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    _device_sync = device.sync
    recipes = RecipeCache(device, pathlib.Path("/tmp/track-b-4k/bench-recipes"))
    d = dims()
    out = {"T": T, "reps": args.reps, "floor_ms": FLOOR_MS}

    for label, paged in (("ffn_paged_T2048", True), ("ffn_T2048", False)):
        g = L.ffn_graph(device, d, T, paged=paged)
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
            out[label] = {"min_ms": round(ms, 3), "median_ms": round(med, 3),
                          "workspace_mib": round(rc.workspace / 2**20, 1),
                          "vs_floor": round(ms / FLOOR_MS, 2)}
            print(f"{label:18s} {ms:8.3f} ms/launch  (median {med:8.3f})  ws {rc.workspace / 2**20:7.1f} MiB"
                  f"  {ms / FLOOR_MS:5.2f}x the {FLOOR_MS:.0f} ms weight-read floor", flush=True)
        finally:
            for a in addr.values():
                device.free(a)
            g.destroy()

    # what one launch per layer per chunk means for the 4k chunk
    ms = out["ffn_paged_T2048"]["min_ms"]
    print(f"\n40 layers x {ms:.3f} ms = {40 * ms:.1f} ms/chunk if each layer's ffn costs this")
    print(f"  the 4k table claims ffn = 36.5% of 423 = 154 ms/chunk  ->  {154 / ms:.1f} launches' worth")
    print(f"  the weight-read floor is ~{FLOOR_MS:.0f} ms/chunk  ->  {40 * ms / FLOOR_MS:.2f}x floor")
    print(f"  the 93k profile measured ~25 ms/chunk at the same T=2048")
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
