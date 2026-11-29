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
ATTRIB_OUT_TILE = 351.0  # ms per chunk at 4k, from ATTRIBUTION.md's per-chunk terms (see notes/prefill-4k-budget.md)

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
    n = int(np.prod(shape))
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
            saved = launches * (ATTRIB_OUT_TILE / ((T // Q) * LAYERS) - ms) if label.endswith("Q256") else None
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

    # ---- the projection: everything else per chunk is unchanged, so the wall moves by 2 chunks x the delta
    base = out["5blk_128_Q256"]["out_tile_ms_per_chunk"]
    print(f"\n4k projection (wall {WALL_4K:.0f} ms, out_tile {base:.0f} ms of it = 2 chunks):")
    for label, r in out.items():
        if r["Q"] != 256:
            continue
        wall = WALL_4K - (base - r["out_tile_ms_per_chunk"])
        out[label]["projected_4k_tok_s"] = round(TOK_4K / wall * 1e3)
        print(f"  {label:16s} out_tile {r['out_tile_ms_per_chunk']:7.1f} ms/chunk "
              f"({100 * (r['out_tile_ms_per_chunk'] / base - 1):+5.1f}%)  -> wall {wall:7.0f} ms  "
              f"= {TOK_4K / wall * 1e3:5.0f} tok/s")

    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
