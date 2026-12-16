#!/usr/bin/env python3
"""The decode attention family at PRODUCTION shape, one card, per launch: the chain that is ~25% of a step.

No engine boot, no server, no weights, one card (``RESIN_GAUDI_CARD``). Every recipe below is the one
``DeepSeekV41Gaudi._graphs`` builds for a decode shape ``Shape(T, False)`` -- the same builders, the same
arguments, the same ``Dims`` (``L.Dims.of(cfg, 4, vocab//4)``) -- so a launch here is the launch a decode step
makes. It is the iteration loop for the launch-chain work (removing dead nodes, emit-order changes, fused
kernels): seconds a run instead of a four-card boot.

The family, per decode step (40 layers at the shipped geometry):

  attn_win        attention_window_graph          L0, L1 (ratio 0)                              2 launches
  attn_r{1,2}     attention_graph (pre+out fused) 15 ratio-1 + 15 ratio-2 non-source layers    30 launches
  attn_pre_*      attention_pre_graph             the 8 KV/index-source layers (owner/source)    8 launches
  attn_out        attention_out_graph             the same 8 layers, after the index chain       8 launches

``attn_pre`` is built for the four (owner, source) combinations that exist: owner+source at ratio 2 (L2, L8,
L14) and ratio 1 (L20), and source-only at ratio 1 (L24, L28, L32, L36). ``residual=False`` for the Engram
layers (L1, L14); the flag only changes whether the graph starts from X, not its cost, so the fixture builds
the residual=True form and the weights count every layer once.

Caveats, as in bench_ds41_cp4_round.py: the fixture's tensors are zeros of the right SHAPE (real bytes at real
addresses, no meaningful values -- a bandwidth/launch bound, not a numerics gate); ``--reps`` launches run
back-to-back with one sync; one card, so no TP4 co-tenant and no collectives (the attention family makes none).

usage: bench_ds41_decode_attn.py [--tokens 1,4] [--reps 20] [--only NAME[,NAME...]] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import time

import numpy as np

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.model import Shape
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32, U8, open_device

CKPT = os.environ.get(
    "DS41_CKPT",
    "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/"
    "1bae0e1088993b9b82de08f59de5be5a34e42170",
)
# the shipped geometry's graph dims, from the trace's production recipe names (attn_T1_..._B4032_A13730)
PAGES = 4032
ARENA_BLOCKS = 13730
STATE_ROWS = 32148

# how many launches a decode step makes of each family member (40 layers; see the module docstring)
LAUNCHES = {
    "attn_win": 2,
    "attn_r1": 15,
    "attn_r2": 15,
    "attn_pre_oi_r2": 3,
    "attn_pre_oi_r1": 1,
    "attn_pre_i_r1": 4,
    "attn_out": 8,
}


def fill(shape, dtype):
    if dtype == F32:
        return np.zeros(shape, np.float32)
    if dtype == I32:
        return np.zeros(shape, np.int32)
    if dtype in (U8, F8):
        return np.zeros(shape, np.uint8)
    if dtype == BF16:
        return np.zeros(shape, np.uint16)
    raise SystemExit(f"bench: no fixture for dtype {dtype}")


def timeit(launch, sync, reps: int, sync_each: bool) -> tuple[float, float]:
    """``(min, median)`` ms a launch. Back-to-back by default: the device pipelines them as a step does."""
    launch()
    sync()
    if sync_each:
        samples = []
        for _ in range(reps):
            started = time.perf_counter()
            launch()
            sync()
            samples.append(time.perf_counter() - started)
        return min(samples) * 1e3, statistics.median(samples) * 1e3
    started = time.perf_counter()
    for _ in range(reps):
        launch()
    sync()
    per = (time.perf_counter() - started) / reps
    return per * 1e3, per * 1e3


def _plan(cfg, T: int):
    """``(name, make(device) -> Graph)`` for the decode shape of ``T`` tokens."""
    d = L.Dims.of(cfg, 4, cfg.vocab_size // 4)
    s = Shape(T, False)
    slots, keys, qb = s.win_slots, s.win_keys, s.qb
    g2 = s.groups2

    def pre(ratio, owner, source):
        return lambda dev: L.attention_pre_graph(
            dev, d, T, slots, keys, ARENA_BLOCKS, ratio=ratio, owner=owner, source=source,
            groups=g2 if ratio > 1 else T, state_rows=STATE_ROWS, residual=True, query_block=qb,
            window_attn=False,
        )

    return [
        ("attn_win", lambda dev: L.attention_window_graph(
            dev, d, T, slots, keys, ARENA_BLOCKS, residual=True, query_block=qb)),
        ("attn_r1", lambda dev: L.attention_graph(
            dev, d, T, slots, keys, ARENA_BLOCKS, PAGES, ratio=1, residual=True, query_block=qb)),
        ("attn_r2", lambda dev: L.attention_graph(
            dev, d, T, slots, keys, ARENA_BLOCKS, PAGES, ratio=2, residual=True, query_block=qb)),
        ("attn_pre_oi_r2", pre(2, True, True)),
        ("attn_pre_oi_r1", pre(1, True, True)),
        ("attn_pre_i_r1", pre(1, False, True)),
        ("attn_out", lambda dev: L.attention_out_graph(
            dev, d, T, ARENA_BLOCKS, PAGES, win_slots=slots, win_keys=keys)),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--tokens", default="1,4")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--only", default="")
    ap.add_argument("--sync-each", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--cache", default="/tmp/cp4-overhead/bench-recipes")
    args = ap.parse_args()

    import json as _json

    from resin.models.deepseek_v41.config import DeepSeekV41Config

    cfg = DeepSeekV41Config.from_hugging_face(
        _json.load(open(pathlib.Path(CKPT) / "config.json"))
    )
    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    print(
        f"cfg: hidden {cfg.hidden_size} layers {cfg.num_hidden_layers} heads {cfg.num_attention_heads} "
        f"pages {PAGES} arena_blocks {ARENA_BLOCKS} state_rows {STATE_ROWS}",
        flush=True,
    )
    recipes = RecipeCache(device, pathlib.Path(args.cache))
    wanted = {w.strip() for w in args.only.split(",") if w.strip()}
    out: dict[str, dict] = {}
    for T in [int(v) for v in args.tokens.split(",") if v.strip()]:
        rows = []
        total_us = 0.0
        print(f"\n=== decode T={T}", flush=True)
        for name, make in _plan(cfg, T):
            if wanted and name not in wanted:
                continue
            graph = make(device)
            recipe = recipes.compile(graph)
            address = {}
            try:
                for tname, tensor in recipe.persistent.items():
                    a = fill(tensor.shape, tensor.dtype)
                    address[tname] = device.malloc(max(int(a.nbytes), 256))
                    device.h2d(address[tname], np.ascontiguousarray(a))
                for tname in recipe.persistent:
                    recipe.bind(tname, address[tname])
                ms, med = timeit(recipe.launch, device.sync, args.reps, args.sync_each)
                us = ms * 1e3
                launches = LAUNCHES[name]
                per_step = us * launches
                total_us += per_step
                rows.append((name, us, launches, per_step, recipe.workspace))
                print(
                    f"{name:16s} {us:8.2f} us/launch (median {med * 1e3:8.2f})  ws {recipe.workspace / 2**20:7.1f} MiB"
                    f"  x{launches:3d} = {per_step:8.1f} us/step",
                    flush=True,
                )
                out[f"T{T}:{name}"] = {
                    "us_per_launch": round(us, 2),
                    "launches_per_step": launches,
                    "us_per_step": round(per_step, 1),
                    "workspace_mib": round(recipe.workspace / 2**20, 2),
                }
            finally:
                for a in address.values():
                    device.free(a)
                graph.destroy()
        print(f"{'TOTAL attention family':16s} {total_us / 1e3:8.3f} ms/step", flush=True)
        out[f"T{T}:total_ms_per_step"] = round(total_us / 1e3, 3)
    if args.json:
        pathlib.Path(args.json).write_text(
            _json.dumps({"reps": args.reps, "spans": out}, indent=1) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
