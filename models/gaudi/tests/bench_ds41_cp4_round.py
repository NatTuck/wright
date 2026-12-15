#!/usr/bin/env python3
"""The CP4 round's recipes at PRODUCTION shape, one card, per launch: which span the round's 1.9 s is in.

No engine boot, no server, no weights, one card (``RESIN_GAUDI_CARD``). Every recipe below is the one
``DeepSeekV41Gaudi._cp4_graphs`` builds for a CP4 round at ``Tp = 1024`` -- the same builder, the same
arguments, the same ``Dims`` -- so a launch here is the launch the round makes.

What it answers: the round's per-span device cost. The engine boot measures the round (1.886 s at 100,400
tokens) and the device trace ranks its NODES, but neither can say which RECIPE a device window belongs to:
the trace's ``V``/``Recipe Start`` rows carry an empty name. Here the recipe is the unit by construction.

The round's launch counts, for turning a per-launch figure into a per-round one (``cp4.round_sections`` at
Tp=1024, 2 slices of R=512, 40 layers of which 38 are compressed):

  cp4/pre    2 a layer x 38 compressed layers                        =  76
  cp4/out_tile 2 a layer x 38 x 2 tiles (Q=256)                     = 152
  cp4/out_wo  2 a layer x 38                                        =  76
  cp4/attn   2 a layer x 2 ratio-0 layers (the slot graph)           =   4
  cp4/route  2 a layer x 40                                          =  80
  cp4/add    2 a layer x 40                                          =  80
  cp4/routed 1 a layer x 40                                          =  40
  cp4/cmp    2 a KV-source layer x 4 KV sources                      =   8
  cp4/col, cp4/head, embed                                           =  ~6
  the INDEX chain (rows arm: score + select per column chunk)        = ~1600  (NOT measured here)

The index chain is out of scope on purpose: it needs the model's step tables (``rows_arm_graphs`` reads
``self.kmax``/``self.pages``/``ix_*``), it is the one span the device trace CAN rank because its launches are
mostly one node each, and it is the largest launch count in the round. Measure it in situ.

Caveats, stated so the numbers are read correctly:
  * the fixture's tensors are zeros of the right SHAPE, so a launch reads real bytes at real addresses and
    computes nothing meaningful. That is what a bandwidth/launch bound needs; it is not a numerics gate;
  * ``--reps`` launches run BACK TO BACK with one sync, so the device pipelines them the way it pipelines the
    round. A per-rep ``sync`` (the older benches' method) inflates the absolute by ~2.4x on this class of
    recipe and is available as ``--sync-each`` for comparison;
  * one card, so no TP4 co-tenant and no collectives. The round's collectives are ~0.4 GB a round (measured
    from the plan: one packed moe_ag gather + one f32 reduce-scatter + 2 seam gathers a layer) and cannot
  show here.

usage: bench_ds41_cp4_round.py [--tp 1024] [--reps 20] [--json OUT.json] [--only NAME[,NAME...]]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import statistics
import time
from dataclasses import replace

import numpy as np

from resin_models_gaudi.deepseek_v41 import cp4 as C4
from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32, U8, open_device

CKPT = os.environ.get(
    "DS41_CKPT",
    "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/"
    "1bae0e1088993b9b82de08f59de5be5a34e42170",
)
LAUNCHES_PER_ROUND = {
    # from `cp4.round_sections` at Tp=1024: 2 slices, 38 compressed layers, 4 KV sources, 2 ratio-0 layers
    "cp4/pre": 76,
    "cp4/attn": 4,
    "cp4/route": 80,
    "cp4/add": 80,
    "cp4/routed": 40,
    "cp4/cmp": 8,
    "cp4/col": 1,
    "cp4/head": 1,
    # the bounded stream (the round's cp4/out_tile + cp4/out_wo since route (b)): 2 tiles + 1 wo a slice
    "out_tile": 152,
    # the ONE-SHOT 640-key tile (graph suffix `_O1`), same launch count: `--one-block` adds this row beside
    # the 2-block `cp4/out_tile` row so the A/B is one bench run (and prints both workspaces)
    "cp4/out_tile_1b": 152,
    "out_wo": 76,
}


# the plan rows whose names carry a suffix or a split, so `LAUNCHES_PER_ROUND` cannot be looked up by them
_SPLIT_LAUNCHES = {
    # 8 index-source layers x 2 slices; the other 30 compressed layers x 2 slices
    "cp4/pre (index source)": 16,
    "cp4/pre (listing consumer)": 60,
    "cp4/attn (ratio 0)": 4,
    # the 4 KV sources are ratios (2, 2, 2, 1): one ratio-1 layer and three ratio-2, x 2 slices
    "cp4/cmp r1": 2,
    "cp4/cmp r2": 6,
}


def _launches(name: str) -> int:
    """The round's launch count for a plan row: its own entry, else the entry of the name without its
    parenthetical / ratio suffix (`cp4/pre (index source)` -> `cp4/pre`, `cp4/cmp r1` -> `cp4/cmp`)."""
    if name in _SPLIT_LAUNCHES:
        return _SPLIT_LAUNCHES[name]
    base = name.split(" (")[0]
    if base in LAUNCHES_PER_ROUND:
        return LAUNCHES_PER_ROUND[base]
    # the stream rows are named `cp4/out_tile` / `cp4/out_wo` while the table keys them `out_tile` / `out_wo`
    if base.startswith("cp4/") and base[4:] in LAUNCHES_PER_ROUND:
        return LAUNCHES_PER_ROUND[base[4:]]
    return LAUNCHES_PER_ROUND.get(base.split(" r")[0], 0)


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


def dims_of(cfg):
    """The three ``Dims`` ``_cp4_dims`` builds: the full 64 heads, the full shared width, the TP4 expert shard."""
    d = L.Dims.of(cfg, 4, cfg.vocab_size)
    attn = replace(d, heads=cfg.num_attention_heads, groups=cfg.o_groups, gather_tokens=0)
    shared = replace(attn, expert=cfg.n_shared_experts * cfg.moe_intermediate_size)
    return d, attn, shared


def staging_page_table(start_page: int, pages: int) -> np.ndarray:
    """``win_pages`` for a round's linear staging: the 5 staging pages, addressed by absolute page index.

    ``rg_ds_gather_win_blk_f32`` reads ``win_pages[pos >> 7]`` for a key at absolute position ``pos`` and
    treats the entry as the first latent row of that page in the bound arena (``-1`` = zeros). The staging is
    ``WIN_STAGE_PAGES`` pages of 129 rows, page ``p`` holding absolute positions
    ``slice_start - WINDOW + 128 p .. +127``. So entry ``start_page + p`` is ``p * 129`` and every other entry
    is -1. This is the whole of what binds ``out_tile`` to a round's staging instead of the arena's per-layer
    positional pages.
    """
    table = np.full(pages, -1, np.int32)
    for p in range(C4.WIN_STAGE_PAGES):
        if start_page + p < pages:
            table[start_page + p] = p * 129
    return table


def timeit(launch, sync, reps: int, sync_each: bool) -> tuple[float, float]:
    """``(min, median)`` ms a launch. Back-to-back by default: the device pipelines them as it does a round."""
    launch()
    sync()
    samples = []
    if sync_each:
        for _ in range(reps):
            started = time.perf_counter()
            launch()
            sync()
            samples.append(time.perf_counter() - started)
    else:
        started = time.perf_counter()
        for _ in range(reps):
            launch()
        sync()
        per = (time.perf_counter() - started) / reps
        samples = [per]
    return min(samples) * 1e3, statistics.median(samples) * 1e3


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--tp", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--state-rows", type=int, default=512)
    ap.add_argument("--only", default="")
    # the slice width the round's recipes are built at: 512 (today) or 1024 (one slice a rank). A BENCH-ONLY
    # override of cp4.py's R-derived constants -- see the module docstring.
    ap.add_argument("--slice-r", type=int, default=512)
    ap.add_argument("--sync-each", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--cache", default="/tmp/cp4-overhead/bench-recipes")
    ap.add_argument("--one-block", action="store_true",
                    help="also bench the ONE-SHOT 640-key tile (cp4/out_tile_1b) beside the 2-block row")
    args = ap.parse_args()

    import json as _json

    from resin.models.deepseek_v41.config import DeepSeekV41Config

    cfg = DeepSeekV41Config.from_hugging_face(
        _json.load(open(pathlib.Path(CKPT) / "config.json"))
    )
    if args.slice_r != C4.R:
        # the R-derived constants, re-derived for the requested slice width (cp4.py has them as literals for
        # R = 512 today). `_plan` reads R, WIN_STAGE_KEYS, WIN_STAGE_ROWS and comp_seam's stage_rows.
        _R = args.slice_r
        # the slice count ratio as a RATIONAL: `C4.R // _R` is 0 for _R > C4.R (R=1024 against 512), which
        # zeroed every per-slice count instead of halving it
        _from, _to = C4.R, _R
        C4.R = _R
        C4.WIN_STAGE_KEYS = C4.WINDOW + _R
        C4.WIN_STAGE_SLOTS = _R // C4.WIN_SLOT_COLS
        C4.WIN_STAGE_PAGES = 1 + _R // C4.WINDOW
        C4.WIN_STAGE_ROWS = C4.WIN_STAGE_PAGES * 129
        C4.SEAM_PAGES = _R // C4.WINDOW
        C4.SEAM_ROWS = C4.SEAM_PAGES * 129
        # the per-slice families scale with the slice count; out_tile and cp4/routed do not
        for _k in ("cp4/pre", "out_wo", "cp4/route", "cp4/add", "cp4/attn", "cp4/cmp"):
            LAUNCHES_PER_ROUND[_k] = LAUNCHES_PER_ROUND[_k] * _from // _to
        for _k in _SPLIT_LAUNCHES:
            _SPLIT_LAUNCHES[_k] = _SPLIT_LAUNCHES[_k] * _from // _to
        print(
            f"slice-r {_R}: R={C4.R} slots={C4.WIN_STAGE_SLOTS} keys={C4.WIN_STAGE_KEYS} "
            f"pages={C4.WIN_STAGE_PAGES} seam_rows={C4.SEAM_ROWS} "
            f"launches {dict(LAUNCHES_PER_ROUND)} split {_SPLIT_LAUNCHES}",
            flush=True,
        )
    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    print(
        f"cfg: hidden {cfg.hidden_size} layers {cfg.num_hidden_layers} heads {cfg.num_attention_heads} "
        f"expert {cfg.moe_intermediate_size} x {cfg.num_routed_experts} top {cfg.num_experts_per_token} "
        f"kv_sources {cfg.kv_source_layers} index_sources {cfg.index_source_layers}",
        flush=True,
    )
    recipes = RecipeCache(device, pathlib.Path(args.cache))
    wanted = {w.strip() for w in args.only.split(",") if w.strip()}

    # the builders take the device through `LayerGraph`; they are constructed here so a bad shape fails before
    # any card time is spent
    out: dict[str, dict] = {}
    rows = []
    total_ms = 0.0
    for name, make in _plan(cfg, args.tp, args.state_rows, args.one_block):
        if wanted and name not in wanted:
            continue
        graph = make(device)
        recipe = recipes.compile(graph)
        address = {}
        try:
            for tensor_name, tensor in recipe.persistent.items():
                a = fill(tensor.shape, tensor.dtype)
                address[tensor_name] = device.malloc(max(int(a.nbytes), 256))
                device.h2d(address[tensor_name], np.ascontiguousarray(a))
            for tensor_name in recipe.persistent:
                recipe.bind(tensor_name, address[tensor_name])
            ms, med = timeit(recipe.launch, device.sync, args.reps, args.sync_each)
            launches = _launches(name)
            per_round = launches * ms
            total_ms += per_round
            rows.append((name, ms, med, recipe.workspace / 2**20, launches, per_round))
            print(
                f"{name:26s} {ms:8.3f} ms/launch (median {med:8.3f})  ws {recipe.workspace / 2**20:8.1f} MiB"
                f"  x{launches:4d} a round = {per_round:8.1f} ms",
                flush=True,
            )
            out[name] = {
                "min_ms": round(ms, 4),
                "median_ms": round(med, 4),
                "workspace_mib": round(recipe.workspace / 2**20, 2),
                "launches_per_round": launches,
                "ms_per_round": round(per_round, 2),
            }
        finally:
            for a in address.values():
                device.free(a)
            graph.destroy()

    print(f"\n{'':26s} {'ms/launch':>10} {'x/round':>8} {'ms/round':>10}")
    for name, ms, _med, _ws, launches, per_round in rows:
        print(f"{name:26s} {ms:10.3f} {launches:8d} {per_round:10.1f}")
    print(f"{'TOTAL of these spans':26s} {'':10} {'':8} {total_ms:10.1f}")
    print(
        "\nthe round measures 1,886 ms at 100,400 tokens (4 cards, batch 1, gloo, chunk 4096, cold).\n"
        "NOT in this total: the index chain (~1,600 launches a round), the collectives (~0.4 GB a round),\n"
        "and the host table build (0.61 s a round before c8163c6, ~45 ms after)."
    )
    if args.json:
        pathlib.Path(args.json).write_text(
            _json.dumps({"tp": args.tp, "reps": args.reps, "spans": out,
                         "total_ms": round(total_ms, 2)}, indent=1) + "\n"
        )  # fmt: skip
    return 0


def _plan(cfg, tp: int, state_rows: int, one_block: bool = False):
    """``(name, make(device) -> Graph)`` in the round's own order, so the output reads like ``cp4_pass``.

    ``one_block``: append the ONE-SHOT 640-key tile (``cp4/out_tile_1b``, graph name suffix ``_O1``) beside
    the 2-block ``cp4/out_tile`` row, so the tile A/B and both workspaces come from one bench run."""
    d, attn, shared = dims_of(cfg)
    R, G = C4.R, 4 * tp
    slots, qb = R // C4.WIN_SLOT_COLS, C4.WIN_SLOT_COLS
    kmax = -(-(512000 + 2048) // 4096) * 4096
    pages = kmax // PAGE_TOKENS
    stage_blocks = -(-C4.WIN_STAGE_ROWS // C4.ARENA_BLOCK_ROWS)
    pool_blocks = -(-((kmax // 128 + 2) * C4.PAIR_ROWS) // C4.ARENA_BLOCK_ROWS)
    stage_rows = C4.comp_seam(C4.Round(tp, 0, 4 * tp, 4), 2, 1).stage_rows(tp)
    return [
        ("cp4/cmp r1", lambda dev: L.cp4_compress_graph(
            dev, attn, R, ratio=1, groups=R, state_rows=state_rows, stage_rows=stage_rows)),
        ("cp4/cmp r2", lambda dev: L.cp4_compress_graph(
            dev, attn, R, ratio=2, groups=R // 2, state_rows=state_rows, stage_rows=stage_rows)),
        # `window_attn=False` as `model._cp4_graphs` passes it: the round's out launch is the fused listed path
        # (`_listed_fused`), so the pre-graph's window attention (o1/m1/l1, C=640 keys a slot) is dead work --
        # measuring it here priced a recipe the round stopped building in 2286d26.
        ("cp4/pre (index source)", lambda dev: L.attention_pre_graph(
            dev, attn, R, slots, C4.WIN_STAGE_KEYS, stage_blocks, ratio=2, owner=False, source=True,
            groups=R, residual=True, query_block=qb, window_attn=False)),
        ("cp4/pre (listing consumer)", lambda dev: L.attention_pre_graph(
            dev, attn, R, slots, C4.WIN_STAGE_KEYS, stage_blocks, ratio=2, owner=False, source=False,
            groups=R, residual=True, query_block=qb, window_attn=False)),
        # the round's own family since route (b): the bounded stream with the staging arena for the window
        # block and the replicated pool for the listed block
        ("cp4/out_tile", lambda dev: L.attention_out_tile_graph(
            dev, attn, R, stage_blocks, pages, win_slots=slots, win_keys=C4.WIN_STAGE_KEYS,
            win_pages=kmax // 128, cmp_arena_blocks=pool_blocks, one_block=False)),
        *([("cp4/out_tile_1b", lambda dev: L.attention_out_tile_graph(
            dev, attn, R, stage_blocks, pages, win_slots=slots, win_keys=C4.WIN_STAGE_KEYS,
            win_pages=kmax // 128, cmp_arena_blocks=pool_blocks, one_block=True))]
          if one_block else []),
        ("cp4/out_wo", lambda dev: L.attention_out_wo_graph(dev, attn, R, kblocks=4)),
        ("cp4/attn (ratio 0)", lambda dev: L.attention_window_graph(
            dev, attn, R, slots, C4.WIN_STAGE_KEYS, stage_blocks, residual=True,
            query_block=qb, kblocks=4)),
        ("cp4/route", lambda dev: L.cp4_route_graph(dev, shared, R)),
        ("cp4/routed", lambda dev: L.cp4_routed_graph(dev, d, G)),
        ("cp4/add", lambda dev: L.cp4_moe_add_graph(dev, attn, R)),
        ("cp4/col", lambda dev: L.cp4_col_graph(dev, attn, R)),
        ("cp4/head", lambda dev: L.head_graph(dev, replace(attn, gather_tokens=0), 1)),
    ]


if __name__ == "__main__":
    raise SystemExit(main())
