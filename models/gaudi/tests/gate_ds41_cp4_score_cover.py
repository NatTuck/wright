#!/usr/bin/env python3
"""Does the rows arm's index score family actually SCORE every column of the chunk it is built for?

One card, no engine boot, and **no oracle**: the production builder (`DeepSeekV41Gaudi.rows_arm_graphs`) is
called for the CP4 round's shape ``Shape(R, True)`` at two query blocks -- 64 (the WINDOW STAGING's slot
width, which the round used) and 128 (``Shape.qb``, the step's own) -- and each family is launched TWICE
with two different ``ix_q8`` inputs. A column whose slab entries never change between the two launches is
not a function of the inputs: it was never scored, and ``ix_tile_place`` copied it into the slab out of
unwritten workspace (``ix_tile_place.c`` maps source column ``c0 + c`` to slab column ``c`` for every ``c``
in the chunk, whatever the source holds).

Why the shape arithmetic says half. ``index_score_g_graph``'s ``query_block`` is ONE SLOT's COLUMN COUNT:
``ds_ix_qacc.c`` documents its index space as ``[C / 1024, Q / 8, S]`` and the accumulator reads
``sq[h + NH*t]`` for ``t < Q``, writing each score at the token's ABSOLUTE column ``qtok0 + t``. The rows
arm binds ``S = ix_arm_slots(shape) = ix_cols // Shape.qb`` slot records, whose ``c0`` the gslot built at
``Shape.qb``-wide blocks, so ``S * Q`` must equal the chunk's ``ix_cols``: a 64-column block over 128-column
records scores half of every block.

The control is IN the run: the 64-column family must leave exactly the second half of every 128-column
block unchanged, and the 128-column family must leave none. A gate that reports the same for both arms is
measuring nothing, so the script exits non-zero unless 64 fails and 128 passes.

    usage: RESIN_GAUDI_CARD=0 gate_ds41_cp4_score_cover.py [--kmax 8192] [--ratio 2] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41 import model as M
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32, U8, open_device

R = M.C4.R  # 512: one local slice
INDEX_KEYS = M.INDEX_KEYS
INDEX_HEADS = L.INDEX_HEADS
QUERY_BLOCK = M.QUERY_BLOCK
NP = {F8: np.uint8, U8: np.uint8, F32: np.float32, I32: np.int32, BF16: np.uint16}


def dims():
    """The CP4 round's attention dims (full 64 heads): only `d.heads` reaches the score family, and only as
    the listing record's `qcol0` lane, which no kernel reads."""
    return L.Dims(hidden=256, heads=64, head_dim=512, q_lora=64, o_lora=64, groups=8, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=4)


class Geometry:
    """The model's shape-only methods, with `ix_slab_cols`/`kmax`/`pages` supplied: `rows_arm_graphs` reads
    nothing else, so this is the PRODUCTION builder, not a copy of it."""

    ix_cols = M.DeepSeekV41Gaudi.ix_cols
    ix_arm_slots = M.DeepSeekV41Gaudi.ix_arm_slots
    ix_chunks = M.DeepSeekV41Gaudi.ix_chunks
    ix_rec_stride = M.DeepSeekV41Gaudi.ix_rec_stride
    score_groups = M.DeepSeekV41Gaudi.score_groups

    def __init__(self, kmax: int) -> None:
        self.kmax = kmax
        self.ix_slab_cols = M.ix_slab_cols_for(kmax)
        self.pages = kmax // 128 + 2


def round_tables(pos0: int, real: int, ratio: int, pages: int, kmax: int) -> dict:
    """The round's own index tables for ONE slice, from `cp4.index_tables`' formulas (identical to the Rust
    fill's): `ix_vis`, `blk`, and each column's HISTORY page rows in the REPLICATED POOL, where absolute page
    `i` sits at row `i * PAIR_ROWS` because the compressed seam all-gathers whole pages in order."""
    pair = M.C4.PAIR_ROWS
    vis = np.array([(pos0 + c + 1) // ratio if c < real else 0 for c in range(R)], np.int32)
    qb = min(R, QUERY_BLOCK)
    blk = np.zeros((R, 2), np.int32)
    seen_all = (pos0 + real) // ratio
    for b0 in range(0, real, qb):
        q = pos0 + b0
        blk[b0 // qb] = (q, min((q + qb) // ratio, seen_all))
    blocks = np.full((R, pages), -1, np.int32)
    for c in range(R):
        seen = -(-int(vis[c]) // 128)
        blocks[c, :seen] = np.arange(seen) * pair
    return {"ix_vis": vis, "blk": blk, "cmp_blocks": blocks}


def slot_records(blk: np.ndarray, ratio: int, slots: int, stride: int, tiles: int, page: int) -> np.ndarray:
    """`ds_ix_gslot.c`'s records for `tiles` key tiles, `slots` slots a tile: slot `s` of tile `tt` is query
    block `s` (the rows arm binds the chunk's first block, `b0 = 0`), lane 5 is its first column and lane 4 is
    `key0 + len` with `key0` tile-local (0)."""
    nblk = R // min(R, QUERY_BLOCK)
    out = np.zeros((tiles * stride, 64), np.int32)
    out[:, 0] = -1  # every un-written slot is the launches' "no keys" record
    for tt in range(tiles):
        first = tt * INDEX_KEYS
        for s in range(slots):
            b = s % nblk
            q, seen = int(blk[b, 0]), int(blk[b, 1])
            length = max(0, min(seen - first, INDEX_KEYS))
            rec = np.zeros(64, np.int32)
            if length:
                rec[0], rec[1], rec[2] = 0, INDEX_HEADS * b * min(R, QUERY_BLOCK), q
                rec[3], rec[4], rec[5], rec[6] = 0, length, b * min(R, QUERY_BLOCK), ratio
                rec[7] = first // page
            else:
                rec[0] = -1
            out[tt * stride + s] = rec
    return out


def control_graph(geo, device, d, s, ratio, nb, qb):
    """The PRE-FIX construction of the score family: `rows_arm_graphs`' lines, with the query block the round
    used to pass. `rows_arm_graphs` itself now REFUSES this (that refusal is the fix), so the control arm has
    to be built here -- which is the point: the guard fires, and if the family is built anyway, half its
    columns are never scored. The control is NOT the same graph as `rows_arm_graphs`: it is built with the
    staging's 64-column query block, which is `Q` in the recipe name (`index_scoreg{g}_T{T}_S{S}_C{C}_Q{qb}_A..`),
    so the two arms differ in the recipe (and the gate asserts that below)."""
    cols = geo.ix_cols(s)
    kvis = geo.ix_chunks(ratio) * INDEX_KEYS
    return {
        ("ixr_score", s, ratio, g): L.index_score_g_graph(
            device, d, s.T, geo.ix_arm_slots(s), INDEX_KEYS, nb, g, kvis=kvis,
            query_block=qb, cpages=geo.pages, cols=cols,
        )
        for k, g in geo.score_groups(ratio)
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmax", type=int, default=8192)
    ap.add_argument("--ratio", type=int, default=2)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    card = os.environ.get("RESIN_GAUDI_CARD")
    device = open_device(None if card is None else int(card))
    recipes = RecipeCache(device, pathlib.Path(os.environ.get("RESIN_RECIPE_CACHE", "/tmp/cp4-precision/rc")))
    geo = Geometry(args.kmax)
    d = dims()
    s = M.Shape(R, True)
    cols, slots = geo.ix_cols(s), geo.ix_arm_slots(s)
    stride = geo.ix_rec_stride(s)
    tiles = geo.ix_chunks(args.ratio)
    kvis = tiles * INDEX_KEYS
    nb = -(-((args.kmax // 128 + 2) * M.C4.PAIR_ROWS) // M.C4.ARENA_BLOCK_ROWS)
    # a continuation round's slice 1: every column sees 256..512 entries, so every column has live keys in
    # tile 0 (pos0 = 0 would leave column 0 with none, and a column with no live key is all -inf whatever the
    # inputs -- indistinguishable from "never scored")
    pos0, real = R, R
    t = round_tables(pos0, real, args.ratio, geo.pages, args.kmax)
    rec = slot_records(t["blk"], args.ratio, slots, stride, tiles, L.PAGE)

    # the guard: the production builder must REFUSE the staging's 64-column slot width
    refused = None
    try:
        M.DeepSeekV41Gaudi.rows_arm_graphs(
            geo, device, d, s, args.ratio, nb, R // M.C4.WIN_STAGE_SLOTS
        )
    except ValueError as exc:
        refused = str(exc)
    print(f"the builder refuses a {R // M.C4.WIN_STAGE_SLOTS}-column query block: "
          f"{'YES' if refused else 'NO'}", flush=True)
    if refused:
        print(f"  {refused}", flush=True)

    rng = np.random.default_rng(11)
    # the pool: 127 (e8m0 2^0) everywhere, with random fp4 index codes in each pair's index page rows. Only
    # the first few pages can be listed by this fixture (a column sees at most 512 entries = 4 pages), so the
    # fill stops there however wide the context's pool is.
    arena = np.full((nb, M.C4.ARENA_BLOCK_ROWS, 512), 127, np.uint8)
    pair = M.C4.PAIR_ROWS
    for i in range(min(geo.pages, 8)):
        row = i * pair + M.C4.CMP_PAGE_ROWS
        if row + 17 <= arena.shape[1]:
            arena[:, row : row + 16, :] = rng.integers(0, 0x7F, (nb, 16, 512), dtype=np.uint8)

    def q8_inputs(seed):
        r = np.random.default_rng(seed)
        return {
            "ix_q8": r.integers(0, 0x78, (INDEX_HEADS * R, L.INDEX_DIM), dtype=np.uint8),
            "ix_qs": r.uniform(0.5, 1.5, INDEX_HEADS * R).astype(np.float32),
            "ix_w": r.uniform(0.2, 1.0, (R, INDEX_HEADS)).astype(np.float32),
        }

    a_inputs, b_inputs = q8_inputs(1), q8_inputs(2)
    fixed = {
        "arena": arena,
        "cmp_blocks": t["cmp_blocks"],
        "cmp_loff": np.array([0, -1] + [0] * 62, np.int32),
        "ix_vis": t["ix_vis"],
        "blk": t["blk"],
    }
    report = {}
    verdict = True
    own = M.rows_arm_query_block(s)
    key = ("ixr_score", s, args.ratio, geo.score_groups(args.ratio)[0][1])
    own_graphs = M.DeepSeekV41Gaudi.rows_arm_graphs(geo, device, d, s, args.ratio, nb, own)
    for qb in (R // M.C4.WIN_STAGE_SLOTS, own):
        if qb == own:
            graphs = own_graphs
        else:
            graphs = control_graph(geo, device, d, s, args.ratio, nb, qb)
        graph = graphs[key]
        if qb != own:
            assert graph.name != own_graphs[key].name, (
                f"the control graph must differ from the rows arm's (both {graph.name})"
            )
        rc = recipes.compile(graph)
        # every persistent tensor the recipe declares, then the fixture's values over them
        addrs = {}
        for name, tensor in rc.persistent.items():
            addrs[name] = _malloc_upload(device, np.zeros(tuple(tensor.shape), NP[tensor.dtype]))
        def upload(over):
            for name, arr in {**fixed, **over}.items():
                if name in addrs:
                    device.h2d(addrs[name], np.ascontiguousarray(arr))
        for i in range(geo.score_groups(args.ratio)[0][1]):
            name = f"ix_s{i}.p0"
            if name in addrs:
                # the tile's first `slots` records: the recipe declares (IX_SLOT_STRIDE, slots) i32, and the
                # program binds the same `slots`-wide window of the tile's `stride`-wide region
                device.h2d(addrs[name], np.ascontiguousarray(rec[i * stride : i * stride + slots]))
            gname = f"ix_gb{i}"
            if gname in addrs:  # the tile's slab row offset: lane 0 = tile * INDEX_KEYS
                gb = np.zeros(64, np.int32)
                gb[0] = i * INDEX_KEYS
                device.h2d(addrs[gname], np.ascontiguousarray(gb))
        for name, addr in addrs.items():
            rc.bind(name, addr)
        slab = np.zeros((cols, kvis), np.float32)
        runs = []
        for over in (a_inputs, b_inputs):
            upload(over)
            rc.launch()
            device.sync()
            runs.append(np.asarray(device.d2h(addrs["ix_score"], (cols, kvis), np.float32)))
        # a column is SCORED iff its scores move when the queries change. Tile 0's rows are the ones with
        # live keys (a later tile's `len` is 0 for this slice, so its rows are all -inf by construction).
        changed = (runs[0][:, :INDEX_KEYS].view(np.uint32) != runs[1][:, :INDEX_KEYS].view(np.uint32))
        scored = changed.any(axis=1)
        unscored = np.flatnonzero(~scored).tolist()
        want = 0 if qb == own else cols // 2
        ok = len(unscored) == want
        verdict &= ok
        report[qb] = {"cols": cols, "slots": slots, "covered": slots * qb,
                      "unscored_columns": len(unscored), "expected": want,
                      "first_unscored": unscored[:8], "ok": bool(ok)}
        print(f"qb={qb:3d}  chunk {cols} cols x {slots} slot(s) = {slots * qb} covered  "
              f"->  {len(unscored):3d} column(s) never scored (expected {want}): "
              f"{'OK' if ok else 'MISMATCH'}"
              + (f"  first {unscored[:6]}" if unscored else ""), flush=True)
        for name, addr in addrs.items():
            device.free(addr)
        graph.destroy()
        del slab
    good = report[own]["unscored_columns"] == 0
    control = report[R // M.C4.WIN_STAGE_SLOTS]["unscored_columns"] > 0
    print(f"\nthe step's query block ({M.rows_arm_query_block(s)}) scores every column: "
          f"{'YES' if good else 'NO'}; the staging's slot width ({R // M.C4.WIN_STAGE_SLOTS}) leaves "
          f"{report[R // M.C4.WIN_STAGE_SLOTS]['unscored_columns']} unscored: {'YES' if control else 'NO'}",
          flush=True)
    print("CONTROL " + ("PRESENT (the gate can fail)" if control else "MISSING (the gate proves nothing)"),
          flush=True)
    if args.json:
        open(args.json, "w").write(json.dumps(report, indent=1) + "\n")
    return 0 if (verdict and good and control) else 1


if __name__ == "__main__":
    sys.exit(main())
