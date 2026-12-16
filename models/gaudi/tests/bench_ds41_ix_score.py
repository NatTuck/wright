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

  usage: bench_ds41_ix_score.py [--T 2048|512|1] [--reps 9] [--json out.json]

The slot records are (IX_SLOT_STRIDE=64, S) i32 -- the layout the graphs declare and the kernels address as
{lanes, slot} -- so the fixture is valid for the current tree (a (S, 8) upload left every record 64 B apart
while the kernels read 256 B apart). `--T 512` is the 512k-context rows-arm tile (ix_cols=128 -> one slot),
`--T 2048` the <=30k-context tile (16 slots, 4 parts), `--T 1` the decode ixchain tile (one slot, qb=1).
Every stage is reported as min/median of launch+sync walls AND back-to-back per launch (the launch is ~40 us,
which is most of a T=1 stage wall), with the recipe's workspace and the SRAM addresses its serialized recipe
carries.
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

# The tile's shape is `--T` (default 2048, the production prefill bucket and the archived measurement).
#   T=2048: qb=128, S=16 index slots, 4 parts (`index_score_graph`, the chain's score launch)
#   T=512:  qb=128, S=4  (min(PREFILL_IX_SLOTS, 8*blocks)), 4 parts of 1 slot -- the CP4 round's width
#   T=1:    qb=1,   S=16, 1 part -- decode (its ixchain recipes score this tile with S=16 slots)
# The globals are set by `set_shape` from main(); every fixture below is built from them.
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


def gc_log_path():
    """The graph compiler's log: ``HABANA_LOGS`` (the runtime sets it to the Synapse log directory at open)."""
    d = os.environ.get("HABANA_LOGS") or "/var/log/habana_logs"
    return os.path.join(d, os.environ.get("GRAPH_COMPILER_SEPARATE_LOG_FILE", "graph_compiler.log"))


def gc_log_since(offset: int) -> list[str]:
    """The SRAM-placement lines the compiler wrote since byte ``offset`` (read in-process: the log is truncated
    at process start and exit, so a shell copy after the run is empty -- manual ch 7 7.5.1)."""
    try:
        with open(gc_log_path(), "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    keep = ("inSram", "SRAM_SLICE", "SRAM_SOL_GEN", "EPOCH_ALLOC", "epoch size", "slicing dims",
            "SRAMCapacity", "maxRange", "Cannot slice", "bundle", "Bundle", "sliced")
    return [ln for ln in text.splitlines() if any(k in ln for k in keep)]


SRAM_BASE = 0x1000FFFFFD000000
SRAM_SIZE = 48 << 20


def recipe_sram(recipes, graph, rc):
    """Scan the serialized recipe for 64-bit values in the SRAM aperture (the in-window addresses the
    compiler wrote for placed tensors). Under-reports absolute placements (one base + relative patches) but
    a non-zero span against a small workspace is the placement evidence; the post-graph dump names tensors."""
    import struct as _s
    # the serialized recipe: <name>-<identity[:32]>.recipe under the cache's ABI directory
    name = f"{graph.name}-{rc.identity[:32]}.recipe"
    path = None
    for cand in recipes.store.root.glob(f"*/*{name}"):
        if cand.is_file() and not cand.name.startswith("."):
            path = cand
            break
    try:
        data = open(path, "rb").read()
    except (OSError, TypeError):
        return {"hits": 0, "max_mib": 0.0, "offsets": []}
    offs = []
    for off in range(0, len(data) - 7, 8):
        v = _s.unpack_from("<Q", data, off)[0]
        if SRAM_BASE <= v < SRAM_BASE + SRAM_SIZE:
            offs.append(v - SRAM_BASE)
    return {"hits": len(offs), "max_mib": round(max(offs) / 2**20, 2) if offs else 0.0,
            "offsets": sorted(set(offs))}


def timeit(fn, reps):
    """(min launch+sync wall, median wall, back-to-back per launch) in ms.

    The first two are min/median of `reps` launch+sync walls: the launch is ~44 us, so a wall is the stage
    for a millisecond stage and is mostly launch for a 0.1 ms one (T=1). The third is `reps` launches back
    to back behind ONE sync -- the device pipelines them, so it is the device time per launch (as
    bench_ds41_cp4_round.py times its recipes). min, not mean -- the first rep pays the recipe's first-launch
    path and co-tenant noise is one-sided."""
    fn()
    _device_sync()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        _device_sync()
        samples.append(time.perf_counter() - t0)
    b2b = []
    for _ in range(max(3, min(reps, 7))):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        _device_sync()
        b2b.append((time.perf_counter() - t0) / reps)
    return min(samples) * 1e3, statistics.median(samples) * 1e3, min(b2b) * 1e3


def set_shape(t: int) -> None:
    """The production score shape of a step of `t` columns (`Shape.qb` / `Shape.ix_slots` / `ix_parts`,
    model.py): the slot records, the per-head slab and the stage graphs below all follow."""
    global T, QB, S, P, SP
    T = t
    prefill = T > 1
    QB = min(T, 128) if prefill else 1
    blocks = T // QB
    # `S` is the slots of the SCORE tile, which is `ix_arm_slots = ix_cols // qb` for the rows arm:
    #   T=2048: ix_cols = 2048 at <=~30k context (the slab budget allows the whole step) -> 16 slots;
    #   T=512:  ix_cols = 128 at a 512k context (ix_slab_cols_for(512k) = 128) -> 1 slot (the CP4 round's
    #           tile: one 128-column query block, a 16 MiB product slab);
    #   T=1:    decode's ixchain declares `slots = Shape.blocks` = 1 (ONE column against ONE key tile; the 16
    #           slots of `Shape.ix_slots` belong to the non-rows `ix` graph decode does not run).
    S = 16 if T >= 2048 else 1
    P = 1
    if prefill:  # `ix_parts`: the largest of 4, 2, 1 leaving a multiple of four slots a part
        for p in (4, 2, 1):
            if S % p == 0 and (S // p) % 4 == 0:
                P = p
                break
    SP = S // P


def main() -> None:
    global _device_sync
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--json", default="")
    ap.add_argument("--T", type=int, default=2048, help="columns of the step (2048 prefill, 512 CP4, 1 decode)")
    ap.add_argument("--tag", default="", help="a label for the json record")
    args = ap.parse_args()
    set_shape(args.T)

    # THE CARD BY MODULE, not by accel index: with `RESIN_CARD_MAP` (one module, e.g. "4") the card is
    # claimed as the serving boot pins it (claim_card checks the acquired module against the pin); the
    # older `RESIN_GAUDI_CARD` stays an accel index for the other harnesses and is not used here.
    if os.environ.get("RESIN_CARD_MAP"):
        from contextlib import ExitStack

        from resin_models_gaudi.synapse.runtime import claim_card, current_device

        _stack = ExitStack()
        claim = _stack.enter_context(claim_card(0))
        if claim is None:
            raise SystemExit("RESIN_CARD_MAP: the pinned module did not come free")
        print(f"card module {claim.card.module} accel {claim.card.accel}", flush=True)
        device = current_device()
    else:
        device = open_device(None)
    _device_sync = device.sync
    import pathlib

    recipes = RecipeCache(device, pathlib.Path(
        os.environ.get("RESIN_BENCH_RECIPES", "/tmp/pleasant-wildcat-root/bench-recipes")))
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
    # THE RECORD IS (IX_SLOT_STRIDE=64, S) i32, NOT (S, 8): the graph declares `ix_slots` as
    # `(IX_SLOT_STRIDE, Sp)` and every reader addresses it as {lane, slot} with the lane stride 1 and the slot
    # stride 64 (`ds_ix_gslot.c` stores 8 contiguous lanes at {0, slot}). A (S, 8) upload left every record
    # 64 B apart while the kernels read 256 B apart -- and the first persistent section at a 256-aligned base
    # read garbage (`klen` = 0 or a stale value). The 8 meaningful lanes are rows 0..7; rows 8..63 are padding.
    rec_np = np.zeros((L.IX_SLOT_STRIDE, S), np.int32)
    rec_np[0, :] = 0
    rec_np[2, :] = np.arange(S) * QB   # qpos0
    rec_np[3, :] = 0                   # key0 (the tile's first key)
    rec_np[4, :] = C                   # klen (the whole tile is visible)
    rec_np[5, :] = np.arange(S) * QB   # tok0 (the slot's first column)
    rec_np[6, :] = 1                   # ratio
    # ONE ALLOCATION A PART: a part's slots table (8, SP) i32 is 32*SP bytes, and a recipe's section base must
    # be 256-aligned (model.py `ix_parts`: "sections validate at 256"). Slicing one (S, 8) upload into parts at
    # 4*8*SP*p puts the odd parts at +128 when SP = 4 -- status=30 at T=512 (02:52), and at T=2048 it only
    # worked because that upload happened to land at mod256=128. Each part's own malloc is 256-aligned.
    rec_parts = [_malloc_upload(device, np.ascontiguousarray(rec_np[:, p * SP:(p + 1) * SP])) for p in range(P)]
    rec = _malloc_upload(device, rec_np)  # the whole (IX_SLOT_STRIDE, S) table, for the stage graphs
    rec_sp = _malloc_upload(device, np.ascontiguousarray(rec_np[:, :SP]))
    gb = _malloc_upload(device, np.zeros((1, 64), np.int32))
    print(f"slot records (S={S}, stride {L.IX_SLOT_STRIDE}): key0={rec_np[3, :].tolist()} "
          f"klen={rec_np[4, :].tolist()} tok0={rec_np[5, :].tolist()}", flush=True)

    allocs = list(addr.values()) + rec_parts + [rec, rec_sp, gb]

    def run(name, graph, bind, keep, compiled=None, log=False):
        log0 = 0
        try:
            log0 = os.path.getsize(gc_log_path())
        except OSError:
            pass
        rc = compiled if compiled is not None else recipes.compile(graph)
        lines = gc_log_since(log0) if log else []
        for n in rc.persistent:
            rc.bind(n, bind[n])
        ms, med, b2b = timeit(rc.launch, args.reps)
        ws = rc.workspace
        # SRAM-address scan of the serialized recipe (manual ch 7 7.5.4): any 64-bit value inside
        # [SRAM_BASE, SRAM_BASE + 48 MiB) means the recipe carries SRAM placement; the count and span say
        # how much of the aperture the graph uses
        sram = recipe_sram(recipes, graph, rc)
        out[name] = {"min_ms": round(ms, 3), "median_ms": round(med, 3), "b2b_ms": round(b2b, 3),
                     "reps": args.reps, "workspace_mib": round(ws / 2**20, 2), "sram": sram}
        print(f"{name:22s} {ms:8.3f} ms  (median {med:8.3f}, b2b {b2b:8.3f})  ws {ws / 2**20:8.2f} MiB  sram: "
              f"{sram['hits']} hit(s) up to {sram['max_mib']:.2f} MiB", flush=True)
        if log:
            insram = [ln for ln in lines if "inSram" in ln or "epoch size" in ln or "slicing dims" in ln
                      or "Cannot slice" in ln or "Allocate" in ln]
            out[name]["gc_sram_lines"] = insram[:60]
            for ln in insram[:25]:
                print("    GC| " + ln[:220], flush=True)
        graph.destroy()
        for a in keep:
            device.free(a)
        return ms, b2b

    # ---- 1. the production tile: gather + dequant + gemm + qacc
    score_buf = _malloc_upload(device, np.zeros((C, T), np.float32))
    sink = _malloc_upload(device, np.zeros((2 * P, 64), np.int32))
    g = L.index_score_graph(device, d, T, S, C, NB, C, query_block=QB, parts=P, cpages=pages)
    bind = {**addr, "ix_score": score_buf}
    # the graph names its tables `ix_slots` / `ix_sink` when it takes one part (decode: qb = 1 is not the
    # prefill arm, so P = 1 whatever `parts` says) and `.p{p}` otherwise -- bind what IT declares
    # `Graph` has no `.persistent`: the declared inputs are the COMPILED recipe's
    rc_full = recipes.compile(g)
    parts_of_graph = P if any(n.startswith("ix_slots.") for n in rc_full.persistent) else 1
    for p in range(parts_of_graph):
        sfx = f".p{p}" if parts_of_graph > 1 else ""
        bind[f"ix_slots{sfx}"] = rec_parts[p] if P == parts_of_graph else rec
        bind[f"ix_sink{sfx}"] = sink + 256 * p
    full, full_b2b = run("full_tile", g, bind, [], compiled=rc_full, log=True)
    base_score = device.d2h(score_buf, (T, C), np.float32)  # (T, C) numpy = device (C, T)

    # ---- 2. the MME GEMM alone: per-head products (C, M, S), one batch per slot. The production branch's
    # dtype: bf16 on the prefill path (qb % 8 == 0), f32 on the per-slot path (decode qb = 1)
    prefill = QB % 8 == 0 and C % 1024 == 0
    sc_dt = L.BF16 if prefill else F32
    sc_np = np.uint16 if prefill else np.float32
    qs_b = _malloc_upload(device, np.zeros((D, M, S), np.uint8))
    ks_b = _malloc_upload(device, np.zeros((D, C, S), np.uint8))
    sc_b = _malloc_upload(device, np.zeros((C, M, S), sc_np))
    lg = L.LayerGraph(device, f"bench_gemm_S{S}_pre{int(prefill)}", d, T)
    a, b = lg.input("qs", (D, M, S), F8), lg.input("ks", (D, C, S), F8)
    sc = lg.input("sc", (C, M, S), sc_dt)
    lg.node("batch_gemm", [a, b], [sc], L.GEMM_NT)
    gemm, gemm_b2b = run("gemm_only", lg.g, {"qs": qs_b, "ks": ks_b, "sc": sc_b}, [qs_b, ks_b, sc_b])

    # ---- 3. the TPC head reduce alone, reading the same (C, M, S) slab (the production kernel of the branch)
    sc_r = _malloc_upload(device, np.zeros((C, M, S), sc_np))
    w_b = _malloc_upload(device, w)
    sq_b = _malloc_upload(device, np.zeros((M, S), np.float32))
    sk_b = _malloc_upload(device, np.zeros((C, S), np.float32))
    sc_out = _malloc_upload(device, np.zeros((C, T), np.float32))
    sink2 = _malloc_upload(device, np.zeros((1, 64), np.int32))
    lg = L.LayerGraph(device, f"bench_qacc_S{S}_pre{int(prefill)}", d, T)
    lg.node("rg_ds_ix_qacc_tile_f32" if prefill else "rg_ds_ix_slot_acc8_f32",
            [lg.input("sc", (C, M, S), sc_dt), lg.input("w", (NH, T), F32),
             lg.input("slots", (L.IX_SLOT_STRIDE, S), I32), lg.input("score", (C, T), F32),
             lg.input("sq", (M, S), F32), lg.input("sk", (C, S), F32)],
            [lg.input("sink", (64, 1), I32)], struct.pack("f", L.INDEX_SCALE))
    qacc, qacc_b2b = run("qacc_only", lg.g, {"sc": sc_r, "w": w_b, "slots": rec, "score": sc_out,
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
            [lg.arena(NB), lg.input("cmp_blocks", (pages, T), I32), lg.input("slots", (L.IX_SLOT_STRIDE, SP), I32),
             lg.dep(), lg.input("cmp_loff", (64,), I32)], [codes, scales, sk, ktab, ids],
            struct.pack("i", 128))
    dec = lg.tensor((D, C * SP), F8)
    lg.node("rg_mx4_decs_f32",
            [lg.view(codes, (D // 2, C * SP)), lg.view(scales, (D // 32, C * SP)),
             lg.view(ids, (C * SP,)), lg.view(ktab, (C * SP,))], [dec], struct.pack("ii", 0, 0))
    lg.node("reshape", [lg.view(sk, (C * SP,))], [lg.input("skout", (C * SP,), F32)])
    lg.node("reshape", [lg.view(dec, (D, C * SP))], [lg.input("decout", (D * C * SP,), F8)])
    gath, gath_b2b = run("gather_dequant", lg.g,
                         {"arena": addr["arena"], "cmp_blocks": addr["cmp_blocks"],
                          "cmp_loff": addr["cmp_loff"], "slots": rec_sp, "dep": addr["dep"],
                          "skout": sk_out, "decout": dec_out},
                         [sk_out, dec_out])

    flop = 2 * C * (NH * QB) * S * D       # one tile: keys x (heads x slot columns) x slots x dims
    bf16_bytes = C * (NH * QB) * S * 2     # per-head products written, and read again by qacc
    print(f"\nfull {full:.3f} ms (b2b {full_b2b:.3f}) = gemm {gemm:.3f} + qacc {qacc:.3f} + gather {gath:.3f} "
          f"= {gemm + qacc + gath:.3f} ms (residual {full - gemm - qacc - gath:+.3f}); "
          f"b2b: gemm {gemm_b2b:.3f} qacc {qacc_b2b:.3f} gather {gath_b2b:.3f}", flush=True)
    print(f"tile FLOPs {flop / 1e9:.2f} G -> {flop / (gemm * 1e-3) / 1e12:.2f} TFLOP/s on the MME stage",
          flush=True)
    print(f"per-head slab {bf16_bytes / 2**20:.1f} MiB written, read again by qacc: "
          f"{bf16_bytes / (qacc_b2b * 1e-3) / 1e12:.2f} TB/s read (+ the same written) on the TPC stage",
          flush=True)
    for a in allocs:
        device.free(a)
    if args.json:
        out["_flop_per_tile"] = flop
        out["_slab_bytes"] = bf16_bytes
        open(args.json, "w").write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
