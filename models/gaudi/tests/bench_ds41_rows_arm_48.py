#!/usr/bin/env python3
"""The rows arm at PRODUCTION geometry: 48 key tiles (98 304 keys), T=2048 columns, S=16 slots.

The captures say the rows arm's prefill `ix_list` is **all zeros at 93k** while the tiled arm's is real, and the
same rows-arm code is exact at 4k (1 tile) and in `test_ds41_rows_arm_program.py` (9 tiles, T=64). The variable
that differs is the tile count and the step's column count, so this builds exactly that: a real fp4 arena of 48
tiles, the fill's on-device slot records, the G-batched score into the slab, and the plain selection -- then
reports whether the SLAB is written and whether the LIST is written. That splits "the score never reached the
slab" from "the selection read nothing".

  usage: bench_ds41_rows_arm_48.py [--tiles 48] [--columns 2048]
"""
from __future__ import annotations

import argparse

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import Graph, RecipeCache
from resin_models_gaudi.synapse.runtime import F32, I32, U8, open_device

QB = 128
C = L.INDEX_TILE          # 2048 keys per tile (INDEX_KEYS in model.py)
NH, D = L.INDEX_HEADS, L.INDEX_DIM
PAIR = 97
G = 8                     # IX_CHAIN_G


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=int, default=48)
    ap.add_argument("--columns", type=int, default=2048)
    args = ap.parse_args()
    T, ntiles = args.columns, args.tiles
    KT = ntiles * C
    nblocks = -(-((KT // 128) * PAIR) // 1024)
    print(f"tiles={ntiles} keys={KT} columns={T} arena blocks={nblocks} "
          f"({nblocks * 1024 * 512 / 2**20:.0f} MiB)", flush=True)

    device = open_device(None)
    d = dims()
    import pathlib

    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))
    rng = np.random.default_rng(5)

    rows = np.full((8, KT), -1, np.int32)
    rows[0] = (np.arange(KT) // 128) * PAIR
    rows[1] = np.arange(KT) % 128
    ixkeys = (rng.standard_normal((KT, D)) * 3.0).astype(np.float32)
    store = Graph(device, "b48_store")
    at = store.input("arena", (512, 1024, nblocks), U8)
    store.node("rg_ds_store_f4_f32",
               [at, store.input("rows", (8, KT), I32), store.input("lat", (512, KT), F32),
                store.input("ix", (D, KT), F32)], [store.input("sink", (64, 1), I32)])
    sa = {n: _malloc_upload(device, a) for n, a in {
        "arena": np.zeros((nblocks, 1024, 512), np.uint8), "sink": np.zeros((1, 64), np.int32),
        "rows": rows, "lat": np.zeros((KT, 512), np.float32), "ix": np.ascontiguousarray(ixkeys)}.items()}
    rs = recipes.compile(store)
    for n in rs.persistent:
        rs.bind(n, sa[n])
    rs.launch()
    device.sync()
    arena = device.d2h(sa["arena"], (nblocks, 1024, 512), np.uint8)
    for a in sa.values():
        device.free(a)
    store.destroy()

    vis = np.full(T, KT, np.int32)
    cmp_blocks = np.full((T, KT // 128), -1, np.int32)
    for c in range(T):
        cmp_blocks[c, :] = np.arange(KT // 128) * PAIR
    # blk is indexed by the BLOCK number (the fill writes blk[2*column/qb + lane]) -- not by the column
    blk = np.zeros((2, T), np.int32)
    for b in range(T // QB):
        blk[0, b] = b * QB
        blk[1, b] = min((b + 1) * QB, KT)
    q8 = rng.integers(0, 0x78, (D, NH * T), dtype=np.uint8)
    qs = np.ones(NH * T, np.float32)
    w = rng.uniform(0.2, 1.0, (NH, T)).astype(np.float32)

    addr = {n: _malloc_upload(device, a) for n, a in {
        "arena": arena, "cmp_blocks": cmp_blocks, "cmp_loff": np.zeros(64, np.int32),
        "ix_q8": np.ascontiguousarray(q8), "ix_qs": qs, "ix_w": w, "ix_vis": vis, "blk": blk,
        "dep": np.zeros(64, np.float32)}.items()}
    stride = -(-(T // QB) // 8) * 8          # ix_rec_stride at this shape (16)
    rec = _malloc_upload(device, np.zeros((stride * ntiles, 8), np.int32))
    gb = _malloc_upload(device, np.zeros((ntiles, 64), np.int32))
    gslot = L.index_gslot_graph(device, d, T, stride, 1, 1, T // QB, QB, 1, ntiles, C, L.INDEX_RUN, 128)
    rg = recipes.compile(gslot)
    for n in rg.persistent:
        rg.bind(n, {"blk": addr["blk"], "ix_rec": rec, "ix_gbase": gb}[n])
    rg.launch()
    device.sync()
    gslot.destroy()
    rec_np = device.d2h(rec, (stride * ntiles, 8), np.int32)
    live = [i for i in range(stride * ntiles) if rec_np[i, 4] > 0]
    print(f"slot records with klen>0: {len(live)} of {stride * ntiles} "
          f"(first {live[:3]}, last {live[-3:] if live else []})", flush=True)

    slab = _malloc_upload(device, np.zeros((KT, T), np.float32))
    sinks = _malloc_upload(device, np.zeros((2 * ntiles, 64), np.int32))
    kvis = ntiles * C
    groups = [(k, min(G, ntiles - k * G)) for k in range(-(-ntiles // G))]
    for k, g in groups:
        graph = L.index_score_g_graph(device, d, T, T // QB, C, nblocks, g, kvis=kvis,
                                      query_block=QB, cpages=KT // 128)
        bind = {**addr, "ix_score": slab}
        for j in range(g):
            tt = k * G + j
            bind[f"ix_s{j}.p0"] = rec + 4 * 64 * stride * tt
            bind[f"ix_gb{j}"] = gb + 256 * tt
            bind[f"ix_sink{j}"] = sinks + 256 * (2 * tt)
            bind[f"ix_psink{j}"] = sinks + 256 * (2 * tt + 1)
        rc = recipes.compile(graph)
        for n in rc.persistent:
            rc.bind(n, bind[n])
        rc.launch()
        graph.destroy()
    device.sync()
    slab_np = device.d2h(slab, (KT, T), np.float32)
    per_tile = [float(np.abs(slab_np[t * C:(t + 1) * C]).max()) for t in range(ntiles)]
    print("slab |max| per tile:", [f"{v:.3g}" for v in per_tile[:10]], "...",
          [f"{v:.3g}" for v in per_tile[-4:]], flush=True)
    print(f"slab tiles with any nonzero: {sum(1 for v in per_tile if v > 0)} of {ntiles}", flush=True)

    lst = _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32))
    lsl = _malloc_upload(device, np.zeros((T, 8), np.int32))
    sel = L.index_select_plain_graph(device, d, T, kvis)
    bind = {"ix_score": slab, "ix_vis": addr["ix_vis"], "ix_list": lst, "ix_lslots": lsl}
    rc = recipes.compile(sel)
    for n in rc.persistent:
        rc.bind(n, bind[n])
    rc.launch()
    device.sync()
    got = device.d2h(lst, (T, L.INDEX_TOP), np.int32)
    lslots = device.d2h(lsl, (T, 8), np.int32)
    sel.destroy()
    nz = [c for c in range(T) if got[c].max() > 0]
    print(f"list: {len(nz)} of {T} columns with any nonzero; col0 first8={got[0][:8].tolist()} "
          f"max={int(got[0].max())}", flush=True)
    print(f"lslots col0 = {lslots[0].tolist()}", flush=True)


if __name__ == "__main__":
    main()
