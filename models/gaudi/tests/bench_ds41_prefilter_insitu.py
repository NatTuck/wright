"""Plain vs prefilter on the PRODUCTION slab geometry: (kvis, TMAX) with vis << kvis.

The earlier cost table (test_ds41_prefilter.py main) measured a compact slab -- (K, T) with K == vis for every
column. In the model the slab is one (kvis = 516096, TMAX = 2048) buffer and a column's visible rows are its
first `vis` entries, so the columns are kvis*4 = 2 MB apart instead of vis*4. This times both selections on
that geometry, which is the only difference between the harness and the step.

  usage: bench_ds41_prefilter_insitu.py
"""
import pathlib
import time

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import open_device

KVIS, T = 516096, 2048   # the model's slab at a 512k context, and the prefill bucket's columns
NBL = 576


def dims():
    return L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


def visb(vis, K):
    return np.minimum(((np.asarray(vis) + 7) // 8 + 63) // 64 * 64, K // 8).astype(np.int32)


def timeit(device, recipes, g, binds, reps=5):
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, binds[n])
    for _ in range(2):
        rec.launch()
    device.sync()
    best = 1e18
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        rec.launch()
        device.sync()
        best = min(best, time.perf_counter_ns() - t0)
    g.destroy()
    return best / 1e3


def main() -> None:
    device = open_device(None)
    d = dims()
    recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))
    rng = np.random.default_rng(3)
    print(f"{'vis':>8} {'plain ms':>9} {'pf ms':>8} {'ratio':>6} {'plain us/col':>13} {'pf us/col':>10}")
    for vis_n in (4096, 16384, 65536, 93184, 400000):
        slab = np.zeros((T, KVIS), np.float32)   # (T, kvis) row-major == (kvis, T) FCD-first
        slab[:, :vis_n] = (rng.standard_normal((T, vis_n)) * 1.0).astype(np.float32)
        vis = np.full(T, vis_n, np.int32)
        common = {"ix_score": _malloc_upload(device, slab), "ix_vis": _malloc_upload(device, vis),
                  "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
                  "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32))}
        extra = {"ix_visb": _malloc_upload(device, visb(vis, KVIS)),
                 "ix_visc": _malloc_upload(device, np.full(T, 8 * NBL, np.int32))}
        g = L.index_select_plain_graph(device, d, T, KVIS)
        plain = timeit(device, recipes, g, common)
        g = L.index_select_graph(device, d, T, KVIS, prefilter=NBL)
        pf = timeit(device, recipes, g, {**common, **extra})
        print(f"{vis_n:8d} {plain / 1e3:9.2f} {pf / 1e3:8.2f} {plain / pf:6.2f} {plain / T:13.2f} "
              f"{pf / T:10.2f}", flush=True)
        for a in list(common.values()) + list(extra.values()):
            device.free(a)


if __name__ == "__main__":
    main()
