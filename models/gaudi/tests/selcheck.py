"""Does the plain selection produce a list on the ENGINE's slab geometry (516096 x 2048) at vis=40000?"""
import pathlib

import numpy as np
from test_ds41_index_chain import _malloc_upload

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import open_device

KVIS, T = 516096, 2048
d = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
           experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
           route_scale=1.5, ranks=1)
device = open_device(None)
recipes = RecipeCache(device, pathlib.Path("/tmp/pleasant-wildcat-root/bench-recipes"))
rng = np.random.default_rng(3)
for vis_n in (4096, 40960, 93184, 400000):
    slab = np.full((T, KVIS), -3.0e38, np.float32)   # the engine masks beyond vis with -3e38, not -inf
    slab[:, :vis_n] = (rng.standard_normal((T, vis_n)) * 1.5).astype(np.float32)
    vis = np.full(T, vis_n, np.int32)
    binds = {"ix_score": _malloc_upload(device, slab), "ix_vis": _malloc_upload(device, vis),
             "ix_list": _malloc_upload(device, np.zeros((T, L.INDEX_TOP), np.int32)),
             "ix_lslots": _malloc_upload(device, np.zeros((T, 8), np.int32))}
    g = L.index_select_plain_graph(device, d, T, KVIS)
    rc = recipes.compile(g)
    for n in rc.persistent:
        rc.bind(n, binds[n])
    rc.launch()
    device.sync()
    got = device.d2h(binds["ix_list"], (T, L.INDEX_TOP), np.int32)
    lsl = device.d2h(binds["ix_lslots"], (T, 8), np.int32)
    nz = [c for c in range(T) if got[c].max() > 0]
    print(f"vis={vis_n:7d}: nonzero-cols {len(nz):5d}/{T}  col0 max={int(got[0].max()):7d} "
          f"n={int((got[0]>=0).sum())} first6={got[0][:6].tolist()} lslots={lsl[0].tolist()}", flush=True)
    g.destroy()
    for a in binds.values():
        device.free(a)
