"""The CP4 round's shared expert with the CHECKPOINT's OWN weights, one card, against the ordinary arm's four
TP4 shards.

`test_cp4_route_graph_shared_expert_matches_the_four_shards` builds random MXFP8 codes and scales, which
cannot see a wrong *assembly* of the real tensors: every row scale there is the same power of two, so a
mis-gathered scale table, a mis-ordered rank block or a tau permutation applied at the wrong width all pass.
This test keeps the geometry and swaps in the loader's own `_mx8` output for layer 0's shared expert, so the
two things a random case cannot check -- the rank-major gather into the canonical `[w1 | w3]` layout and the
full-K row scale of the unsharded `sh_w2` -- are exercised directly.

The comparison is `sum_r p_out_r` (the ordinary arm's four column shards of `w2`, route weights zeroed) against
the round's `cp4_sh * cp4_sh_s`, exactly as the random-weights test does it.
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest
from test_ds41_kernels import Run

CKPT = (
    "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)
LAYER = 0
RANKS = 4
T = 256


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def test_cp4_shared_expert_real_weights_match_the_four_shards(device, recipes):
    from dataclasses import replace

    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41 import weights as W
    from resin_models_gaudi.loading.convert import kperm

    cfg = DeepSeekV41Config.from_hugging_face(
        json.loads(pathlib.Path(CKPT, "config.json").read_text())
    )
    H = cfg.hidden_size
    WF = cfg.n_shared_experts * cfg.moe_intermediate_size
    WS = WF // RANKS
    E, K = cfg.num_routed_experts, cfg.num_experts_per_token
    LIM = cfg.swiglu_limit
    sp = f"layers.{LAYER}.ffn.shared_experts"
    src = W.reader(CKPT)
    order = W.even_odd_rows(H)
    rng = np.random.default_rng(20240607)

    # ---- the arena's tensors, assembled the way the loader and the replication build them.
    # `sh_w13` is `[w1 all rows | w3 all rows]`, each half the four ranks' ROW shards concatenated in rank
    # order -- one all_gather a half, rank r landing at `dst + r * shard_bytes`.
    shards1 = [W._mx8(src, f"{sp}.w1", rows=slice(r * WS, (r + 1) * WS)) for r in range(RANKS)]
    shards3 = [W._mx8(src, f"{sp}.w3", rows=slice(r * WS, (r + 1) * WS)) for r in range(RANKS)]
    sh_w13 = np.concatenate([x.bytes for x in shards1] + [x.bytes for x in shards3])
    sh_w13_s = np.concatenate([x.row_scales for x in shards1] + [x.row_scales for x in shards3])
    # `sh_w2` cannot be gathered (576 is not a multiple of 256) -- the arena holds the UNSHARDED quantization
    # with the full-K row scale, uploaded directly
    full2 = W._mx8(src, f"{sp}.w2", cols=slice(0, WF), full_row_scale=True)
    sh_w2 = np.ascontiguousarray(full2.bytes[order])
    sh_w2_s = np.ascontiguousarray(full2.row_scales[order])
    # the ordinary arm keeps its own TP4 shard of the same weight, in the loader's own layout
    down = [W._mx8(src, f"{sp}.w2", cols=slice(r * WS, (r + 1) * WS), full_row_scale=True) for r in range(RANKS)]

    X = np.zeros((4 * H, T), np.float32)
    X[:H] = (0.5 * rng.standard_normal((H, T))).astype(np.float32)
    c = np.zeros((T, 24), np.float32)
    c[:, 0] = 1.0
    for j in range(4):
        c[:, 8 + 5 * j] = 1.0
    ffn_norm = (1.0 + 0.02 * rng.standard_normal(H)).astype(np.float32)
    pffn = (0.1 * rng.standard_normal((H, T))).astype(np.float32)
    gate = (0.02 * rng.standard_normal((E, H))).astype(np.float32)
    bias = (0.3 * rng.standard_normal(E)).astype(np.float32)
    common = {
        "X": X, "c": c, "p": pffn, "ffn_norm": ffn_norm, "router": kperm(gate), "router_bias": bias,
        "meta": np.array([0, T, 0, 0], np.int32), "one": np.ones(1, np.float32),
        "dep": np.zeros(64, np.float32), "rt": np.zeros((64, T), np.float32),
        "hcf_fn": np.zeros((4 * H, 32), np.float32), "hcf_base": np.zeros(24, np.float32),
        "hcf_scale": np.ones(3, np.float32),
    }  # fmt: skip

    shared = L.Dims(hidden=H, heads=64, head_dim=512, q_lora=1536, o_lora=1024, groups=8, expert=WF,
                    experts=E, top=K, vocab=16160, eps=1e-20, hc_iters=20, hc_eps=1e-6, limit=LIM,
                    route_scale=1.5, ranks=RANKS, gather_tokens=0)
    tp = replace(shared, expert=WS)
    runA = Run(device, recipes, L.cp4_route_graph(device, shared, T))
    inA = {**common, "sh_w13": sh_w13, "sh_w13.s": sh_w13_s, "sh_w2": sh_w2, "sh_w2.s": sh_w2_s,
           "cp4_xq": np.zeros((H, T), np.uint8), "cp4_xs": np.zeros((1, T), np.float32),
           "cp4_ids": np.zeros((64, T), np.int32), "cp4_wts": np.zeros((64, T), np.float32),
           "cp4_sh": np.zeros((H, T), np.uint16), "cp4_sh_s": np.zeros((1, T), np.float32)}
    got = runA({k: v for k, v in inA.items() if k in runA.recipe.persistent},
               ["cp4_sh", "cp4_sh_s", "X_out", "c_out"])
    sh = (got["cp4_sh"].astype(np.uint32) << 16).view(np.float32).T
    shs = got["cp4_sh_s"].astype(np.float32).reshape(-1)
    # the raw product is in `even_odd_rows` order; `ds_xsum`'s widening inverts it, so `p_out` is natural
    sh = np.ascontiguousarray(sh[np.argsort(order)])

    tpr = replace(tp, route_scale=0.0)
    total = np.zeros((H, T), np.float64)
    for r in range(RANKS):
        rows = slice(r * WS, (r + 1) * WS)
        g = L.ffn_graph(device, tpr, T, paged=True)
        runB = Run(device, recipes, g)
        inB = {**common,
             "sh_w13": np.concatenate([shards1[r].bytes, shards3[r].bytes]),
             "sh_w13.s": np.concatenate([shards1[r].row_scales, shards3[r].row_scales]),
             "sh_w2": np.ascontiguousarray(down[r].bytes[order]),
             "sh_w2.s": down[r].row_scales[order],
             "x13": np.zeros((2 * WS * H // 2, E), np.uint8),
             "x13.s": np.zeros((2 * WS * H // 32, E), np.uint8),
             "x13.k": np.full(E, -10, np.int32),
             "x13.c": np.full((2 * WS, E), 2.0**-10, np.float32),
             "x2": np.zeros((H * WS // 2, E), np.uint8),
             "x2.s": np.zeros((H * WS // 32, E), np.uint8),
             "x2.k": np.full(E, -10, np.int32),
             "x2.c": np.full((H, E), 2.0**-10, np.float32)}
        out = runB({k: v for k, v in inB.items() if k in runB.recipe.persistent},
                   ["p_out", "X_out", "c_out"])["p_out"].astype(np.float64).T
        total += out
        g.destroy()
        del rows

    a, b = (sh * shs[None, :]).ravel(), total.ravel()
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    print(f"real shared expert: |round| {np.linalg.norm(a):.6f} |ordinary| {np.linalg.norm(b):.6f} "
          f"rel {rel:.3e} cos {cos:+.6f} shs0 {shs[0]:.8g} "
          f"|sh| {np.linalg.norm(sh):.4f}")
    assert cos > 0.999 and rel < 1e-2, f"shared expert differs on the real weights: rel {rel:.3e} cos {cos:+.6f}"
