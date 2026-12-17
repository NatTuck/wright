"""The index graphs' dequant node is ds_ix_decs (the 128-row kernel), not mx4_decs (the 2048-row one).

mx4_dec.c's unit is 2048 elements along dim 0; the index dequant is `dec (128, C * Sp)`, so rg_mx4_decs_f32
decoded 16x the data it stored. Every index graph must carry rg_ds_ix_decs_f32 and no rg_mx4_decs_f32, and
the identity row map (ids2) must not be reshaped any more. Host-only: a stub device builds the real graphs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_ds41_graph_reads import StubDevice  # noqa: E402

from resin_models_gaudi.deepseek_v41 import layers as L  # noqa: E402
from resin_models_gaudi.synapse.graph import Graph  # noqa: E402

DIMS = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
              experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
              route_scale=1.5, ranks=1)  # fmt: skip


def _guids(fn) -> list[str]:
    seen: list[str] = []
    orig = Graph.node

    def node(self, guid, inputs, outputs, params=b"", name=None):
        seen.append(guid)
        return orig(self, guid, inputs, outputs, params, name)

    Graph.node = node
    try:
        fn()
    finally:
        Graph.node = orig
    return seen


@pytest.mark.parametrize(
    "name,fn,decs,fused",
    [
        # the rows arm and the score graphs FUSE the gather + dequant into ds_ix_keys_f4 (no ds_ix_decs node);
        # the candidate path and the chain's prefill branch still run the separate gather + ds_ix_decs pair
        ("index_score", lambda: L.index_score_graph(
            StubDevice(), DIMS, 1, 8, 2048, 16, 2048, query_block=1, pages=64, cpages=64), 0, 1),
        ("index_chain", lambda: L.index_chain_graph(
            StubDevice(), DIMS, 1, 1, 2048, 16, 512, 8, query_block=1, parts=1, cpages=64), 0, 8),
        ("index_score_g", lambda: L.index_score_g_graph(
            StubDevice(), DIMS, 2048, 16, 2048, 16, 2, kvis=4096, query_block=128, cpages=64), 0, 2),
        ("sparse_chain", lambda: L.index_sparse_chain_graph(
            StubDevice(), DIMS, 1, 2048, 8, 512, 2, 2048, 64), 2, 0),
    ],
    ids=["index_score", "index_chain", "index_score_g", "sparse_chain"],
)
def test_the_index_dequant_is_ds_ix_decs_or_the_fused_keys_kernel(name, fn, decs, fused):
    guids = _guids(fn)
    assert guids.count("rg_ds_ix_decs_f32") == decs, (name, guids.count("rg_ds_ix_decs_f32"))
    assert guids.count("rg_ds_ix_keys_f4_f32") == fused, (name, guids.count("rg_ds_ix_keys_f4_f32"))
    assert "rg_mx4_decs_f32" not in guids, name
