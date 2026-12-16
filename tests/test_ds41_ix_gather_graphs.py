"""The index key-prep graphs: the fused keys kernel on the score/decode paths, no ids there.

ds_ix_keys_f4 (page-vectorized fp4 gather + dequant in one kernel) writes the GEMM's own key operand
(2 * INDEX_DIM, C / 2, S) and sk -- 2 outputs, no ids, no codes/scales/ktab staging.  The score graphs and
the chain's decode branch use it; the candidate path (rg_ix_cgather_f4) and the chain's prefill branch
(not the production prefill path) keep the separate gather + dequant pair.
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


def _nodes(fn):
    seen: list[tuple[str, list[str], list[str]]] = []
    orig = Graph.node

    def node(self, guid, inputs, outputs, params=b"", name=None):
        seen.append((guid, [t.name for t in inputs], [t.name for t in outputs]))
        return orig(self, guid, inputs, outputs, params, name)

    Graph.node = node
    try:
        fn()
    finally:
        Graph.node = orig
    return seen


FUSED = {
    "score_prefill": lambda: L.index_score_graph(
        StubDevice(), DIMS, 2048, 16, 2048, 16, 2048, query_block=128, pages=64, cpages=64),
    "score_decode": lambda: L.index_score_graph(
        StubDevice(), DIMS, 1, 8, 2048, 16, 2048, query_block=1, pages=64, cpages=64),
    "score_g_prefill": lambda: L.index_score_g_graph(
        StubDevice(), DIMS, 2048, 16, 2048, 16, 2, kvis=4096, query_block=128, cpages=64),
    "score_g_decode": lambda: L.index_score_g_graph(
        StubDevice(), DIMS, 4, 16, 2048, 16, 2, kvis=4096, query_block=1, cpages=64),
    "chain_decode": lambda: L.index_chain_graph(
        StubDevice(), DIMS, 1, 1, 2048, 16, 512, 8, query_block=1, parts=1, cpages=64),
}


@pytest.mark.parametrize("name", sorted(FUSED), ids=sorted(FUSED))
def test_the_fused_keys_kernel_writes_two_outputs_and_no_ids(name):
    seen = _nodes(FUSED[name])
    fused = [x for x in seen if x[0] == "rg_ds_ix_keys_f4_f32"]
    assert fused, f"{name}: no fused keys node"
    for guid, ins, outs in fused:
        assert len(outs) == 2, (name, guid, outs)  # the key operand and sk
        assert not any("ids" in o for o in outs), (name, guid, outs)
    assert not any("ids" in o for _, _, outs in seen for o in outs), name
    assert not any(x[0] in ("rg_ds_ix_gather_f4_f32", "rg_ds_ix_decs_f32", "rg_mx4_decs_f32") for x in seen), name


def test_the_chain_prefill_branch_keeps_the_gather_dequant_pair():
    """Not the production prefill path (the rows arm is); its gather still writes ids (mx4_decs reads them)."""
    seen = _nodes(lambda: L.index_chain_graph(
        StubDevice(), DIMS, 2048, 16, 2048, 16, 512, 8, query_block=128, parts=1, cpages=64))
    guids = [x[0] for x in seen]
    assert guids.count("rg_ds_ix_gather_tile_f32") == 8, guids
    assert guids.count("rg_mx4_decs_f32") == 8, guids
    assert "rg_ds_ix_keys_f4_f32" not in guids


def test_the_candidate_score_graph_uses_the_fused_candidate_kernel():
    """index_score_graph(cand_top) (the sparse decode arm's score graph): rg_ds_ix_keys_cand_f4_f32 with the
    key operand, sk and ix_cpos outputs, no rg_ix_cgather_f4 / ds_ix_decs / ids."""
    seen = _nodes(lambda: L.index_score_graph(
        StubDevice(), DIMS, 1, 8, 2048, 16, 2048, query_block=1, cand_top=2048, pages=64, cpages=64))
    fused = [x for x in seen if x[0] == "rg_ds_ix_keys_cand_f4_f32"]
    assert len(fused) == 1, [x[0] for x in seen]
    assert len(fused[0][2]) == 3, fused[0][2]  # key operand, sk, ix_cpos
    guids = [x[0] for x in seen]
    assert "rg_ix_cgather_f4_f32" not in guids and "rg_ds_ix_decs_f32" not in guids, guids
    assert not any("ids" in o for _, _, outs in seen for o in outs), guids
