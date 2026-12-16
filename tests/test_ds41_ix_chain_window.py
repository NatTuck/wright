"""The index chain's staging window (``index_chain_graph(..., window=K)``): K tiles' scoring in flight.

WHY. A decode step's index chain is one launch per 8 tiles (``IX_CHAIN_G``), and inside the launch every tile
waits for the previous tile's merge only so the staging tensors can be reused. Measured at T=1: ~32 us a tile
for ~11 tiny nodes, the gather the only big one -- node dispatch latency, serialised 8 times. With a window of
K the control edges land on tile i-K's merges instead of tile i-1's, so K tiles' gather -> dequant -> GEMM ->
acc chains are independent (the compiler may overlap them, and with the sequential merge chains), while the
running top-512 stays in tile order through its DATA edges (``rprev``/``pprev`` into the assemble), so the
listing is bit-exact. The workspace pays K staging sets; ``model.ix_chain_window`` bounds K by a byte budget.

WHAT THIS PINS, host-only (a stub device builds the real graph, no card, no compile):
  * the control edges' count and endpoints for window 1, K and tiles (none);
  * the serial order is preserved by DATA edges (tile i's assemble reads tile i-1's running set);
  * window 1 is the original serial structure (one staging set);
  * the model's window: decode T=1 -> all 8 tiles, prefill -> 1 (its staging is the 256 MB score slab), and
    window x per-tile staging stays inside the budget.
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
from resin_models_gaudi.deepseek_v41 import model as M  # noqa: E402
from resin_models_gaudi.synapse.graph import Graph  # noqa: E402

DIMS = L.Dims(hidden=256, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
              experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
              route_scale=1.5, ranks=1)  # fmt: skip


def _build(kind: str, window: int, tiles: int = M.IX_CHAIN_G, T: int = 1, S: int = 1, qb: int = 1,
           stop: str = "merge"):
    """Build the real chain graph on a stub device. Returns (nodes, deps): nodes is [(handle, guid, inputs,
    outputs)] in creation order and deps is [(blocking handle, blocked handle)]."""
    nodes: list[tuple[int, str, list, list]] = []
    deps: list[tuple[int, int]] = []
    node_orig, dep_orig = Graph.node, Graph.dep

    def node(self, guid, inputs, outputs, params=b"", name=None):
        handle = node_orig(self, guid, inputs, outputs, params, name)
        nodes.append((handle, guid, [None if t is None else t.name for t in inputs],
                      [t.name for t in outputs]))
        return handle

    def dep(self, blocking, blocked):
        deps.append((blocking, blocked))
        return dep_orig(self, blocking, blocked)

    Graph.node, Graph.dep = node, dep
    try:
        L.index_chain_graph(StubDevice(), DIMS, T, S, M.INDEX_KEYS, 16, L.INDEX_RUN, tiles,
                            query_block=qb, parts=1, cpages=16, kind=kind, window=window, stop=stop)
    finally:
        Graph.node, Graph.dep = node_orig, dep_orig
    return nodes, deps


def _graph(kind: str, tiles: int = M.IX_CHAIN_G, T: int = 1, S: int = 1, qb: int = 1):
    """The chain's Graph object (stub device), for tests over its declared tensors."""
    seen: list[Graph] = []
    node_orig = Graph.node

    def node(self, guid, inputs, outputs, params=b"", name=None):
        if not seen or seen[-1] is not self:
            seen.append(self)
        return node_orig(self, guid, inputs, outputs, params, name)

    Graph.node = node
    try:
        L.index_chain_graph(StubDevice(), DIMS, T, S, M.INDEX_KEYS, 16, L.INDEX_RUN, tiles,
                            query_block=qb, parts=1, cpages=16, kind=kind)
    finally:
        Graph.node = node_orig
    return seen[-1]


FIRST = ("rg_ix_slot_q8_f32", "rg_ds_ix_gather_f4_f32", "rg_ds_ix_keys_f4_f32")
# the last node of a tile's merge chain: the fused tile_merge, or the unfused merge / split-merge emit
MERGES = ("rg_ds_ix_tile_merge_f32", "rg_ds_ix_merge_f32", "rg_ds_ix_emit_f32")
# the node that takes the running set (rprev) and the tile: the fused tile_merge or the unfused assemble
TAKERS = ("rg_ds_ix_tile_merge_f32", "rg_ds_ix_assemble_f32")


@pytest.mark.parametrize("kind,per_tile", [("plain", 2), ("mask", 2), ("bmax", 4)])
def test_the_control_edges_count_scales_with_the_window(kind, per_tile):
    tiles = M.IX_CHAIN_G
    for window in (1, 4, tiles):
        _, deps = _build(kind, window)
        expected = max(0, tiles - window) * per_tile
        assert len(deps) == expected, (kind, window, len(deps), expected)
    # window 1 is the serial structure: every tile waits for its predecessor
    _, serial = _build(kind, 1)
    assert len(serial) == (tiles - 1) * per_tile
    # a window of all tiles: no control edge at all (independent scoring)
    _, free = _build(kind, tiles)
    assert free == []


def test_the_control_edges_block_the_next_tiles_first_nodes():
    """Window 1: each dep blocks tile i's gather/q8 nodes on tile i-1's merge (the last node of its chain)."""
    nodes, deps = _build("plain", 1)
    by_handle = {h: guid for h, guid, _, _ in nodes}
    tiles = M.IX_CHAIN_G
    # tile i's two first nodes (q8, gather) appear in node order; deps are emitted in tile order
    for k, (blocking, blocked) in enumerate(deps):
        assert by_handle[blocked] in FIRST, by_handle[blocked]
        assert by_handle[blocking] in MERGES, by_handle[blocking]
        # two deps a transition: both first nodes of tile k//2 + 1 wait for the same merge node
        if k % 2 == 1:
            assert deps[k - 1][0] == blocking
    assert len(deps) == (tiles - 1) * 2


def test_a_partial_window_lands_on_tile_i_minus_k():
    """window 4 over 8 tiles: tiles 4..7 wait for tiles 0..3's merges, tiles 0..3 have no control edge."""
    nodes, deps = _build("plain", 4)
    first_handles = [h for h, guid, _, _ in nodes if guid in FIRST]
    blocked = {b for _, b in deps}
    assert blocked == set(first_handles[4 * 2:]), "only tiles 4..7's first nodes are blocked"
    assert len(deps) == 4 * 2


def test_the_running_set_stays_sequential_through_data_edges():
    """Whatever the window, tile i's assemble reads tile i-1's running set (rnext/pnext) -- the listing's
    tile order is a data dependency, not a control edge, so the overlap cannot reorder the merge."""
    for window in (1, M.IX_CHAIN_G):
        nodes, _ = _build("plain", window)
        assembles = [ins for _, guid, ins, _ in nodes if guid in TAKERS]
        merges = [outs for _, guid, _, outs in nodes if guid in MERGES]
        assert len(assembles) == len(merges) == M.IX_CHAIN_G
        for i in range(1, M.IX_CHAIN_G):
            prev_outs = set(merges[i - 1])
            assert prev_outs & set(assembles[i]), (window, i, merges[i - 1], assembles[i])


def test_window_one_reproduces_the_serial_chain():
    """The original structure: bmax has 4 deps a transition (score merge + block merge), plain 2."""
    _, deps = _build("bmax", 1)
    assert len(deps) == (M.IX_CHAIN_G - 1) * 4
    assert len({b for _, b in deps}) == (M.IX_CHAIN_G - 1) * 2


def test_the_model_window_is_bounded_by_the_staging_budget():
    """Decode T=1: all 8 tiles (0.7 MB a tile); T=4: 3; T=8: 1 (5.5 MB a tile); prefill: 1 (256 MB a tile)."""
    class S:
        def __init__(self, T, prefill=False, qb=1):
            self.T, self.prefill, self.qb = T, prefill, qb
            self.blocks = T // qb

    assert M.DeepSeekV41Gaudi.ix_chain_window(None, S(1)) == M.IX_CHAIN_G
    assert M.DeepSeekV41Gaudi.ix_chain_window(None, S(2)) >= 4
    assert M.DeepSeekV41Gaudi.ix_chain_window(None, S(4)) == 3
    assert M.DeepSeekV41Gaudi.ix_chain_window(None, S(8)) == 1
    assert M.DeepSeekV41Gaudi.ix_chain_window(None, S(2048, prefill=True, qb=128)) == 1
    for T in (1, 2, 4, 8):
        s = S(T)
        w = M.DeepSeekV41Gaudi.ix_chain_window(None, s)
        sp, c, m = s.blocks, M.INDEX_KEYS, L.INDEX_HEADS * s.qb
        per = sp * (c * 412 + 4 * c * m + 128 * m + 4 * m) + T * 40960
        assert w * per <= M.IX_CHAIN_WINDOW, (T, w, per)


def test_the_chain_tile_is_two_nodes_through_the_fused_merge():
    """The fused tile merge: per tile one `ds_ix_tile_stats` (gvis + thr + bcnt) and one `ds_ix_tile_merge`
    (the merge over the virtual buffer rprev/scored), and none of the five unfused nodes. bmax has a second
    pair for its block chain."""
    for kind, per_tile in (("plain", 1), ("mask", 1), ("bmax", 2)):
        nodes, _ = _build(kind, M.IX_CHAIN_G)
        guids = [guid for _, guid, _, _ in nodes]
        tiles = M.IX_CHAIN_G
        assert guids.count("rg_ds_ix_tile_stats_f32") == tiles * per_tile, (kind, guids.count("rg_ds_ix_tile_stats_f32"))
        assert guids.count("rg_ds_ix_tile_merge_f32") == tiles * per_tile, (kind, guids.count("rg_ds_ix_tile_merge_f32"))
        for gone in ("rg_ds_ix_assemble_f32", "rg_ix_gvis_f32", "rg_ix_thr_f32", "rg_ix_bcnt_f32", "rg_ds_ix_merge_f32"):
            assert gone not in guids, (kind, gone)
    # the stats node reads the running set, the tile, ix_vis and gbase; the merge reads those plus the stats
    nodes, _ = _build("plain", M.IX_CHAIN_G)
    stats = [n for n in nodes if n[1] == "rg_ds_ix_tile_stats_f32"]
    merge = [n for n in nodes if n[1] == "rg_ds_ix_tile_merge_f32"]
    assert len(stats) == len(merge) == M.IX_CHAIN_G
    assert len(stats[0][2]) == 4 and len(stats[0][3]) == 5
    assert len(merge[0][2]) == 9 and len(merge[0][3]) == 4
    # the merge reads the stats outputs (vis, thr, cnt, gsum, exact)
    assert set(stats[0][3]) <= set(merge[0][2])


def test_the_fused_path_has_no_skip_flag():
    """The fused tile merge is UNCONDITIONAL: the temporary RESIN_IX_FUSED_MERGE A/B knob is gone (the A/B was
    gated on the device, bit-exact), so nothing can turn the fused path off. The five-node chain survives only
    as the partial-graph arms' structure (stop != "merge", the RESIN_IX_STOP breakdown instrument)."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    assert not hasattr(L, "IX_FUSED_MERGE")
    nodes, _ = _build("plain", M.IX_CHAIN_G)
    guids = [guid for _, guid, _, _ in nodes]
    assert guids.count("rg_ds_ix_tile_merge_f32") == M.IX_CHAIN_G
    assert "rg_ds_ix_assemble_f32" not in guids
    # the breakdown instrument's partial arms keep the unfused nodes
    for stop in ("gemm", "acc", "assemble", "gvis", "thr", "bcnt"):
        nodes, _ = _build("plain", M.IX_CHAIN_G, stop=stop)
        g = [guid for _, guid, _, _ in nodes]
        assert "rg_ds_ix_tile_merge_f32" not in g, stop
        want = M.IX_CHAIN_G if stop in ("assemble", "gvis", "thr", "bcnt") else 0
        assert g.count("rg_ds_ix_assemble_f32") == want, stop


def test_the_fused_chain_declares_no_unused_merge_buffer():
    """The fused tile merge reads the running set and the tile directly, so the (K, T) merge buffer is never
    materialised -- and must not be DECLARED either: an unused graph-local tensor still holds its section
    (2560 x T x 4 = 20 MiB a tile at T=2048, 160 MiB over 8 tiles). bmax likewise drops its (bK, T) block
    merge buffer."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    K = L.INDEX_RUN + 2048
    bK = L.INDEX_BLOCKS + 2048 // 8

    def locals_of(kind: str, T: int):
        g = _graph(kind, T=T, S=T, qb=1 if T == 16 else 128)
        loc = [t for t in g.tensors.values() if not t.persistent]
        return {tuple(t.shape) for t in loc}, len(loc)

    for kind, buf in (("plain", (K, 16)), ("bmax", (bK, 16))):
        shapes_fused, _ = locals_of(kind, 16)
        assert buf not in shapes_fused, (kind, buf)
    # and the T=2048 shape: the buffer would be (K, 2048) = 20 MiB a tile
    shapes_fused, _ = locals_of("plain", 2048)
    assert (K, 2048) not in shapes_fused
