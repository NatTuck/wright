"""The rows arm's decode selection: a radix threshold above the fill's pfsel gate, plain below it.

WHY. `index_select_plain_graph`'s ix_thr bisects the 512th-largest key in 32 passes over a column's visible
keys on ONE member per column, and it only keeps the keys in VLM up to NV * 64 = 20480.  A decode column at
200k sees 200,000 ratio-1 keys (800 KB), so every pass re-reads the slab on one TPC.  `index_select_graph(
radix=True)` (ix_rcnt/ix_rsel: 8 passes, 24 // T members a column) computes the same 512th-largest key across
all cores, so the rows arm registers it for decode shapes and the step program launches it through the fill's
`Counts::pfsel` register (`_R_PFSEL[ratio]`, visible key tiles >= PREFILTER_MIN_CHUNKS = 16 = 32768 keys) --
the same select the prefilter uses on prefill.

Host-only: stub device, stub recipes; the device differential (radix listing == plain listing) is
test_ds41_index_chain's / test_ds41_kernels's own.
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

# what each selection graph's persistent tensors are (the recipe binds every one of these)
PLAIN_NAMES = {"ix_score", "ix_vis", "ix_cbase", "ix_thr_out", "ix_list", "ix_lslots"}
RADIX_NAMES = {"ix_score", "ix_vis", "ix_none", "ix_cbase", "ix_list", "ix_lslots"}
PF_NAMES = {"ix_score", "ix_vis", "ix_visb", "ix_visc", "ix_cbase", "ix_list", "ix_lslots"}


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


def test_the_radix_selection_is_eight_passes_and_no_bisection():
    guids = _guids(lambda: L.index_select_graph(StubDevice(), DIMS, 1, 4096, radix=True))
    assert guids.count("rg_ix_rcnt_f32") == 8, guids
    assert guids.count("rg_ix_rsel_f32") == 8, guids
    assert "rg_ix_thr_f32" not in guids, guids
    assert guids.count("rg_ix_bcnt_f32") == 1 and guids.count("rg_ix_list_f32") == 1, guids
    # the plain one it replaces does have the bisection
    plain = _guids(lambda: L.index_select_plain_graph(StubDevice(), DIMS, 1, 4096))
    assert plain.count("rg_ix_thr_f32") == 1, plain


class _Recipe:
    def __init__(self, name: str, persistent: set[str]):
        self.name = name
        self.persistent = sorted(persistent)
        self.handle = 0

    def slot(self, n: str) -> int:
        return self.persistent.index(n)


class _Tables:
    def __init__(self, T: int):
        self.off = {
            "ix_vis1": 0x1000,
            "ix_vis2": 0x2000,
            "ix_visb": 0x3000,
            "ix_visc": 0x4000,
            "cmp_blocks1": 0x5000,
            "cmp_blocks2": 0x6000,
            "ix1.rec": 0x7000,
            "ix1.gb": 0x8000,
            "ix2.rec": 0x9000,
            "ix2.gb": 0xA000,
        }
        self.T = T


def _stub_model(T: int, prefill: bool, cs: int = -1):
    """A DeepSeekV41Gaudi with the real methods and the fixture's state (no device, no compiled recipes)."""
    s = M.Shape(T, prefill)
    m = object.__new__(M.DeepSeekV41Gaudi)
    m.cfg = type(
        "Cfg", (), {"candidate_source_layer": cs, "compress_ratios": [1] * 40,
                    "candidate_topk_blocks": 2048, "index_source_layers": ()}
    )()
    m.kmax = 516096
    m.pages = 4032
    m.ix_slab_cols = T
    m.table = 0
    m.tables = {s: _Tables(T)}
    m.loff = {0: 0xB000}
    m.io = {
        "ix_q8": 0x10000, "ix_qs": 0x11000, "ix_w": 0x12000, "ix_thr": 0x13000,
        "ix_list": 0x14000, "ix_lslots": 0x15000, "ix_sink": 0x16000,
        "cand_bmax": 0x17000, "cand_thr": 0x18000, "cand_list": 0x19000, "cand_slots": 0x1A000,
        "ix_score_sparse": 0x1B000, "ix_cpos": 0x1C000, "cand_list": 0x19000,
    }
    class _IO(dict):
        def __missing__(self, key):
            self[key] = 0x1F000
            return 0x1F000
    m.io = _IO(m.io)
    m.ix_slab = 0x20000
    m.ix_cand_bmax = 0x24000
    m.ix_cand_cbase = 0x25000
    m.ix_tile = 0x20000
    m.ix_visc = 0x4000
    m.w = {}
    m.consts = {"ix_none": 0x30000}
    m.cp4 = None
    m._cp4_dyn = None
    m.ix_rbuf = [0, 0]
    m.ix_pbuf = [0, 0]
    m.ix_brbuf = [0, 0]
    m.ix_bpbuf = [0, 0]
    m.ix_bbase = 0
    m.ix_merge = [0, 0]
    m.ix_pos = [0, 0]
    m.ix_tp = lambda shape: 1
    m.ix_lpg = lambda shape: 1
    m.ixc_launches = lambda shape: 0
    m.ixsc_batches = lambda shape: 0
    m.sparse_batch = lambda shape: 0
    # the recipe map: one fake recipe per key the rows arm asks for, with the graph's own persistent names
    m.r = {}
    for r in (1, 2):
        for g in {g for _, g in m.score_groups(r)}:
            names = {"ix_score", "ix_vis", "cmp_blocks", "cmp_loff", "ix_q8", "ix_qs", "ix_w"}
            for j in range(g):
                names |= {f"ix_s{j}.p0", f"ix_gb{j}", f"ix_sink{j}", f"ix_psink{j}"}
            m.r[("ixr_score", s, r, g)] = _Recipe(f"index_scoreg{g}_T{T}_r{r}", names)
        m.r[("ixr_sel", s, r)] = _Recipe(f"ix_selp_T{T}_r{r}", PLAIN_NAMES)
        if prefill:
            m.r[("ixr_selpf", s, r)] = _Recipe(f"index_select_T{T}_r{r}_pf576", PF_NAMES)
            m.r[("ixr_dscore", s, r)] = _Recipe(f"index_scoreg1_d_T{T}_r{r}", {
                "ix_score", "ix_vis", "cmp_blocks", "cmp_loff", "ix_q8", "ix_qs", "ix_w",
                "ix_s0.p0", "ix_gb0", "ix_sink0", "ix_psink0"})
            m.r[("ixr_dthr", s, r)] = _Recipe(f"ix_thr_T{T}_r{r}", {"ix_score", "ix_vis", "ix_thr"})
        else:
            m.r[("ixr_selr", s, r)] = _Recipe(f"index_select_T{T}_K_r{r}_radix", RADIX_NAMES)
            m.r[("ixr_cand", s, r)] = _Recipe(
                f"ix_candsrc_T{T}_K_r{r}", {"ix_score", "ix_vis", "ix_visb", "ix_none", "ix_cbase",
                                            "cand_bmax", "cand_thr", "cand_list", "cand_slots"})
        if cs >= 0:
            # the chain's recipes for the user layers' sparse arm (the real _ix_ops builds them; the names
            # are the chain's own and are not what this stub pins)
            m.r[("ixchain", s, "plain", False)] = _Recipe(f"ixchain_plain_T{T}", set())
            m.r[("ixchain", s, "plain", True)] = _Recipe(f"ixchain_plain_carry_T{T}", set())
            m.r[("ixchain", s, "mask", False)] = _Recipe(f"ixchain_mask_T{T}", set())
            m.r[("ixchain", s, "mask", True)] = _Recipe(f"ixchain_mask_carry_T{T}", set())
            m.r[("ixc", s)] = _Recipe(f"ixc_T{T}", set())
            m.r[("sel", s, "user", "sparse")] = _Recipe(f"sel_user_sparse_T{T}", set())
            m.ix_chain_recipes = lambda ratio: 1
            m.ix_tiles_padded = lambda ratio: 8
            m.ix_chain_window = lambda shape: 16 << 20
            m.ix_bbase = 0x21000
            m.ix_pf = 0x22000
            m.ix_czero = 0x23000
            m.ix_bbuf = [0, 0]
            m.ix_bpbuf = [0, 0]
            m.kc = 16384
            m.sparse_batch = lambda shape: min(shape.T, 64)
            m.ixc_launches = lambda shape: 1
            m.ixsc_batches = lambda shape: 1
            m.ix_brbuf = [0, 0]
            m.ix_bpbuf = [0, 0]
    m._op = lambda recipe, layer, names, copy=None: M.DeepSeekV41Gaudi._op(m, recipe, layer, names, copy)
    return m, s


def test_rows_arm_graphs_registers_radix_for_decode_and_prefilter_for_prefill():
    for prefill in (False, True):
        m, s = _stub_model(4 if not prefill else 2048, prefill)
        for r in (1, 2):
            keys = set(m.rows_arm_graphs(StubDevice(), DIMS, s, r, 13730, M.rows_arm_query_block(s)))
            assert ("ixr_sel", s, r) in keys
            if prefill:
                assert ("ixr_selpf", s, r) in keys, keys
                assert ("ixr_selr", s, r) not in keys, keys
            else:
                assert ("ixr_selr", s, r) in keys, keys
                assert ("ixr_selpf", s, r) not in keys, keys
                # the dense arm's mask is prefill-only
                assert ("ixr_dscore", s, r) not in keys and ("ixr_dthr", s, r) not in keys


@pytest.mark.parametrize("prefill", [False, True], ids=["decode", "prefill"])
def test_row_ops_second_selection_arm_is_radix_on_decode_and_prefilter_on_prefill(prefill):
    """The real `_ix_ops`/`row_ops`/`_op` on a stub: the second selection arm must be the radix recipe on
    decode (bound with every name it declares, ix_none from the consts), the prefilter on prefill."""
    m, s = _stub_model(4 if not prefill else 2048, prefill)
    head = {"arena": 0x50000, "dep": 0x51000}
    ops = m._ix_ops(s, 1, 0, 0, head, None, lambda name: m.tables[s].off[name])
    assert ops["ixsel"] is not None
    assert ops["ixpf"] is not None
    want = "pf576" if prefill else "_radix"
    assert want in ops["ixpf"].recipe.name, ops["ixpf"].recipe.name
    assert "radix" not in ops["ixsel"].recipe.name
    for ci, (scores, psel, pfsel) in enumerate(ops["ixchunks"]):
        assert psel.recipe is ops["ixsel"].recipe
        assert pfsel is not None and want in pfsel.recipe.name, (ci, pfsel.recipe.name)
        # every declared name of the second arm's recipe is bound (the real `_op` raises on an unbound
        # name), and decode's radix arm takes ix_none from the consts
        assert len(pfsel.slots) == len(pfsel.recipe.persistent)
        if not prefill:
            assert int(pfsel.addresses[pfsel.index("ix_none")]) == m.consts["ix_none"]


def test_the_cand_src_graph_is_bmax_thr_bcnt_list():
    guids = _guids(lambda: L.index_cand_src_graph(StubDevice(), DIMS, 1, 4096, 2048))
    assert guids == ["rg_ds_ix_bmax_nat_f32", "rg_ix_thr_f32", "rg_ix_bcnt_f32", "rg_ix_list_f32"], guids


def test_the_score_g_window_lets_adjacent_tiles_overlap():
    """index_score_g_graph's staging window: at T=1 the staging is ~0.7 MB, so window = min(g, 24) = 8 -- the
    first tiles have NO dep edge and only tile i >= window waits for tile i - window's place. (window 1 was
    the old serial chain.)"""
    from test_ds41_graph_reads import StubDevice

    from resin_models_gaudi.synapse.graph import Graph

    deps: list[tuple[int, int]] = []
    nodes: list[str] = []
    orig_node = Graph.node
    orig_dep = Graph.dep

    def node(self, guid, inputs, outputs, params=b"", name=None):
        h = orig_node(self, guid, inputs, outputs, params, name)
        nodes.append(guid)
        return h

    def dep(self, a, b):
        deps.append((a, b))
        return orig_dep(self, a, b)

    Graph.node = node
    Graph.dep = dep
    try:
        L.index_score_g_graph(StubDevice(), DIMS, 1, 1, 2048, 16, 8, kvis=16384, query_block=1, cpages=64)
    finally:
        Graph.node = orig_node
        Graph.dep = orig_dep
    assert len(deps) == 0, ("T=1 staging fits all 8 tiles in the 16 MiB window", deps)
    # T=4: staging ~2.7 MB a tile -> window = 16 MiB / 2.7 MB = 5 -> tiles 5..7 wait for tiles 0..2
    deps.clear()
    Graph.node = node
    Graph.dep = dep
    try:
        L.index_score_g_graph(StubDevice(), DIMS, 4, 4, 2048, 16, 8, kvis=16384, query_block=1, cpages=64)
    finally:
        Graph.node = orig_node
        Graph.dep = orig_dep
    assert len(deps) == 2 * (8 - 6), ("T=4: window 6, so tiles 6 and 7 wait (two first nodes each)", len(deps))


def test_decode_candidate_source_publishes_cand_list_and_users_keep_the_sparse_arm():
    m, s = _stub_model(4, False, cs=20)
    head = {"arena": 0x50000, "dep": 0x51000}
    # the candidate source (layer 20): the rows arm plus the block publication over the slab
    ops = m._ix_ops(s, 1, 20, 0, head, None, lambda name: m.tables[s].off.get(name, 0))
    assert len(ops["ixcand"]) == 1, ops["ixcand"]
    assert len(ops["ixchunks"]) == 1
    assert ops["ixpf"] is not None
    # the user layer (24): the chain's sparse candidate arm, no rows-arm ops
    u = m._ix_ops(s, 1, 24, 0, head, None, lambda name: m.tables[s].off.get(name, 0))
    assert "ixchunks" not in u and "ixcand" not in u, sorted(u)
    assert "ixc2" in u and "ixsp" in u, sorted(u)
