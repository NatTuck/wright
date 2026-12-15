"""Host-only gates for the ONE-SHOT 640-key attention tile (no card, no Synapse library).

`attention_out_tile_graph(one_block=True)` replaces the 2-block online recurrence (window 128 + listed 512)
with ONE 640-key block: one gather (`ds_gather_winlist_blk`, both key sets into a unified staging), one mixed
dequant node (`ds_ldec_wl`), ONE QK batch_gemm (N=640), ONE `ds_attn_online` (B=640, a global max over the
640 keys from the `mx_init`/`sm_init` constants), ONE PV batch_gemm (K=640) and `ds_attn_online_fin` reading
the fresh PV output as the accumulator -- no `online_init`, no `acc`. The 2-block path stays the DEFAULT until
the device gate (`RESIN_DS41_TILE_ONE_BLOCK=1` or an explicit `one_block=True` turns the one-shot on).

What this file pins, all on a stub device (the real builders run, `Graph.node` is recorded):

* the node census of both geometries (10 vs 17 nodes; 2 vs 4 GEMMs; 1 vs 2 online; 0 vs 2 acc; 0 vs 1 init);
* the one-shot's tensor shapes (the unified staging, ks, the 640-key score/P, pv, the (nh, Q) init state);
* the gather's arena form: the two-arena kernel on a CP4 round (`cmp_arena_blocks != 0`), the one-arena
  `_local` variant on the ordinary path (two inputs bound to one address range are refused by Synapse);
* the default is OFF and the explicit/env switch is what selects the one-shot;
* every custom kernel a tile graph names has a `kernels/<stem>.c` AND a `glue.cpp` geometry + access-pattern
  entry (the "enumerate the callers, not the kernels" lesson: a kernel with no glue entry fails only on the
  card);
* `_op` binds `mx_init`/`sm_init` from the model's constants with no call-site names-dict change.
"""

from __future__ import annotations

import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_ds41_graph_reads import StubDevice  # noqa: E402

KERNELS = ROOT / "models/gaudi/resin_models_gaudi/kernels"
GLUE = ROOT / "models/gaudi/resin_models_gaudi/synapse/native/glue.cpp"


def _dims(heads: int, groups: int):
    from resin_models_gaudi.deepseek_v41 import layers as L

    return L.Dims(
        hidden=5120, heads=heads, head_dim=512, q_lora=1280, o_lora=1024, groups=groups, expert=576,
        experts=384, top=6, vocab=32320, eps=1e-20, hc_iters=20, hc_eps=1e-6, limit=10.0,
        route_scale=1.5, ranks=4,
    )  # fmt: skip


def _tile(one_block, *, cp4: bool):
    """The tile graph at the shape the model builds: CP4 round (nh=64, T=R=512, staging + pool arenas) or the
    ordinary prefill bucket (nh=16, T=2048, one arena)."""
    from resin_models_gaudi.deepseek_v41 import layers as L

    if cp4:
        d = _dims(64, 8)
        return L.attention_out_tile_graph(
            StubDevice(), d, 512, 1, 4032, win_slots=8, win_keys=640, win_pages=4032,
            cmp_arena_blocks=383, one_block=one_block,
        )
    d = _dims(16, 2)
    return L.attention_out_tile_graph(
        StubDevice(), d, 2048, 4096, 4032, win_slots=16, win_keys=384, win_pages=4032,
        one_block=one_block,
    )


def _nodes(g):
    return getattr(g, "_rw", [])


def test_the_one_shot_graph_is_ten_nodes_two_gemms_one_online_and_no_acc():
    from resin_models_gaudi.deepseek_v41 import layers as L

    g = _tile(True, cp4=True)
    nodes = _nodes(g)
    guids = [n[0] for n in nodes]
    assert len(nodes) == 10, guids
    # the one-shot's order: view, gather, staging reshapes, mixed dequant, ks reshape, QK, online, PV, fin
    assert guids == [
        "reshape",
        "rg_ds_gather_winlist_blk_f32",
        "reshape",
        "reshape",
        "rg_ds_ldec_wl_f32",
        "reshape",
        "batch_gemm",
        "rg_ds_attn_online_f32",
        "batch_gemm",
        "rg_ds_attn_online_fin_f32",
    ], guids
    assert guids.count("batch_gemm") == 2
    assert guids.count("rg_ds_attn_online_f32") == 1
    assert guids.count("rg_ds_attn_online_fin_f32") == 1
    assert "rg_ds_attn_acc_f32" not in guids, "the one-shot must not carry the accumulator node"
    assert "rg_ds_attn_online_init_f32" not in guids, "the initial state is the mx_init/sm_init constants"
    assert guids.count("rg_ds_ldec_wl_f32") == 1
    assert not any("gather_win_blk" in x or "gather_list" in x for x in guids), (
        "the one-shot must gather both key sets in ONE node"
    )
    assert L.ATTN_ONE_KEYS == 640
    assert g.name.endswith("_O1"), g.name


def test_the_two_block_graph_is_unchanged_and_remains_the_default():
    from resin_models_gaudi.deepseek_v41 import layers as L

    assert L.ATTN_ONE_BLOCK is False or L.ATTN_ONE_BLOCK is True  # a bool, read from the env at import
    g = _tile(False, cp4=True)
    guids = [n[0] for n in _nodes(g)]
    assert len(guids) == 17, guids
    assert guids.count("batch_gemm") == 4
    assert guids.count("rg_ds_attn_online_f32") == 2
    assert guids.count("rg_ds_attn_acc_f32") == 2
    assert guids.count("rg_ds_attn_online_init_f32") == 1
    assert guids.count("rg_ds_attn_online_fin_f32") == 1
    assert "rg_ds_gather_win_blk_f32" in guids and "rg_ds_gather_list_blk_f4_f32" in guids
    assert not g.name.endswith("_O1"), "the 2-block name must stay suffix-free (the A/B and the trace regex)"
    # the default (one_block=None) is the env flag: OFF unless RESIN_DS41_TILE_ONE_BLOCK is set, and the flag's
    # expression is pinned in the source so a default flip is a visible edit (the merge must not change any
    # existing boot before the device gate)
    import inspect

    src = inspect.getsource(L)
    assert 'ATTN_ONE_BLOCK = os.environ.get("RESIN_DS41_TILE_ONE_BLOCK", "") not in ("", "0")' in src
    explicit = L.attention_out_tile_graph(
        StubDevice(), _dims(64, 8), 512, 1, 4032, win_slots=8, win_keys=640, win_pages=4032,
        cmp_arena_blocks=383, one_block=None,
    )
    assert explicit.name.endswith("_O1") == L.ATTN_ONE_BLOCK
    # and the explicit parameter overrides the flag in both directions
    forced_on = _tile(True, cp4=True)
    forced_off = _tile(False, cp4=True)
    assert forced_on.name.endswith("_O1") and not forced_off.name.endswith("_O1")


def test_the_one_shot_arena_form_follows_the_round_s_two_arenas():
    cp4 = _tile(True, cp4=True)
    ordinary = _tile(True, cp4=False)
    cp4_guids = [n[0] for n in _nodes(cp4)]
    ord_guids = [n[0] for n in _nodes(ordinary)]
    assert cp4_guids[1] == "rg_ds_gather_winlist_blk_f32", cp4_guids
    assert ord_guids[1] == "rg_ds_gather_winlist_blk_local_f32", ord_guids
    # the two-arena graph declares both arenas; the one-arena graph declares only `arena` (binding two inputs
    # to one address range is refused by Synapse)
    cp4_p = {n for n, t in cp4.tensors.items() if t.persistent}
    ord_p = {n for n, t in ordinary.tensors.items() if t.persistent}
    assert {"arena", "cmp_arena"} <= cp4_p
    assert "arena" in ord_p and "cmp_arena" not in ord_p
    # the gather's input order (the kernel signature): two arenas, then the tables, then dep
    gather_in = [n for n in _nodes(cp4)[1][1] if n in cp4.tensors]
    assert gather_in == [
        "arena", "cmp_arena", "win_pages", "tile_off", "wslots", "meta", "ix_list", "cmp_blocks",
        "cmp_loff", "ix_lslots", "dep",
    ], gather_in
    gather_in_ord = [n for n in _nodes(ordinary)[1][1] if n in ordinary.tensors]
    assert gather_in_ord == [
        "arena", "win_pages", "tile_off", "wslots", "meta", "ix_list", "cmp_blocks", "cmp_loff",
        "ix_lslots", "dep",
    ], gather_in_ord


def test_the_one_shot_tensor_shapes_and_its_constant_initial_state():
    for cp4, heads, q in ((True, 64, 256), (False, 16, 256)):
        g = _tile(True, cp4=cp4)
        nodes = _nodes(g)
        shapes = {n: g.tensors[n].shape for _guid, _ins, outs in nodes for n in outs}
        # the unified staging: codes (512, 640, Q), scales (32, 640, Q), idx (640, Q)
        assert shapes["t2"] == (512, 640, q), shapes
        assert shapes["t3"] == (32, 640, q), shapes
        assert shapes["t4"] == (640, q), shapes
        # the dequant output reshaped to the key slab (512, 640, Q)
        assert shapes["t7"] == (512, 640 * q), shapes
        assert shapes["t8"] == (512, 640, q), shapes
        # the 640-key score, P, and the fresh PV output fin reads as the accumulator
        assert shapes["t9"] == (640, heads, q), shapes
        assert shapes["t10"] == (640, heads, q), shapes
        assert shapes["t14"] == (512, heads, q), shapes
        assert shapes["o_tile"] == (512, heads, q), shapes
        # the initial running state is a persistent constant pair (nh, Q); no init node writes it
        assert g.tensors["mx_init"].shape == (heads, q)
        assert g.tensors["sm_init"].shape == (heads, q)
        assert g.tensors["mx_init"].persistent and g.tensors["sm_init"].persistent
        # the online node's inputs: sc, mx_init, sm_init, idx (the kernel's order)
        online = next(n for n in nodes if n[0] == "rg_ds_attn_online_f32")
        assert [n for n in online[1] if n in g.tensors] == ["t9", "mx_init", "sm_init", "t4"], online
        # the fin node's inputs: pv, max, sum, sink, cs_inv (pv IS the accumulator)
        fin = next(n for n in nodes if n[0] == "rg_ds_attn_online_fin_f32")
        assert [n for n in fin[1] if n in g.tensors][:3] == ["t14", "t12", "t13"], fin


def test_every_tile_kernel_has_a_source_and_a_glue_entry():
    """A custom kernel the graph names must exist AND be registered in glue.cpp (geometry + access pattern):
    a missing entry is not a build error, it is a launch failure on the card ("enumerate the callers")."""
    glue = GLUE.read_text()
    for cp4 in (True, False):
        for one_block in (False, True):
            g = _tile(one_block, cp4=cp4)
            for guid, _ins, _outs in _nodes(g):
                if not (guid.startswith("rg_") and guid.endswith("_f32")):
                    continue
                stem = guid[len("rg_") : -len("_f32")]
                assert (KERNELS / f"{stem}.c").is_file(), f"{guid}: no kernels/{stem}.c"
                prefixes = re.findall(r'is\("([a-z0-9_]+)"\)', glue)
                assert any(stem == p or stem.startswith(p) for p in prefixes), (
                    f"{guid}: no geom entry in glue.cpp (geom_glm/geom_for); is() prefixes checked"
                )
    # the two NEW kernels carry an access pattern too (ap_for); a missing AP is legal for a kernel whose
    # tensors the compiler can treat whole (ds_attn_online has none), but the dequant's output pattern is what
    # the SRAM slicer reads, and the gather writes two shapes into one staging slab
    assert re.search(r'strncmp\(n, "ds_gather_winlist_blk", \d+\) == 0', glue)
    assert re.search(r'strcmp\(n, "ds_ldec_wl"\) == 0', glue)
    assert "ap_gather_winlist" in glue and "ap_ldec_wl" in glue


def test_the_mixed_dequant_and_the_one_arena_gather_variants_exist():
    """The one-shot's own kernels, named explicitly so a rename is caught here rather than by a launch."""
    for stem in ("ds_gather_winlist_blk", "ds_gather_winlist_blk_local", "ds_ldec_wl"):
        assert (KERNELS / f"{stem}.c").is_file(), stem
    local = (KERNELS / "ds_gather_winlist_blk_local.c").read_text()
    assert "#define ONE_ARENA" in local and '#include "ds_gather_winlist_blk.c"' in local
    # the 2-block kernels the one-shot replaces stay (the A/B arm and the other graphs still use them)
    for stem in ("ds_gather_win_blk", "ds_gather_list_blk_f4", "ds_ldec_f4", "ds_attn_online"):
        assert (KERNELS / f"{stem}.c").is_file(), stem


def test_the_model_binds_mx_init_and_sm_init_from_its_constants():
    """`_op` resolves the one-shot's initial-state names from `self.consts` (no call-site names-dict change),
    and the constants' allocator names both in `_compile` and `_refresh_consts`."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import model as M

    model_src = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
    # both const loops size the pair, and mx_init is filled with -1e30 (ds_attn_online's finite init max)
    assert model_src.count('"mx_init",') >= 2 and model_src.count('"sm_init",') >= 2
    assert model_src.count("-1.0e30") >= 2
    # and the CP4 tile's (nh, Q) need is accounted for before the constants are allocated (the ordinary
    # recipe's 16-head tensor is smaller than the round's 64-head one; `_refresh_consts` never grows a buffer)
    assert "min(L.ATTN_TILE_Q, C4.R)" in model_src

    # `_op` binds the pair from self.consts with an empty names dict
    class _T:
        def __init__(self, nbytes):
            self.nbytes = nbytes

    recipe = SimpleNamespace(
        persistent={"mx_init": _T(65536), "sm_init": _T(65536)},
        name="attn_out_tile_O1",
        handle=0,
        slot=lambda n: {"mx_init": 0, "sm_init": 1}[n],
    )
    stub = SimpleNamespace(
        cp4=None, _spans=[], _cp4_dyn=None, w={}, io={}, consts={"mx_init": 0x1000, "sm_init": 0x2000},
        _span_table=lambda: [], _span_of=lambda a: None,
    )
    op = M.DeepSeekV41Gaudi._op(stub, recipe, None, {})
    assert op.addresses[op.index("mx_init")] == 0x1000
    assert op.addresses[op.index("sm_init")] == 0x2000


@pytest.mark.parametrize("cp4", [False, True])
def test_the_one_shot_graph_has_no_orphan_reads_or_read_before_write(cp4, monkeypatch):
    """The dataflow invariants the ordinary sweep holds over every step graph, over the one-shot tile."""
    from test_ds41_graph_reads import ordering_violations

    g = _tile(True, cp4=cp4)
    nodes = _nodes(g)
    persistent = {n for n, t in g.tensors.items() if t.persistent}
    read = {n for _guid, ins, _outs in nodes for n in ins if n is not None}
    written = {n for _guid, _ins, outs in nodes for n in outs}
    assert not ((read - persistent) - written), "the one-shot reads an anonymous tensor it never writes"
    early = [n for n in ordering_violations(nodes) if n not in persistent]
    assert not early, f"the one-shot reads before writing: {early}"


def test_the_model_families_build_with_the_one_shot_enabled(monkeypatch):
    """With ATTN_ONE_BLOCK on, the REAL `_graphs()` and `_cp4_graphs()` builders produce the one-shot tile in
    both families and still satisfy the read/write invariants over every graph (the sweep's own predicates)."""
    from test_ds41_graph_reads import _fake_model, ordering_violations

    from resin_models_gaudi.deepseek_v41 import layers as L

    monkeypatch.setattr(L, "ATTN_ONE_BLOCK", True)
    for cp4 in (False, True):
        m = _fake_model(cp4=cp4)
        graphs = m._cp4_graphs() if cp4 else m._graphs()
        tile_keys = [k for k in graphs if "out_tile" in str(k)]
        assert tile_keys, f"no out_tile graph in the {'cp4' if cp4 else 'ordinary'} family"
        for key in tile_keys:
            g = graphs[key]
            guids = [n[0] for n in _nodes(g)]
            assert g.name.endswith("_O1"), (key, g.name)
            assert len(guids) == 10, (key, guids)
        for key, g in graphs.items():
            nodes = _nodes(g)
            persistent = {n for n, t in g.tensors.items() if t.persistent}
            read = {n for _guid, ins, _outs in nodes for n in ins if n is not None}
            written = {n for _guid, _ins, outs in nodes for n in outs}
            assert not ((read - persistent) - written), f"{key}: anonymous read with no writer"
            assert not [n for n in ordering_violations(nodes) if n not in persistent], (
                f"{key}: read before write"
            )
        for g in graphs.values():
            g.destroy()
