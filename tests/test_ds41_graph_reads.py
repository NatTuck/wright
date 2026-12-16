"""Every tensor a step graph READS has a writer in that graph: the static read/write sweep.

This is a REGRESSION GUARD, not a correctness gate. It passes on the code as it stands and its value is
that it fails on a *future* break -- the class it covers is "a graph reads a buffer no node in it writes",
which is one of the shapes a request-contamination defect takes (the read returns whatever the previous
request left). It says nothing about whether the values written are right.

How it works, and why it needs no card and no Synapse library: `Graph` is a thin wrapper over the Synapse
handle calls, so a stub device that returns an integer for every `rg_*` call is enough to build the real
graphs. `Graph.node` is wrapped to record each node's input and output tensor names, which gives every
graph's read set and write set. No compilation happens, no recipe is built, no device is opened.

WHAT THE ORDINARY SWEEP DOES NOT BUILD, and therefore says nothing about: the dense compressor arm, a
hashing Engram, DSpark (the draft attention/markov/inject graphs), and media. The fixture pins each of them
off (`test_the_sweep_states_which_arms_it_does_not_build`), so a change that makes one of them active is
visible here rather than silently passing as "covered".

CP4 IS NOT ONE OF THEM ANY MORE. `_graphs()` builds the round's family only when `cp4_requested`, and the
ordinary sweep pins that off; `cp4_read_write` builds it separately with `cp4_requested = True` and runs the
same two predicates over the result. That family is what a round actually runs, so leaving it out meant the
path this branch is building was the path with no structural audit.

The audit is in two halves:

* **anonymous tensors** (graph-local, no persistent binding): a read of one with no writer in the same
  graph is an uninitialised-scratch read. This is the half that is *always* a defect, and it is the half
  the numbers below are about.
* **persistent tensors** (bound at launch from a host buffer, a weight or the arena): a read with no writer
  in the same graph is normal -- it is an input. What would be a defect is a persistent read with no
  writer *anywhere*, which is checked separately and reported against a reviewed allow-list.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ds41_fixture import config as _config  # noqa: E402


# --------------------------------------------------------------------------- stub device
class _Lib:
    """Every `rg_*` handle call returns a fresh integer, which is all `Graph` does with them."""

    def __init__(self):
        self.n = 1000

    def __getattr__(self, name):
        def call(*a, **k):
            self.n += 1
            return self.n

        return call


class _Digests(dict):
    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        return "stub"


class _Libraries:
    kernel_digests = _Digests()
    glue_digest = graph_digest = synapse_build = "stub"


class StubDevice:
    """A `Device` that opens nothing: the two attributes `Graph`/`LayerGraph` touch, and a pass-through
    `check`."""

    lib = _Lib()
    libraries = _Libraries()

    def check(self, status, what=""):
        return status

    def malloc(self, nbytes):
        return 0

    def h2d(self, address, array):
        return None


def _install_recorder() -> None:
    """Make every `Graph.node` record (guid, input names, output names) on the graph object, once.

    Installed at import, not for the duration of a fixture, so a graph built by any test in this module is
    inspectable -- including the two-node probe the ordering check's own test builds.
    """
    from resin_models_gaudi.synapse import graph as G

    if getattr(G.Graph, "_records_nodes", False):
        return
    original = G.Graph.node

    def node(self, guid, inputs, outputs, params=b"", name=None):
        record = getattr(self, "_rw", None)
        if record is None:
            record = self._rw = []
        record.append(
            (
                guid,
                [None if t is None else t.name for t in inputs],
                [t.name for t in outputs],
            )
        )
        return original(self, guid, inputs, outputs, params, name)

    G.Graph.node = node
    G.Graph._records_nodes = True


_install_recorder()


@pytest.fixture(scope="module")
def read_write():
    """`_graphs()` built on a stub device, as {key: graph}."""
    return _fake_model()._graphs()


@pytest.fixture(scope="module")
def media_read_write():
    """`_graphs()` with the IMAGE arm on -- `media=True` is in the shipped tp4 preset, so this is the
    ordinary path as it is actually served, and both other sweeps pin it off."""
    return _fake_model(media=True)._graphs()


@pytest.fixture(scope="module")
def cp4_read_write():
    """`_cp4_graphs()` built on the same stub device: the CP4 round's OWN recipes.

    A second family, not a variant of the first: `_graphs()` builds it only when `cp4_requested`, and the
    ordinary sweep pins that off (see `test_the_sweep_states_which_arms_it_does_not_build`). CP4's graphs
    are the ones a round actually runs, so leaving them unaudited meant the path we are building was the
    path with no structural check.
    """
    return _fake_model(cp4=True)._cp4_graphs()


def _fake_model(cp4: bool = False, media: bool = False):
    """An instance with only the state `_graphs`/`_cp4_graphs` and their helpers read, so the REAL builders
    run. ``cp4`` selects the CP4 round family, whose graphs are built only when the process asked for CP4;
    ``media`` selects the image arm, which the SHIPPED tp4 preset turns on."""
    from collections import defaultdict

    from resin_models_gaudi.deepseek_v41 import cache as W
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41 import model as M

    class Fake(M.DeepSeekV41Gaudi):
        # the two properties with no setter, taken from the instance dict / a constant
        @property
        def shapes(self):
            return self.__dict__["_shapes"]

        cp4_requested = property(lambda self: cp4)

    cfg = _config()
    m = object.__new__(Fake)
    geo = W.CacheGeometry.from_config(
        cfg,
        layers=cfg.num_hidden_layers,
        max_write=128,
        draft_layers=cfg.num_nextn_predict_layers,
    )
    m.device = StubDevice()
    m.cfg = cfg
    m.d = L.Dims.of(cfg, 4, cfg.vocab_size // 4)
    m.nranks = 4
    m.n_layers = cfg.num_hidden_layers
    m.geo = geo
    m.kmax = -(-(65536 + M.TMAX) // 4096) * 4096
    m.pages = m.kmax // W.PAGE_TOKENS
    m.kb = -(-m.kmax // 8 // 4096) * 4096
    m.state_rows = geo.state_rows_per_block
    m.arena_blocks = 4096
    m._shapes = [M.Shape(t, False) for t in M.DECODE_BUCKETS] + [
        M.Shape(t, True) for t in M.PREFILL_BUCKETS
    ]
    m._allocs, m._constants, m._spans = [], set(), []
    m.consts = {}
    m.media = media
    # `img_columns` (the `img` buffer's width, which the media graph declares) is
    # `max(TMAX, max_batch_size * VISION_MAX_IMAGE_TOKENS)`, so the fixture needs a batch target
    m.max_batch_size = 4
    m.stages = 0
    m.d_draft = None
    m.engram = None
    m.block = cfg.dspark_block_size
    # the CP4 round's own geometry: `cp4_tp` tokens a rank a round (the shipped default) and no per-layer
    # debug capture (which would add probe buffers the program does not bind)
    m.cp4_tp = 1024
    m._cp4_capture = False
    # the rows arm (the default prefill selection) is built only with long-context state; one index-key
    # tile's worth is enough to construct its graphs
    m.kc = M.INDEX_KEYS
    m.engram_layers = list(cfg.engram_layer_ids)
    m._ratio = lambda layer: cfg.compress_ratios[layer]
    m._attention_key = M.DeepSeekV41Gaudi.__dict__["_attention_key"].__get__(m)
    m.ix_rows = lambda s: L.INDEX_RUN
    m.ix_parts = lambda s: 1
    m.ix_tiles_padded = lambda r: 1
    m.ix_rec_stride = lambda s: 256
    m.dense = lambda s: False
    m.sparse_batch = lambda s: 1
    m.eg_sharded = lambda s: False
    m.hashed = lambda s: False
    m.eg_vocab = 0
    m.w = defaultdict(lambda: 1)
    m.ix_slab, m.ix_visc, m.ix_tile, m.ix_czero = (
        0x2000000,
        0x3000000,
        0x4000000,
        0x5000000,
    )
    m.ix_slab_cols = M.ix_slab_cols_for(m.kmax)
    m.ix_row_R = M.ix_row_chunk(m.kmax)
    m.ix_slab_kvis = m.ix_chunks(1) * M.INDEX_KEYS
    return m


# --------------------------------------------------------------------------- the guard
def test_no_graph_reads_an_anonymous_tensor_it_does_not_write(read_write):
    """A graph-local tensor read with no writer in its own graph is uninitialised scratch.

    This is the invariant the whole step-program design rests on ("a graph writes every byte it reads"),
    and the one a stale-read contamination defect would break. It holds today over every graph of the
    ordinary path; a future graph that reads a scratch tensor before writing it fails here in a second
    instead of producing a wrong answer on a card.
    """
    bad = {}
    for key, graph in read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        read, written = set(), set()
        for _guid, ins, outs in getattr(graph, "_rw", []):
            written.update(outs)
            read.update(n for n in ins if n is not None)
        orphans = sorted((read - persistent) - written)
        if orphans:
            bad[str(key)] = orphans
    assert not bad, (
        "these graphs read a graph-local tensor that no node in the same graph writes, so the read "
        f"returns the previous launch's bytes: {bad}"
    )


def ordering_violations(nodes) -> list[str]:
    """Graph-local tensors a node reads before ANY earlier node has written them.

    `nodes` is `[(guid, input names, output names)]` in construction order, which is the graph's execution
    order unless a `dep` reorders it. Walking the list once and carrying the set written so far is the only
    way to answer this: comparing against the union of every write in the graph answers a different
    question ("is it never written"), which the test above already asks.

    Split out so it can be tested on a graph built to break it -- see `test_the_ordering_check_sees_a_read_
    before_the_write`, which is what keeps this from being a check that cannot fire.
    """
    written: set[str] = set()
    out = []
    for _guid, ins, outs in nodes:
        for n in ins:
            if n is not None and n not in written and n not in out:
                out.append(n)
        written.update(outs)
    return out


def test_no_graph_reads_a_tensor_before_its_first_write(read_write):
    """The ordering form of the same defect: a node reading a scratch tensor no EARLIER node has written
    yet, even if a later one does. Distinct from the test above -- that one asks "is it never written", this
    one asks "is it written in time" -- and it is checked against the write set accumulated up to each read,
    not against the graph's total."""
    bad = {}
    for key, graph in read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        early = [
            n
            for n in ordering_violations(getattr(graph, "_rw", []))
            if n not in persistent
        ]
        if early:
            bad[str(key)] = early
    assert not bad, (
        f"these graphs read a graph-local tensor before any node writes it: {bad}"
    )


def test_the_ordering_check_sees_a_read_before_the_write():
    """A check that cannot fire is decoration. Build a two-node graph whose node 0 reads `scratch` and whose
    node 1 writes it: the ordering check must name `scratch`, and the "never written" test must NOT (it is
    written, just too late) -- which is exactly the difference between the two tests, and the reason the
    earlier version of this file had a duplicate."""
    from resin_models_gaudi.synapse.graph import Graph

    g = Graph(StubDevice(), "ordering_probe")
    scratch = g.tensor((4,), 0, "scratch")
    out = g.tensor((4,), 0, "out")
    g.node("rg_probe_read", [scratch], [out])
    g.node("rg_probe_write", [out], [scratch])
    nodes = [(guid, list(ins), list(outs)) for guid, ins, outs in g._rw]
    assert ordering_violations(nodes) == ["scratch"], (
        "the ordering check does not see a read that precedes the write, so the test above it cannot fail"
    )
    persistent = {n for n, t in g.tensors.items() if t.persistent}
    read = {n for _g, ins, _o in nodes for n in ins if n is not None}
    written = {n for _g, _i, outs in nodes for n in outs}
    assert not ((read - persistent) - written), (
        "the `never written` test must not flag a tensor that IS written, only late -- otherwise the two "
        "tests are the same test"
    )


def test_the_sweep_covers_the_ordinary_path(read_write):
    """A guard that builds no graphs passes for the wrong reason. Pin what the sweep must reach: every
    graph kind the ordinary step runs, for every bucket."""
    from resin_models_gaudi.deepseek_v41 import model as M

    kinds = {}
    for key in read_write:
        kinds.setdefault(key[0] if isinstance(key, tuple) else key, set()).add(
            key[1].T if isinstance(key, tuple) and hasattr(key[1], "T") else None
        )
    # the ordinary path: the embed, the per-layer attention (window, compressed pre-graph, decode attn),
    # the ffn, the head, the index chain and its device group tables, the rows arm's selection, the
    # output projections and the sampler
    for kind in (
        "embed",
        "ffn",
        "head",
        "head_sel",
        "win",
        "pre",
        "attn",
        "ix",
        "ixg",
        "ixchain",
        "out",
        "out_tile",
        "out_wo",
        "sample",
        "ixr_score",
        "ixr_sel",
        "ixr_selpf",
    ):
        assert kind in kinds, (
            f"the sweep built no {kind!r} graph; it is not covering the ordinary path"
        )
    # and per shape, structurally: a sweep that built one shape and stopped would still pass the kind
    # check above, so pin the per-shape coverage instead of a magic total
    shapes = _config_ok_buckets()
    for kind in ("embed", "ffn", "head", "win"):
        assert kinds.get(kind) == set(shapes), (
            f"the sweep built {kind} for {sorted(kinds.get(kind, set()))}, but the ordinary path builds "
            f"it for every bucket {sorted(shapes)}"
        )
    for kind in ("head_sel", "out_tile", "out_wo"):
        assert kinds.get(kind) == set(M.PREFILL_BUCKETS), (
            f"{kind} must exist for every prefill bucket"
        )
    assert kinds.get("out") == set(M.DECODE_BUCKETS), (
        "the decode out graph must exist for every bucket"
    )


def _config_ok_buckets():
    from resin_models_gaudi.deepseek_v41 import model as M

    return list(M.DECODE_BUCKETS) + list(M.PREFILL_BUCKETS)


# --------------------------------------------------------------------------- the image arm
def test_no_media_graph_reads_an_anonymous_tensor_it_does_not_write(media_read_write):
    """The same predicate with the IMAGE arm on, which is how the shipped tp4 preset runs.

    `deploy/models.py`'s `deepseek_v41-gaudi2-tp4` sets `media=True`, so `embed_img` is built and bound for
    the configuration actually served -- and both other sweeps pin `media=False`. An unaudited live arm whose
    failure mode is "answers in text" is the shape that cost this project two days.
    """
    bad = {}
    for key, graph in media_read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        read, written = set(), set()
        for _guid, ins, outs in getattr(graph, "_rw", []):
            written.update(outs)
            read.update(n for n in ins if n is not None)
        orphans = sorted((read - persistent) - written)
        if orphans:
            bad[str(key)] = orphans
    assert not bad, (
        "these graphs (image arm on) read a graph-local tensor no node in them writes: " f"{bad}"
    )


def test_no_media_graph_reads_a_tensor_before_its_first_write(media_read_write):
    """The ordering form, with the image arm on."""
    bad = {}
    for key, graph in media_read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        early = [n for n in ordering_violations(getattr(graph, "_rw", [])) if n not in persistent]
        if early:
            bad[str(key)] = early
    assert not bad, f"these graphs read a graph-local tensor before any node writes it: {bad}"


def test_the_media_arm_adds_exactly_its_own_graph(read_write, media_read_write):
    """The image arm must add one `embed_img` a bucket and nothing else, and it must reach every bucket.

    A delta assertion rather than a total: the ordinary count can move for reasons that have nothing to do
    with the image arm, and this test is about what `media=True` costs. It also fails if the arm builds
    nothing -- which is the way an arm silently stops existing.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    # the SHAPES, not the bucket values: `T = 32` is a prefill bucket and a decode bucket both, and the
    # arm builds one graph a shape
    shapes = [M.Shape(t, False) for t in M.DECODE_BUCKETS] + [
        M.Shape(t, True) for t in M.PREFILL_BUCKETS
    ]
    img = {k[1] for k in media_read_write if isinstance(k, tuple) and k[0] == "embed_img"}
    assert img == set(shapes), (
        f"embed_img was built for {sorted((s.T, s.prefill) for s in img)} and the ordinary path runs "
        f"{sorted((s.T, s.prefill) for s in shapes)}: a shape with no image graph would run an image step "
        "through the text embed"
    )
    assert len(media_read_write) - len(read_write) == len(shapes), (
        f"the image arm added {len(media_read_write) - len(read_write)} graphs for {len(shapes)} shapes; "
        "it must add exactly one `embed_img` each and nothing else"
    )
    assert set(read_write) <= set(media_read_write), (
        "turning the image arm on removed a graph the ordinary path builds"
    )


# --------------------------------------------------------------------------- the decode attention chain
def test_the_fused_decode_attention_graph_has_no_window_attention_of_its_own(read_write):
    """`attention_graph` (the 30 compressed non-source layers) runs the listed fused path, which gathers the
    window keys and computes the window scores itself (one gather and one score GEMM, shared with the pre
    half by the compiler's CSE). The pre half's own window attention part -- the `rg_ds_slot_pw1_f32`
    softmax, its PV GEMM and the `rg_ds_slot_ml*` merge, writing the persistent o1/m1/l1 nobody reads -- was
    dead work (30 recipes x ~8 us at bs1, ~11 us at bs4) and is no longer built. The window STORE stays: its
    marker is the persistent `win_stored` input the fused gather depends on."""
    attn = {k: g for k, g in read_write.items() if isinstance(k, tuple) and k[0] == "attn"}
    assert attn, "the sweep built no fused decode attention graph"
    for key, g in attn.items():
        guids = [guid for guid, _, _ in g._rw]
        for dead in (
            "rg_ds_slot_pw1_f32", "rg_ds_slot_pw_f32", "rg_ds_slot_ml1_f32", "rg_ds_slot_ml_f32",
            "rg_ds_slot_ml8_f32", "rg_ds_slot_out_f32",
        ):
            assert dead not in guids, (key, dead)
        # the fused listed path's own window half is there: ONE window gather, the combined softmax, the merge
        assert guids.count("rg_mla_gather_f32") == 1, (key, guids.count("rg_mla_gather_f32"))
        assert "rg_ds_slot_fused_f32" in guids and "rg_ds_attn_fused_f32" in guids, key
        # the window store is emitted and its marker is the persistent win_stored input
        store = [rw for rw in g._rw if rw[0] == "rg_mla_store_p2_f32"]
        assert len(store) == 1 and store[0][2] == ["win_stored"], (key, store)
        # and the dead o1/m1/l1 outputs are no longer declared
        for gone in ("o1", "m1", "l1"):
            assert gone not in g.tensors, (key, gone)


def test_the_window_layers_keep_their_window_attention(read_write):
    """The 2 ratio-0 layers (`attention_window_graph`) and the 8 pre+out layers are the window part's own
    producers: `win` keeps slot_pw1 + slot_out; `pre` (window_attn=False) declares win_stored; `out` is the
    fused listed path (one window gather + slot_fused)."""
    win = [g for k, g in read_write.items() if isinstance(k, tuple) and k[0] == "win"]
    assert win, "the sweep built no ratio-0 window graph"
    for g in win:
        guids = [guid for guid, _, _ in g._rw]
        assert "rg_ds_slot_pw1_f32" in guids or "rg_ds_slot_pw_f32" in guids, guids[:8]
        assert "rg_ds_slot_out_f32" in guids
    pre = [g for k, g in read_write.items() if isinstance(k, tuple) and k[0] == "pre"]
    assert pre, "the sweep built no pre graph"
    for g in pre:
        guids = [guid for guid, _, _ in g._rw]
        assert "rg_ds_slot_pw1_f32" not in guids
        assert "win_stored" in g.tensors
    out = [g for k, g in read_write.items() if isinstance(k, tuple) and k[0] == "out" and len(k) == 2]
    assert out, "the sweep built no decode out graph"
    for g in out:
        guids = [guid for guid, _, _ in g._rw]
        assert guids.count("rg_mla_gather_f32") == 1
        assert "rg_ds_slot_fused_f32" in guids and "rg_ds_attn_fused_f32" in guids


def test_the_decode_attention_bench_builds_the_production_recipes():
    """The one-card bench's `_plan` builds the model's `_graphs` decode attention family -- same builders,
    same arguments, same graph names as the production recipes (attn_win_T1_S1_C256_Q1, attn_T1_S1_C256_Q1_r2
    _B4032_A13730, attn_pre_T1_..._r2oi_G1_R32148, attn_out_T1_B4032_A13730) -- so a change to the step's
    graphs cannot leave the bench measuring a recipe the step no longer runs."""
    import importlib.util

    from ds41_fixture import config as _cfg_fn

    path = ROOT / "models/gaudi/tests/bench_ds41_decode_attn.py"
    spec = importlib.util.spec_from_file_location("bench_ds41_decode_attn", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = _cfg_fn()
    dev = StubDevice()
    built = {name: make(dev) for name, make in mod._plan(cfg, 1)}
    assert set(built) == {
        "attn_win", "attn_r1", "attn_r2", "attn_pre_oi_r2", "attn_pre_oi_r1", "attn_pre_i_r1", "attn_out"
    }, sorted(built)
    assert set(built) == set(mod.LAUNCHES), (sorted(built), sorted(mod.LAUNCHES))
    # 48 launches over 40 layers: the 8 pre+out layers launch twice
    assert sum(mod.LAUNCHES.values()) == 48, sum(mod.LAUNCHES.values())
    names = {k: g.name for k, g in built.items()}
    assert names["attn_win"] == "ds41_attn_win_T1_S1_C256_Q1"
    assert names["attn_r1"] == "ds41_attn_T1_S1_C256_Q1_r1_B4032_A13730"
    assert names["attn_r2"] == "ds41_attn_T1_S1_C256_Q1_r2_B4032_A13730"
    assert names["attn_pre_oi_r2"] == "ds41_attn_pre_T1_S1_C256_Q1_r2oi_G1_R32148"
    assert names["attn_pre_oi_r1"] == "ds41_attn_pre_T1_S1_C256_Q1_r1oi_G1_R32148"
    assert names["attn_pre_i_r1"] == "ds41_attn_pre_T1_S1_C256_Q1_r1i_G1_R32148"
    assert names["attn_out"] == "ds41_attn_out_T1_B4032_A13730"


def test_the_decode_attention_emits_the_critical_pole_first(read_write):
    """Emit order is what the compiler schedules on (nodes start close to their emission order and only
    adjacent independent ones overlap). Two orderings are pinned because they were measured: the listed
    gather (which reads the previous launch's listing and the arena, nothing this sub-layer computes) is
    emitted before the collapse, and the query quantization `ds_q8n` (which gates `wq_b`, the longer
    downstream pole) before the kv rope and the window store (one core each, off the critical path)."""
    seen = 0
    for key, g in read_write.items():
        if not (isinstance(key, tuple) and key[0] in ("attn", "pre")):
            continue
        guids = [guid for guid, _, _ in g._rw]
        assert guids.index("rg_ds_q8n_p2_f32") < guids.index("rg_ds_rope_f32"), key
        if key[0] == "attn":
            seen += 1
            # the collapse node: mhc_respre8_p2 (the residual update + collapse in one kernel) at decode
            # (T <= LONG_T), mhc_pre8_p2 in the wider arms
            collapse = next(g_ for g_ in guids if g_.startswith("rg_mhc_pre8_p2") or g_.startswith("rg_mhc_respre8"))
            assert guids.index("rg_ds_gather_list_f4_f32") < guids.index(collapse), key
    assert seen, "no fused decode attention graph inspected"


# --------------------------------------------------------------------------- the CP4 round's own family
def test_no_cp4_graph_reads_an_anonymous_tensor_it_does_not_write(cp4_read_write):
    """The same predicate over the CP4 round's recipes: the family `_graphs()` never builds.

    CP4's graphs are what a round actually runs -- the per-slice attention, the compressor into the send
    staging, the ffn's route half and combine, and the routed MoE over the round's global tokens. They were
    the one family with no structural audit at all, which is how a path stays dead for two days.
    """
    bad = {}
    for key, graph in cp4_read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        read, written = set(), set()
        for _guid, ins, outs in getattr(graph, "_rw", []):
            written.update(outs)
            read.update(n for n in ins if n is not None)
        orphans = sorted((read - persistent) - written)
        if orphans:
            bad[str(key)] = orphans
    assert not bad, (
        "these CP4 graphs read a graph-local tensor no node in them writes, so the read returns the "
        f"previous round's bytes: {bad}"
    )


def test_no_cp4_graph_reads_a_tensor_before_its_first_write(cp4_read_write):
    """The ordering form, over the CP4 family."""
    bad = {}
    for key, graph in cp4_read_write.items():
        persistent = {n for n, t in graph.tensors.items() if t.persistent}
        early = [n for n in ordering_violations(getattr(graph, "_rw", [])) if n not in persistent]
        if early:
            bad[str(key)] = early
    assert not bad, f"these CP4 graphs read a graph-local tensor before any node writes it: {bad}"


def test_the_cp4_sweep_covers_the_round(cp4_read_write):
    """A sweep that builds nothing passes for the wrong reason, so pin what the CP4 family must contain.

    The counts are the round's structure, not a magic number: one head, one route, one combine, one routed
    MoE, two compressors (one a ratio), the rows-arm index family at the round's own pool, and one attention
    graph a layer -- `cp4/attn` for a ratio-0 layer and `cp4/pre` + `cp4/out_tile` + `cp4/out_wo` for a
    compressed one.
    """
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    m = _fake_model(cp4=True)
    kinds: dict[str, int] = {}
    for key in cp4_read_write:
        k = key[0] if isinstance(key, tuple) else key
        kinds[k] = kinds.get(k, 0) + 1
    assert kinds.get("cp4/head") == 1, "the round's head"
    assert kinds.get("cp4/route") == 1, "the ffn sub-layer's route half"
    # ONE A ROUND GEOMETRY (`C4.ROUND_TPS`): the combine over tp columns a rank and the routed MoE over the
    # round's 4 * tp global tokens -- 512/2,048 for a 2,048-token round and 1,024/4,096 for the shipped one
    assert kinds.get("cp4/add") == len(C4.ROUND_TPS), "one combine a round geometry"
    assert kinds.get("cp4/routed") == len(C4.ROUND_TPS), "one routed MoE a round geometry"
    assert {
        key[1] for key in cp4_read_write if isinstance(key, tuple) and key[0] == "cp4/add"
    } == set(C4.ROUND_TPS), "the combine graphs are not keyed by the round's tp"
    assert {
        key[1] for key in cp4_read_write if isinstance(key, tuple) and key[0] == "cp4/routed"
    } == {C4.RANKS * t for t in C4.ROUND_TPS}, "the routed graphs are not keyed by the round's G"
    assert kinds.get("cp4/cmp") == 2, "one compressor a ratio"
    ratios = [m.cfg.compress_ratios[i] for i in range(m.n_layers)]
    zero = ratios.count(0)
    assert kinds.get("cp4/attn") == zero, f"{zero} ratio-0 layers, each with its own attention graph"
    assert kinds.get("cp4/pre") == m.n_layers - zero, "a compressed layer is pre + stream, not one launch"
    assert kinds.get("cp4/out_tile") == m.n_layers - zero, "one tile recipe a compressed layer"
    assert kinds.get("cp4/out_wo") == m.n_layers - zero, "and its wo projection"
    # and the index family is built at the ROUND's pool, not the ordinary arena's
    assert kinds.get("cp4/", 0) >= 10, "the rows-arm index family at the round's own block count"
    assert len(cp4_read_write) >= 90, (
        f"only {len(cp4_read_write)} CP4 graphs built; the round builds about a hundred, so the sweep is "
        "silently covering less than it claims"
    )
    assert C4.R == 512, "the round's tokens a slice"


def test_the_sweep_states_which_arms_it_does_not_build():
    """The counts above are the ORDINARY path. Five arms build no graphs in this fixture, so the sweep is
    silent about them -- and silence read as coverage is how a guard stops being one. Pin the exclusions,
    so a change that makes an arm active fails here (and says which one) instead of passing universally.

    WHAT THIS IS NOT: it pins the FIXTURE's flags, so it sees someone flipping one in `_fake_model` and
    cannot see an arm the fixture does not know about. It is a statement about this sweep's coverage, not
    about the engine's."""
    from resin_models_gaudi.deepseek_v41 import model as M

    m = _fake_model()
    assert m.stages == 0, "DSpark's draft graphs are not in the sweep"
    assert m.media is False, "the media/image graphs are not in the sweep"
    assert m.cp4_requested is False, (
        "the CP4 round graphs are not in the ORDINARY sweep -- they have their own, `cp4_read_write`"
    )
    assert m.engram is None, "the engram-card gather is not in the sweep"
    assert not any(m.dense(s) for s in m.shapes), (
        "the dense compressor arm is not in the sweep"
    )
    assert not any(m.hashed(s) for s in m.shapes), (
        "a hashing Engram's graphs are not in the sweep"
    )
    assert len(m.shapes) == len(M.DECODE_BUCKETS) + len(M.PREFILL_BUCKETS)


def test_the_fixture_matches_the_checkpoint():
    """When a checkpoint is present, EVERY field of the shared fixture must equal its geometry.

    Every field, not a chosen subset: the sweep and the coverage guard read `engram_layer_ids`,
    `candidate_source_layer`, `candidate_topk_blocks` and `index_topk` as well as the layer counts, so a
    comparison over ten of them would let the other six drift while this test stayed green.
    `dataclasses.fields` is what makes that exhaustive rather than a list someone has to remember to extend.

    Skips only for want of a checkpoint -- and says so in the reason rather than passing quietly.
    """
    import dataclasses
    import json
    import os

    from resin.models.deepseek_v41 import DeepSeekV41Config

    checkpoint = Path(os.environ.get("DS41_CHECKPOINT", ""))
    path = checkpoint / "config.json"
    if not path.is_file():
        pytest.skip(
            "DS41_CHECKPOINT is not set, so the shared geometry fixture cannot be compared to the "
            "checkpoint's; every other test in this file and in tests/test_ds41_table_coverage.py still ran"
        )
    real = DeepSeekV41Config.from_hugging_face(json.loads(path.read_text()))
    fixture = _config()
    differing = {
        f.name: (getattr(fixture, f.name), getattr(real, f.name))
        for f in dataclasses.fields(fixture)
        if getattr(fixture, f.name) != getattr(real, f.name)
    }
    assert not differing, (
        "the shared geometry fixture differs from the checkpoint's in these fields (fixture, checkpoint): "
        f"{differing} -- the guards would be sweeping a geometry that is not the model's"
    )


def test_the_routed_moe_s_swiglu_takes_the_page_kernel_at_the_four_rank_width(cp4_read_write):
    """`cp4/routed` at w = 576 runs `rg_ds_xact_pg_b16_f32` -- the compile-time-specialized page kernel --
    and NOT the generic `rg_ds_xact_lin_b16_f32`.

    The generic kernel runs the same math with `w0`/`t` as runtime arguments, so its row loop cannot unroll,
    the 18 per-row scale loads sit inside every member's dependency chain and h round-trips through a
    `__local__` array: the device trace put it at 64.4 ms of a round's 693 ms union (9.3 %, the second
    largest TPC node) against a 0.22 ms bundle floor a launch. The specialized kernel is 1140 -> 639 bundles
    a member (a `tpc-clang -S` count) with the scales hoisted once a page.
    """
    routed = next(g for k, g in cp4_read_write.items() if k[0] == "cp4/routed")
    guids = [guid for guid, _ins, _outs in getattr(routed, "_rw", [])]
    assert "rg_ds_xact_pg_b16_f32" in guids, "the routed MoE's SwiGLU+quant is not on the page kernel"
    assert "rg_ds_xact_lin_b16_f32" not in guids, "the generic latency-bound kernel is still in the graph"


def test_the_paged_xact_kernel_selection_by_width():
    """`_xact_paged` picks the kernel by width: `rg_ds_xact_pg_f32` at 288 (8 ranks, an f32 product),
    `rg_ds_xact_pg_b16_f32` at 576 with a BF16 product (4 ranks), the generic `_xact_lin` at any other
    width. A width that drifted into the page kernel would read rows it has no shape for, so pin all three."""
    from dataclasses import replace

    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32

    cfg = _config()
    d = L.Dims.of(cfg, 4, cfg.vocab_size // 4)
    for w, want in (
        (288, "rg_ds_xact_pg_f32"),
        (576, "rg_ds_xact_pg_b16_f32"),
        (2304, "rg_ds_xact_lin_b16_f32"),
    ):
        dw = replace(d, expert=w)
        lg = L.LayerGraph(StubDevice(), f"t_xact_{w}", dw, 2)
        y = lg.input("y", (2 * w, 1, 4), BF16)
        sx = lg.input("sx", (1, 4), F32)
        pe = lg.input("pe", (4,), I32)
        hq, hs = lg.tensor((w, 1, 4), F8), lg.tensor((1, 4), F32)
        L._xact_paged(lg, y, sx, pe, hq, hs, w, L.expert_out_dtype(lg), 10.0, 6)
        guids = [guid for guid, _ins, _outs in lg.g._rw]
        assert guids == [want], (w, guids)


def test_the_routed_moe_combines_and_reduce_scatters_in_bf16(cp4_read_write):
    """The CP4 round's routed product is BF16 end to end: the combine writes bf16
    (`rg_ds_xcomb_b16_bf16_f32`) IN SIGMA ORDER (`pack_sigma`), the reduce-scatter moves bf16, and `cp4/add`
    reads it with the ordinary Y16 widening (`rg_ds_xsum_b16_f32`), which un-sigmas it into natural row order.

    That is the reference's own arithmetic (`dsv41_cp4_prefill.cpp`: a f32->bf16 cast of moe_acc, then
    `hccl reduce_scatter_bf16`, then a bf16 routed+shared add) and half the bytes on the wire. The row-order
    trap is pinned here too: the bf16 -> f32 widen has ONE mapping (even lanes -> v1, odd -> v2; SW_LINEAR is
    the same `convert.bf16 all_lanes` instruction), so there is no natural-order bf16 read and the product is
    stored in sigma order instead -- reading a natural-order bf16 product with the widening un-permutes it a
    second time (the cos -0.0135 bug, and rel 1.414 on `test_ds41_cp4_combine_rows`)."""
    routed = next(g for k, g in cp4_read_write.items() if k[0] == "cp4/routed")
    guids = [guid for guid, _ins, _outs in getattr(routed, "_rw", [])]
    assert "rg_ds_xcomb_b16_bf16_f32" in guids, "the combine does not write the routed product as bf16"
    assert "rg_ds_xcomb_b16_f32" not in guids, "the f32 combine is still in the routed graph"
    add = next(g for k, g in cp4_read_write.items() if k[0] == "cp4/add")
    add_guids = [guid for guid, _ins, _outs in getattr(add, "_rw", [])]
    assert "rg_ds_xsum_b16_f32" in add_guids, (
        "cp4/add does not read the bf16 routed product with the Y16 widening"
    )
    assert "rg_ds_xsum_b16y32_f32" not in add_guids, "cp4/add still reads the routed product as f32"
    assert not [g for g in add_guids if "b16n" in g], "there is no natural-order bf16 read"


def test_the_moe_reduce_scatter_is_bf16_and_its_buffers_are_half():
    """The collective's dtype and the two buffers it moves: `bf16=True`, `moe_acc` (the send) bf16 and
    `moe_recv` (the receive) bf16. Pinned by source because the alternative is a device run."""
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.deepseek_v41 import native as N

    src = inspect.getsource(N)
    assert "native.reduce_scatter(send, recv, count, bf16=True)" in src, (
        "the MoE reduce-scatter is not bf16"
    )
    msrc = inspect.getsource(M.DeepSeekV41Gaudi._cp4_buffers)
    assert 'b["moe_acc"] = buf(2 * G * H)' in msrc, "moe_acc is not the bf16 size (G * H bf16 = 2 * G * H B)"
    assert 'b["moe_recv"] = buf(2 * tp * H)' in msrc, "moe_recv is not the bf16 size"
    # THE SLICE STRIDE IS 2 BYTES A VALUE: `sl(name, off, lanes)` defaults to width 4 (f32), so the bf16
    # `moe_recv` needs the explicit width. Since 82c69e8 ONE cp4/add launch covers both slices (offset 0).
    tsrc = inspect.getsource(M.DeepSeekV41Gaudi._cp4_program_template)
    assert 'sl("moe_recv", 0, cfg.hidden_size, 2)' in tsrc, (
        "the cp4/add binding's moe_recv stride is not the bf16 one (2 bytes a value)"
    )
