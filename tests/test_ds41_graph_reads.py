"""Every tensor a step graph READS has a writer in that graph: the static read/write sweep.

This is a REGRESSION GUARD, not a correctness gate. It passes on the code as it stands and its value is
that it fails on a *future* break -- the class it covers is "a graph reads a buffer no node in it writes",
which is one of the shapes a request-contamination defect takes (the read returns whatever the previous
request left). It says nothing about whether the values written are right.

How it works, and why it needs no card and no Synapse library: `Graph` is a thin wrapper over the Synapse
handle calls, so a stub device that returns an integer for every `rg_*` call is enough to build the real
graphs. `Graph.node` is wrapped to record each node's input and output tensor names, which gives every
graph's read set and write set. No compilation happens, no recipe is built, no device is opened.

WHAT THIS SWEEP DOES NOT BUILD, and therefore says nothing about: the dense compressor arm, a hashing
Engram, DSpark (the draft attention/markov/inject graphs), CP4, and media. The fixture pins each of them
off (`test_the_sweep_states_which_arms_it_does_not_build`), so a change that makes one of them active is
visible here rather than silently passing as "covered".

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
for _p in (str(ROOT), str(ROOT / "models/gaudi")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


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


def _fake_model():
    """An instance with only the state `_graphs` and its helpers read, so the REAL `_graphs` runs."""
    from collections import defaultdict

    from resin_models_gaudi.deepseek_v41 import cache as W
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41 import model as M

    class Fake(M.DeepSeekV41Gaudi):
        # the two properties with no setter, taken from the instance dict / a constant
        @property
        def shapes(self):
            return self.__dict__["_shapes"]

        cp4_requested = property(lambda self: False)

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
    m.media = False
    m.stages = 0
    m.d_draft = None
    m.engram = None
    m.block = cfg.dspark_block_size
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


def _config():
    """The published checkpoint's geometry, inline, so this test never skips for want of a checkpoint.

    It is the DeepSeek-V4.1-Flash-1017 config's own numbers; `test_the_fixture_matches_the_checkpoint`
    checks them against the checkpoint when one is present.
    """
    from resin.models.deepseek_v41 import DeepSeekV41Config

    return DeepSeekV41Config(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=512,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        rope_head_dim=64,
        sliding_window=128,
        # 40 backbone layers + the 3 DSpark stages, exactly as the checkpoint carries it
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        index_topk=512,
        index_head_dim=128,
        num_routed_experts=384,
        num_experts_per_token=6,
        moe_intermediate_size=2304,
        hc_mult=4,
        expert_dtype="fp4",
        candidate_source_layer=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(1 << 20, 1 << 20),
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=64,
        dspark_block_size=5,
        dspark_noise_token_id=0,
        dspark_target_layer_ids=(37, 38, 39),
        dspark_markov_rank=256,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        rope_factor=8.0,
        rope_original_max_position=4096,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        index_n_heads=32,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        engram_vocab_size=1 << 20,
        engram_pad_token_id=0,
        engram_compressed_vocab_size=1 << 20,
        num_nextn_predict_layers=3,
        dspark_n_routed_experts=384,
        dspark_num_experts_per_tok=6,
    )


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


def test_the_sweep_states_which_arms_it_does_not_build():
    """The counts above are the ORDINARY path. Five arms build no graphs in this fixture, so the sweep is
    silent about them -- and silence read as coverage is how a guard stops being one. Pin the exclusions,
    so a change that makes an arm active fails here (and says which one) instead of passing universally."""
    from resin_models_gaudi.deepseek_v41 import model as M

    m = _fake_model()
    assert m.stages == 0, "DSpark's draft graphs are not in the sweep"
    assert m.media is False, "the media/image graphs are not in the sweep"
    assert m.cp4_requested is False, "the CP4 round graphs are not in the sweep"
    assert m.engram is None, "the engram-card gather is not in the sweep"
    assert not any(m.dense(s) for s in m.shapes), (
        "the dense compressor arm is not in the sweep"
    )
    assert not any(m.hashed(s) for s in m.shapes), (
        "a hashing Engram's graphs are not in the sweep"
    )
    assert len(m.shapes) == len(M.DECODE_BUCKETS) + len(M.PREFILL_BUCKETS)


def test_the_fixture_matches_the_checkpoint():
    """When the checkpoint is present, the inline fixture above must equal its geometry. Skips only for
    want of a checkpoint -- and says so in the reason rather than passing quietly."""
    import json
    import os

    from resin.models.deepseek_v41 import DeepSeekV41Config

    checkpoint = Path(os.environ.get("DS41_CHECKPOINT", ""))
    path = checkpoint / "config.json"
    if not path.is_file():
        pytest.skip(
            "DS41_CHECKPOINT is not set, so the inline geometry fixture cannot be compared to the "
            "checkpoint's; the two graph guards above still ran"
        )
    real = DeepSeekV41Config.from_hugging_face(json.loads(path.read_text()))
    fixture = _config()
    for name in (
        "num_hidden_layers",
        "compress_ratios",
        "kv_source_layers",
        "index_source_layers",
        "sliding_window",
        "head_dim",
        "index_head_dim",
        "dspark_block_size",
        "num_nextn_predict_layers",
        "vocab_size",
    ):
        assert getattr(fixture, name) == getattr(real, name), (
            f"the graph fixture's {name} is {getattr(fixture, name)!r} but the checkpoint's is "
            f"{getattr(real, name)!r}: the guards above are sweeping a geometry that is not the model's"
        )
