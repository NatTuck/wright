"""Which index-chain arm a layer emits: the candidate arm belongs to the candidate source and after it.

The chain has three arms: the plain one (``ixp``), the candidate arm (``ixc2``: kind ``bmax`` for the candidate
source, which publishes ``cand_list``/``cand_slots``/``cand_thr``; kind ``mask`` for the consumer layers after
it, which mask to those blocks), and the sparse reindex arm (``ixsp``). ``_ix_ops`` used to emit ``ixc2`` for
EVERY index layer, and a layer BEFORE the candidate source (the ratio-2 sources, layers 2/8/14 with the shipped
config: candidate source is layer 20) got the ``bmax`` arm because the arm select's fallback for "not a
consumer" is ``bmax``. Its block maxima are read by nothing -- the source's own ``bmax`` overwrites
``cand_list`` later in the same step -- so those layers paid a second sequential merge chain (6 nodes a tile)
for dead outputs. They now emit no ``ixc2`` at all: the step program's arm select (``_step_program.index``)
falls back to the plain arm for every register state (pinned by
``tests/test_deepseek_v41_step_program.py::test_a_missing_arm_falls_back_to_the_plain_one``), and the plain
arm's listing is the same (the bmax arm's listing is its unmasked score merge).

Host-only: the real ``_ix_ops`` on a stub model, no card, no compile.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "models/gaudi"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from test_ds41_graph_reads import _fake_model  # noqa: E402

from resin_models_gaudi.deepseek_v41 import model as M  # noqa: E402


class _Recipe:
    """A recipe stand-in for ``_op``: no persistent names to bind, one handle."""

    name = "r"
    persistent = ()
    handle = 7
    device = None

    def slot(self, _name):
        return 0


class _Recipes(dict):
    """``self.r``: any key resolves to a stand-in recipe, and the keys asked for are recorded."""

    def __init__(self):
        super().__init__()
        self.keys: list = []

    def __missing__(self, key):
        self.keys.append(key)
        return _Recipe()


class _Tb:
    off = defaultdict(int)


def _model():
    m = _fake_model()
    m.r = _Recipes()
    m.io = defaultdict(int)
    m.w = defaultdict(int)
    m.consts = {}
    m._cp4_dyn = None
    m.table = 0x1000
    m.cp4 = None
    m.tables = defaultdict(_Tb)
    m.ix_rbuf, m.ix_pbuf = [0, 0], [0, 0]
    m.ix_brbuf, m.ix_bpbuf = [0, 0], [0, 0]
    m.ix_bbase = 0
    m.ix_czero = 0
    m.loff = defaultdict(int)
    m.ix_slab = m.ix_tile = 0
    m.ix_cand_bmax = 0x24000
    m.ix_cand_cbase = 0x25000
    m.kc = 16384
    m.kmax = 516096
    m.ix_slab_cols = 128
    m.ix_rec_stride = lambda s: 8
    m.ix_rows = lambda s: 2048
    m.sparse_batch = lambda s: 1
    m.ixc_launches = lambda s: 1
    m.ixsc_batches = lambda s: 1
    m._visb = lambda r: f"ix_visb{r}"
    m.dense = lambda s: False
    m.ix_tp = lambda s: 1
    return m


def _ops(m, layer: int, T: int = 1, rows: bool = False):
    """The layer's index ops. ``rows=False`` forces the TILED CHAIN arm (the bisection arm, IX_ROWS False) so
    the chain's candidate-arm rules stay pinned; the default decode shape now runs the ROWS arm (see
    ``test_the_decode_step_uses_the_rows_arm``)."""
    s = M.Shape(T, False)
    old = M.IX_ROWS
    M.IX_ROWS = rows
    try:
        return m._ix_ops(s, m.cfg.compress_ratios[layer], layer, 0, {"arena": 0}, {}, lambda n: 0)
    finally:
        M.IX_ROWS = old


def test_the_pre_source_layers_emit_no_candidate_arm():
    """The shipped config: candidate source is layer 20; layers 2/8/14 (ratio 2) precede it."""
    m = _model()
    assert m.cfg.candidate_source_layer == 20
    for layer in (2, 8, 14):
        ops = _ops(m, layer)
        assert "ixc2" not in ops, (layer, sorted(ops))
        assert ops["ixp"], "the plain arm is still emitted"
    # the source's own bmax arm and the consumers' mask arm are unchanged
    src = _ops(m, 20)
    assert "ixc2" in src
    cons = _ops(m, 24)
    assert "ixc2" in cons and "ixsp" in cons
    kinds = [k for k in m.r.keys if k[0] == "ixchain"]
    assert ("ixchain", M.Shape(1, False), "bmax", False) in kinds, "the source's bmax recipe is still asked for"
    assert ("ixchain", M.Shape(1, False), "mask", False) in kinds, "the consumer's mask recipe is still asked for"


def test_the_plain_arm_is_the_same_recipe_list_for_pre_source_layers():
    """A pre-source layer's plain arm is the chain's plain launches (one op a group), the same list the arm 0
    of any other layer takes; and the arm-0 take register is `_R_IX[ratio]` (the counts.ix groups)."""
    m = _model()
    pre = _ops(m, 2)
    assert len(pre["ixp"]) == m.ix_chain_recipes(2)
    assert all(op.recipe.handle == 7 for op in pre["ixp"])


def test_the_consumer_keeps_the_sparse_arm_only_after_the_source():
    m = _model()
    assert "ixsp" not in _ops(m, 2)
    assert "ixsp" not in _ops(m, 20)
    assert "ixsp" in _ops(m, 24)


def test_the_decode_step_uses_the_rows_arm():
    """Decode: the SOURCE layers (before and including the candidate source) run the rows arm -- every key
    tile scored once into the (kvis, T) slab, ONE selection per layer (the plain one-pass selection below the
    fill's pfsel gate, the radix threshold above it), no running set and no per-tile merge chain. The
    candidate source also publishes cand_list/cand_slots from the slab (`ixcand`) for the user layers.

    The USER layers (after the candidate source) keep the chain's sparse candidate arm at decode: it scores
    only the candidate source's top-candidate_topk_blocks blocks of 8 (16384 keys) instead of every key.
    The prefilter stays prefill-only: its 576-block superset proof covers keys strictly above the cut, and a
    decode slab can have many equal scores at the cut. Decode's second arm is the RADIX selection
    (`ixr_selr`, the same 512th-largest threshold across all cores) -- never the prefilter.
    """
    m = _model()
    for layer in (2, 20):
        ops = _ops(m, layer, rows=True)
        assert "ixc2" not in ops and "ixsp" not in ops, (layer, sorted(ops))
        assert ops["ixpf"] is not None, (layer, "decode's second selection arm is the radix threshold")
        assert ops["ixdense"] == [], (layer, "the dense arm is prefill-only")
        assert len(ops["ixchunks"]) == 1, (layer, "one column chunk at T=1")
        scores, sel, pf = ops["ixchunks"][0]
        assert scores == ops["ixp"] and pf is ops["ixpf"]
        assert len(scores) == m.ix_chain_recipes(m.cfg.compress_ratios[layer])
        assert sel is ops["ixsel"]
        ratio = m.cfg.compress_ratios[layer]
        assert ("ixr_selr", M.Shape(1, False), ratio) in m.r.keys, m.r.keys
        assert ("ixr_selpf", M.Shape(1, False), ratio) not in m.r.keys, m.r.keys
        if layer == 20:  # the candidate source publishes the candidate block list from the slab
            assert len(ops["ixcand"]) == 1, ops["ixcand"]
            assert ("ixr_cand", M.Shape(1, False), ratio) in m.r.keys, m.r.keys
        else:
            assert ops["ixcand"] == [], layer
    # the user layers keep the sparse candidate arm
    for layer in (24, 32, 36):
        ops = _ops(m, layer, rows=True)
        assert "ixchunks" not in ops, (layer, sorted(ops))
        assert "ixc2" in ops and "ixsp" in ops, (layer, sorted(ops))
        assert ops["ixp"], layer
