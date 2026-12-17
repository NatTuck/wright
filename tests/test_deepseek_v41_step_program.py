"""DeepSeek-V4.1's decode step as one native program (``_decode_program``, a ``resin._resin.GaudiProgram``) makes
the same launches, with the same bindings, and the same collectives in the same order as the Python launch loop
(``_run_layer``), for every count a decode step's fill can give. Both run on a model object with fake recipes and
a recording runtime library, no card."""

from __future__ import annotations

import ctypes
import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import resin._resin as native
from tests.test_gaudi_step_program import (
    COLLECTIVES,
    assert_no_call_between_a_collective_and_the_next_launch,
)

pytestmark = pytest.mark.skipif(
    not hasattr(native, "GaudiProgram"), reason="resin built without the gaudi feature"
)


class Library:
    """The runtime library's launch and bind calls, recorded as the program's calls are."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[int]]] = []
        self.binds: list[int] = []

    def rg_bind_slots(self, recipe: int, slots: int, addresses: int, n: int) -> int:
        s = (ctypes.c_int32 * n).from_address(slots) if n else []
        a = (ctypes.c_uint64 * n).from_address(addresses) if n else []
        self.binds = [value for pair in zip(list(s), list(a)) for value in pair]
        return 0

    def rg_launch(self, recipe: int) -> int:
        self.calls.append(("launch", [recipe, *self.binds]))
        return 0


class Device:
    def __init__(self) -> None:
        self.lib = Library()

    def allreduce(self, address: int, count: int, *, bf16: bool = False) -> None:
        self.lib.calls.append(("allreduce", [address, count, int(bf16)]))

    def allgather(
        self, send: int, recv: int, count: int, *, bf16: bool = False
    ) -> None:
        self.lib.calls.append(("allgather", [send, recv, count, int(bf16)]))

    def copy(self, dst: int, src: int, bytes: int) -> None:
        self.lib.calls.append(("copy", [dst, src, bytes]))

    def check(self, status: int, what: str) -> None:
        assert status >= 0, what


def model(nranks: int):
    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.glm5_3_flash.model import _Op

    device = Device()
    handles = itertools.count(1)
    addresses = itertools.count(0x1000, 0x100)

    def op(*names: str):
        """a launch of its own recipe with one binding per name, at distinct addresses"""
        slots = {name: i for i, name in enumerate(names)}
        recipe: Any = SimpleNamespace(
            handle=next(handles), slot=slots.__getitem__, device=device, name="r"
        )
        return _Op(recipe, {name: next(addresses) for name in names})

    def ops(n: int) -> list:
        return [op("q", "k") for _ in range(n)]

    from ds41_reference import ReferenceModel

    m: Any = object.__new__(ReferenceModel)  # with the fields a decode program reads
    m.device, m.nranks = device, nranks
    # layer 0 has no index; 1 and 3 are ratio 1, 2 and 4 ratio 2; the selections differ per layer
    m.cfg = SimpleNamespace(compress_ratios=[0, 1, 2, 1, 2])
    m.d = SimpleNamespace(
        hidden=16, vocab=64, ranks=nranks, gathered=lambda T: nranks > 1 and T <= 4
    )
    m.logits, m.logits_all = 0x80_0000, 0x90_0000
    m.pbuf, m.pall = [0x10_0000, 0x20_0000], [0x30_0000, 0x40_0000]
    m.io = {"eg_emb": 0x50_0000, "eg_kv": 0x60_0000, "eg_kv_all": 0x70_0000}
    m._native_programs, m._registers = {}, np.zeros(M._REGISTERS, np.uint64)
    m._test_op = op  # the fixture's op factory, for tests that build a layer of their own
    # RESIN_DS41_CP4_DEBUG's per-layer capture: None is the production value (the flag unset), and
    # `DeepSeekV41Gaudi.__init__` sets exactly this. The reader is the PROGRAM BUILDER under test,
    # `DeepSeekV41Gaudi._step_program` (the buffers it allocates at `model.py:5496`, the capture calls it makes at
    # 5686, 5719, 5811, 5821 and 5833) and `_pf_capture` (`model.py:5060`) -- NOT `Reference._run_layer`, which an
    # earlier version of this comment named: `tests/ds41_reference.py` contains no `_pfcap` at all. The distinction
    # is the test's whole shape: the program builder is what this gate exercises, and the reference launch loop
    # (`_step_launches` -> `_run_layer`) is the arm it is compared against.
    # It was MISSING here from `3263239` (the commit that introduced it) until 2026-12-13, and the omission
    # failed all seven tests in this file with `AttributeError: 'ReferenceModel' object has no attribute
    # '_pfcap'` -- a gate that was red for two days and nobody ran. Any field the program builder reads belongs in
    # this list; the list is the fixture's whole contract.
    # THE FLAG-SET PATH IS UNCOMPARABLE BY THIS GATE, not merely uncovered. The comparison here is the program
    # against the reference launch loop, and that loop has no capture arm, so a fixture with `_pfcap` set would
    # make the program emit `("copy", ...)` calls the reference never emits and the test would fail BY
    # CONSTRUCTION -- a "second arm" cannot exist in this file. The capture's own node emission is pinned
    # byte-exactly instead by `tests/test_gaudi_step_program.py`:
    # `test_the_prefill_per_layer_capture_adds_no_call_when_its_flag_is_unset` (no call when unset; the exact two
    # copies when set) and `test_the_per_layer_capture_slots_tile_its_buffer` (every layer's slot, and the last
    # one inside `pfcap_bytes`).
    m._pfcap = None

    def layer(
        ix: int = 0,
        ixc: int = 0,
        rows: bool = False,
        engram: bool = False,
        out: bool = True,
        dense: bool = False,
    ):
        layer = {
            "attn": op("x"),
            "ffn": op("x", "y"),
            "p_attn": m.pbuf[0],
            "p_ffn": m.pbuf[1],
        }
        if engram:
            layer |= {"eg_gather": op("e"), "eg": op("e", "f"), "eg_gate": op("g")}
        if out:
            layer["out"] = op("o")
        if dense:  # a prefill step's dense attention and output
            layer["attn_dense"] = op("x", "d")
            if out:
                layer["out_dense"] = op("o", "d")
        if ix:  # the tiled chain: each group's score launches, its block maxima or mask, then its merge
            layer["ixp"] = ops(ix)
            layer["ixc2"] = ops(ix + 1)
            layer["ixc_tail"] = [op("s")]
            if rows:
                # the rows arm's lists: ONE selection, the plain one-pass (`ixsel`) or the candidate-pruned one
                # (`ixpf`), picked by `Counts::pfsel` (`_R_PFSEL`), and the dense index launches (`ixdense`),
                # picked by `Counts::dense` (`_R_DENSE`). Distinct recipes, so the flag has to be read for the
                # calls to match.
                # one launch each (`_step_program.index` launches `ixsel` and `ixpf` singly); `ixdense` is a list
                layer["ixsel"] = op("sel", "plain")
                layer["ixpf"] = op("sel", "pf")
                layer["ixdense"] = [op("x", "d")]
        if ixc:  # the sparse reindex path
            layer["ixsp"] = ops(ixc)
            layer["ixsp_tail"] = [op("s")]
        return layer

    prog = SimpleNamespace(
        layers=[
            layer(engram=True),
            layer(ix=3, ixc=2, dense=True),
            layer(ix=2, rows=True, out=False, dense=True),
            layer(ix=3, rows=True),
            layer(ix=2, ixc=2),
        ],
        inject=op("i", "j"),
        embed=op("tok", "emb"),
        # a text step's program: the model's own default (`DeepSeekV41Gaudi.embed_img`), no image embed graph
        embed_img=None,
        head=op("x", "logits"),
        head_sel=op("x", "logits", "cols"),
        ixg=[],
    )
    m.n_layers = len(prog.layers)
    return M, m, prog


def legacy(m, prog, s, counts: dict, logits=None):
    calls = m.device.lib.calls
    calls.clear()
    try:
        m._step_launches(prog, s, counts, logits)
    except KeyError:  # a selection the layer does not have
        return None
    return list(calls)


FLAGS = (
    "sparse",
    "cand",
    ("pfsel", 1),
    ("pfsel", 2),
    ("pf", 1),
    ("pf", 2),
    ("dense", 1),
    ("dense", 2),
)
LAUNCHES = list(
    itertools.product(range(3), range(4), range(3))
)  # ixc, and the index launches per ratio


def steps():
    """every combination of the step's flags, each with other launch counts and logits"""
    for i, flags in enumerate(itertools.product((False, True), repeat=len(FLAGS))):
        ixc, ix1, ix2 = LAUNCHES[i % len(LAUNCHES)]
        yield (
            {**dict(zip(FLAGS, flags)), "ixc": ixc, 1: ix1, 2: ix2},
            (None, "all", 3)[i % 3],
        )


def registers(M, m, counts, logits) -> list[int]:
    r = m._step_registers(counts)
    r[M._R_COLUMN] = 3 if m._one_column(logits) else 0
    return r.tolist()


@pytest.mark.parametrize("nranks", [1, 2])
@pytest.mark.parametrize("T", [1, 16])
def test_the_step_program_makes_the_launch_loops_calls(nranks: int, T: int):
    M, m, prog = model(nranks)
    s = M.Shape(T, T > 1)
    program = m._step_program(s, prog)
    assert m._step_program(s, prog) is program
    compared = failed = 0
    saw_collective = False
    for counts, logits in steps():
        expected = legacy(m, prog, s, counts, logits)
        got = m._sections(0, m.n_layers, logits, s.prefill)
        if expected is None:
            with pytest.raises(RuntimeError, match="no arm"):
                program.calls(registers(M, m, counts, logits), got)
            failed += 1
        else:
            assert program.calls(registers(M, m, counts, logits), got) == expected, (
                counts,
                logits,
            )
            # The contract as a property, not just a sequence: nothing sits between a collective and the
            # next launch (the gate that used to is gone), across every arm of every select.
            calls = program.calls(registers(M, m, counts, logits), got)
            assert_no_call_between_a_collective_and_the_next_launch(calls)
            saw_collective |= any(k in COLLECTIVES for k, _ in calls)
        compared += 1
    assert compared == 2 ** len(FLAGS)
    assert saw_collective == (nranks > 1), (
        "the multi-rank fixture must exercise a collective; the one-rank fixture must not"
    )
    # `_R_PFSEL` picks between a layer's plain and its prefiltered selection, and the plain one is the
    # fallback, so every combination of the flags runs
    assert failed == 0


def test_the_sections_are_the_parts_of_a_step():
    M, m, prog = model(2)
    program = m._step_program(M.Shape(1, False), prog)
    names = program.sections
    n = m.n_layers
    assert [names[i] for i in m._sections(0, n, "all")] == [
        "embed",
        *(f"layer {i}" for i in range(n)),
        "inject",
        "head",
    ]
    assert [names[i] for i in m._sections(0, n, 3)][-1] == "head"
    assert [names[i] for i in m._sections(0, 2, None)] == [
        "embed",
        "layer 0",
        "layer 1",
    ]
    assert [names[i] for i in m._sections(2, n, None)] == [
        *(f"layer {i}" for i in range(2, n)),
        "inject",
    ]


def test_the_rows_arm_launches_each_chunks_scores_once():
    """The rows arm's chunk loop is the ONLY score launch path.

    Its `ixp` is every chunk's scores flattened, and its arms are vacuous: `ixc2`/`ixsp` are absent so the
    tiled chain's select/arms block would launch `ixp` (truncated by `_R_IX`) as arm 0, and the chunk loop then
    launches each chunk's scores again -- on a decode step (one column chunk) that is the WHOLE score list
    twice. The rows arm now takes the chunk branch before the select, so each chunk's scores run once (a take
    group over the visible-group register) followed by that chunk's selection.
    """
    M, m, prog = model(1)
    s = M.Shape(1, False)
    op = m._test_op
    chunks = [
        ([op("x", f"c{c}s0"), op("x", f"c{c}s1")], op("x", f"c{c}sel"), None)
        for c in range(2)
    ]
    prog.layers[1] = {
        "attn": op("x"),
        "ffn": op("x", "y"),
        "p_attn": m.pbuf[0],
        "p_ffn": m.pbuf[1],
        "out": op("o"),
        "ixp": [o for c in chunks for o in c[0]],
        "ixsel": chunks[-1][1],
        "ixpf": None,
        "ixdense": [],
        "ixchunks": chunks,
    }
    program = m._step_program(s, prog)
    counts = {flag: False for flag in FLAGS} | {1: 1, 2: 1}
    calls = program.calls(registers(M, m, counts, None), m._sections(0, m.n_layers, None))
    handles = [o.recipe.handle for c in chunks for o in c[0]] + [
        c[1].recipe.handle for c in chunks
    ]
    ours = set(handles)
    launched = [c[1][0] for c in calls if c[0] == "launch" and c[1][0] in ours]
    # each chunk's first score (take 1 of 2) then its selection: no score handle appears twice, and the
    # second score of each chunk (past the take) never runs
    assert launched == [
        chunks[0][0][0].recipe.handle,
        chunks[0][1].recipe.handle,
        chunks[1][0][0].recipe.handle,
        chunks[1][1].recipe.handle,
    ], (launched, handles)


def test_the_selection_and_dense_flags_are_read():
    """`_R_PFSEL` and `_R_DENSE` are reached, not inert: the fixture's `ixsel`/`ixpf` are different recipes, so the
    same counts with the flag clear and set must make different calls, each of them the launch loop's; and the
    dense index launches must appear with one value of `dense` and not the other. Before the fixture emitted
    `ixsel`/`ixpf`/`ixdense`, both sides ignored the flags and this fails -- which is what makes the comparison in
    `test_the_step_program_makes_the_launch_loops_calls` coverage rather than decoration."""
    M, m, prog = model(1)
    s = M.Shape(1, False)
    program = m._step_program(s, prog)
    base = {flag: False for flag in FLAGS} | {1: 1, 2: 1}

    def calls(flags: dict) -> list:
        counts = {**base, **flags}
        got = program.calls(registers(M, m, counts, None), m._sections(0, m.n_layers, None))
        assert got == legacy(m, prog, s, counts)
        return got

    plain = calls({("pfsel", 1): False, ("pfsel", 2): False})
    pf = calls({("pfsel", 1): True, ("pfsel", 2): True})
    assert plain != pf, "the selection lists must differ, or `pfsel` is inert"
    dense = calls({("dense", 1): True, ("dense", 2): True})
    assert dense != plain, "the dense index launches must be reached, or `ixdense` is inert"


def test_a_missing_arm_falls_back_to_the_plain_one():
    """b698b9d: the rows arm emits ONLY `ixp`/`ixpf`, so a step whose fill sets `cand` (above 16384 visible
    keys) has no candidate arm to take. The program falls back to arm 0, the plain one -- that is what makes
    the rows score run whatever the fill's flags say -- while the launch loop below still raises KeyError for
    the arm that is not there, so the program must equal the loop's calls with the flag off."""
    M, m, prog = model(2)
    for layer in prog.layers:  # a candidate step then has no selection to take
        layer.pop("ixc2", None)
    s = M.Shape(1, False)
    program = m._step_program(s, prog)
    counts = {flag: False for flag in FLAGS} | {
        "sparse": False,
        "cand": True,
        "ixc": 1,
        1: 1,
        2: 1,
    }
    # the launch loop has no fallback: the arm it is asked for is not in the layer
    assert legacy(m, prog, s, counts) is None
    # the program takes the plain arm, which is what the loop runs with the flag off
    plain = {**counts, "cand": False}
    assert (
        program.calls(registers(M, m, counts, None), m._sections(0, m.n_layers, None))
        == legacy(m, prog, s, plain)
    )
    # the sparse flag with no `ixsp` resolves to the plain arm on both sides
    sparse = {**plain, "sparse": True}
    assert (
        program.calls(registers(M, m, sparse, None), m._sections(0, m.n_layers, None))
        == legacy(m, prog, s, sparse)
    )


@pytest.mark.parametrize("nranks", [1, 2])
def test_the_draft_program_makes_the_draft_loops_calls(nranks: int):
    M, m, prog = model(nranks)
    from resin_models_gaudi.glm5_3_flash.model import _Op

    handles = itertools.count(900)

    def op(*names: str):
        slots = {name: i for i, name in enumerate(names)}
        recipe: Any = SimpleNamespace(
            handle=next(handles), slot=slots.__getitem__, device=m.device, name="d"
        )
        return _Op(recipe, {name: 0xF000 + i for i, name in enumerate(names)})

    m._draft_natives = {}
    draft = {
        "embed": op("tok"),
        "stages": [
            {
                "attn": op("a"),
                "ffn": op("f", "g"),
                "p_attn": m.pbuf[0],
                "p_ffn": m.pbuf[1],
            }
            for _ in range(2)
        ],
        "head": op("x", "logits"),
        "markov": {1: op("m1"), 2: op("m1", "m2")},
    }
    s = M.Shape(4, False)
    program = m._draft_native(s, draft)
    for B in (1, 2):
        m.device.lib.calls.clear()
        m._draft_launches(draft, s, B)
        assert program.calls([B], [0]) == m.device.lib.calls, B
    for B in (0, 3):  # no Markov launch for these
        with pytest.raises(RuntimeError):
            program.calls([B], [0])
