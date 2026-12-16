"""The host order of a DSpark speculative step (`Ds41Executor::speculate`), pinned as source order, plus the
draft submit's recorded stream calls.

WHY A SOURCE GATE. `speculate` is reached only through a real `Ds41Executor`: its `GaudiGlue` is the loaded
Gaudi runtime library (`Glue::open` is `dlopen(RTLD_NOLOAD)`), its programs are compiled recipes and its
device work is real. A fake-stream execution of `speculate` is therefore not reachable without a card, so the
ORDER is pinned here the same way `test_ds41_span_start.py` and `test_draft_decision_read_point.py` pin
theirs, and the stream-call half -- the draft submit's own sequence -- is recorded through the real
`GaudiProgram.sequence_calls` (`step::Recorder`) on a fake model.

THE ORDER, AND WHY IT IS THIS ONE. A bs1 verify cycle measured 29.65 ms wall for 6.3 ms of device work:
`output_wait` 17.6 ms of a 27.6 ms verify call, which is the settle's wait for the previous verify pass's
samples plus the draft D2H. The draft's anchors come from the previous verification's samples (so the draft
cannot be submitted before `settle`), and its Engram `before` must follow the settle too (whose `seen`
commits the accepted drafts the next window hashes). What CAN move is the verify step's position tables:
they depend on nothing the draft produces, so they are filled and their host copy taken BEFORE the draft is
submitted -- the draft's 0.6 ms of device work then overlaps that fill and the verify upload, and the draft
D2H lands on a device that has been busy longer. The per-row `blocks`/`before` work is batched under one
context borrow, and a fresh plan's (`Previous::None`) rows run BEFORE the harvest so the host scan overlaps
whatever wait it does (its anchors come from the plan; the harvest settles an unrelated completion). A plain
continuation's rows follow its completion's result and a verification's follow its settle.

RED on c01edf0: `fill_with` for the verify positions ran after the draft submit, there was no `draft_wait`
counter, and the per-row loop was inside `speculate`.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import resin._resin as native

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "crates" / "resin-py" / "src" / "gaudi_ds41.rs"
EXEC = ROOT / "crates" / "resin-py" / "src" / "gaudi_exec.rs"

pytestmark = pytest.mark.skipif(
    not hasattr(native, "GaudiProgram"), reason="resin built without the gaudi feature"
)


def _fn(source: str, name: str) -> str:
    """The text of `fn name(` up to the next method at the same indent (4 spaces)."""
    match = re.search(rf"^    fn {name}\b", source, re.M)
    assert match, f"no fn {name}"
    start = match.start()
    end = source.find("\n    fn ", start + 1)
    assert end > start, f"{name} runs to the end of the impl"
    return source[start:end]


def test_the_verify_tables_are_filled_before_the_draft_is_submitted():
    """The verify step's position tables depend on nothing the draft produces: fill them and take their host
    copy before the draft submit, so the draft's device work overlaps them. The draft's tokens and the verify
    pass still follow the draft D2H (the verify `tok` table needs the drafts)."""
    body = _fn(RUST.read_text(), "speculate")
    order = {
        "verify bucket": body.index("let tv = self.bucket(b * width, false)?;"),
        "verify host copy": body.index("let k2 = self.take_image_in(py, true)?;"),
        "verify positions fill": body.index(
            "let counts = self.fill_with(py, k2, (tv, false), &verify, &positions, None, false, false, None)?;"
        ),
        "draft bucket": body.index("let td = self.bucket(b * block, false)?;"),
        "draft host copy": body.index("let k = self.take_image_in(py, true)?;"),
        "draft fill": body.index("ds41::fill_draft("),
        "draft submit": body.index('self.submit(py, &steps, "draft")?;'),
        "draft wait": body.index('"draft block"'),
        "verify tokens": body.index("ds41::fill_tokens("),
        "verify submit": body.index(
            'self.pass(py, k2, &pass, 0, &[], &[], "verify")?;'
        ),
        "verify sample": body.index('self.submit(py, &steps, "verify sample")?;'),
    }
    ordered = sorted(order, key=order.get)
    assert ordered == [
        "verify bucket",
        "verify host copy",
        "verify positions fill",
        "draft bucket",
        "draft host copy",
        "draft fill",
        "draft submit",
        "draft wait",
        "verify tokens",
        "verify submit",
        "verify sample",
    ], ordered
    # the draft submit's own steps: the table upload, the draft program, the drafts' download
    steps = body[
        body.index("let steps = [", order["draft fill"]) : order["draft submit"]
    ]
    assert "self.io((td, false), IO_UPLOAD)?" in steps
    assert "(program, 0)," in steps
    assert "self.io((td, false), IO_DRAFT_OUT)?" in steps
    # the rows come from the caller (`speculate_rows`), not from a per-row loop in here
    assert "let (drafting, verify) = rows;" in body
    assert "self.blocks(" not in body and "self.before(" not in body


def test_the_draft_wait_has_its_own_counter_and_the_stage_wait_stays_output_wait():
    """`output_wait` used to lump the settle's sample drain with the draft cycle's waits, so a 17.6 ms
    `output_wait` could not say which drain it was. `wait_stage` stays in `output_wait`; the draft cycle's
    waits (the two table-image waits and the draft block's D2H) go to the new `draft_wait`."""
    source = RUST.read_text()
    stage = _fn(source, "wait_stage")
    assert "self.timings.output_wait += since(start);" in stage, (
        "the sample/stage drain must stay in output_wait: it is the drain the split is measured against"
    )
    speculate = _fn(source, "speculate")
    wait = speculate[
        speculate.index('"draft block"') : speculate.index("// (block, rows)")
    ]
    assert "self.timings.draft_wait += since(start)" in wait, (
        "the draft D2H wait must be counted in draft_wait, not output_wait"
    )
    take = _fn(source, "take_image_in")
    assert "if draft {" in take and "self.timings.draft_wait += waited;" in take
    assert "self.timings.image_wait += waited;" in take
    # the struct, the getter (draft_wait appended last, so the TIMINGS line keeps its key order) and host_delta
    assert "pub(crate) draft_wait: u64," in EXEC.read_text()
    getter = _fn(source, "timings")
    keys = re.findall(r'\("(\w+)", t\.\w+\)', getter)
    assert keys == [
        "fill",
        "submit",
        "image_wait",
        "output_wait",
        "gate",
        "announce",
        "draft_wait",
    ], keys
    delta = _fn(source, "host_delta")
    assert '("draft_wait", now.draft_wait.saturating_sub(prev.draft_wait))' in delta


def test_the_per_row_work_is_batched_and_only_a_fresh_step_builds_it_before_the_harvest():
    """The bs4 rows are independent: one pass computes every row's blocks, one context borrow runs every
    row's `before`, then both `StepRows` pushes. Only a fresh plan's rows run before the harvest (its anchors
    come from the plan; `harvest(0)` there settles an unrelated completion). A plain continuation's rows
    follow its completion's samples/result (a completion that fails `check_sampled` or whose rows were
    released must fail before this step's `before` inserts its window record), and a verify continuation's
    must follow its settle (whose `seen` commits the accepted drafts the next Engram window hashes)."""
    source = RUST.read_text()
    rows = _fn(source, "speculate_rows")
    assert (
        rows.index("self.blocks(plan, r)")
        < rows.index("self.befores(")
        < rows.index("rows.push(")
    ), "one pass: every row's blocks, then the batched `before`, then the pushes"
    befores = _fn(source, "befores")
    assert befores.count("self.context.borrow_mut(py)") == 1, (
        "the context is borrowed once for all rows, not once per row"
    )
    assert befores.index("self.context.borrow_mut(py)") < befores.index("for "), (
        "the borrow sits outside the row loop"
    )
    enqueue = _fn(source, "enqueue_call")
    early = enqueue.index("let early_rows")
    harvest = enqueue.index("this.harvest(py, 0)?;", early)
    assert early < harvest, "a fresh step's rows run before the harvest"
    early_match = enqueue[enqueue.index("let early_starts") : early]
    assert "Previous::None => Some(" in early_match, (
        "the fresh-step (None) arm must be the one that builds rows early"
    )
    assert "Previous::Plain(_, _) | Previous::Verify(_) => None" in early_match, (
        "only Previous::None may build its rows before the harvest"
    )
    assert early_match.count("=> Some") == 1, (
        "only Previous::None may build its rows before the harvest"
    )
    plain_arm = enqueue.index("Previous::Plain(positions, completion) =>", harvest)
    result = enqueue.index("Ds41Completion::result", plain_arm)
    plain_rows = enqueue.index(
        "this.speculate_rows(py, p, &positions, width)?", plain_arm
    )
    assert harvest < plain_arm < result < plain_rows, (
        "a plain continuation's rows must follow its completion's result (post-harvest)"
    )
    verify_arm = enqueue.index("Previous::Verify(verification) =>")
    settle = enqueue.index("Ds41Verification::settle", verify_arm)
    rows_after = enqueue.index(
        "this.speculate_rows(py, p, &done.positions, width)?", verify_arm
    )
    assert harvest < verify_arm and settle < rows_after, (
        "a verify continuation's `before` must follow its settle"
    )
    forward = _fn(source, "forward_call")
    assert "let rows = this.speculate_rows(" in forward
    for caller in (forward, enqueue):
        assert (
            "speculate(py, &slf.clone().unbind(), p, starts, anchors, rows)" in caller
        )


def _draft_model():
    from test_deepseek_v41_step_program import model

    from resin_models_gaudi.glm5_3_flash.model import _Op

    M, m, prog = model(1)
    handles = itertools.count(900)

    def op(*names: str):
        slots = {name: i for i, name in enumerate(names)}
        recipe = SimpleNamespace(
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
    return M, m, prog, draft


def test_the_draft_submit_records_its_embed_launch_first_and_its_download_last():
    """The draft submit's stream calls, recorded by `GaudiProgram.sequence_calls` (the real `step::Recorder`):
    the table upload, then the draft program's embed launch, ..., its Markov launch, then the drafts'
    download and the event record. The verify step's own first launch is its embed."""
    M, m, prog, draft = _draft_model()
    s = M.Shape(4, False)
    draft_program = m._draft_native(s, draft)
    upload = native.GaudiProgram(1)
    upload.section("upload")
    upload.upload(0x1_0000, 0x2_0000, 0x100)
    upload.finish()
    out = native.GaudiProgram(1)
    out.section("draft_out")
    out.download(0x3_0000, 0x4_0000, 0x100)
    out.record(7)
    out.finish()
    calls = native.GaudiProgram.sequence_calls(
        [(upload, "upload"), (draft_program, "draft"), (out, "draft_out")], [1]
    )
    kinds = [c[0] for c in calls]
    assert kinds[0] == "upload"
    launches = [c for c in calls if c[0] == "launch"]
    assert launches, "the draft program made no launch"
    assert launches[0][1][0] == draft["embed"].recipe.handle, (
        "the draft submit's first launch must be the draft's embed"
    )
    assert launches[-1][1][0] == draft["markov"][1].recipe.handle
    download = kinds.index("download")
    assert kinds.index("launch") < download, (
        "the drafts are downloaded after the draft launches"
    )
    assert kinds[download + 1] == "record", (
        "the draft event is recorded after the download"
    )

    # the verify step's first launch is its own embed
    verify = m._step_program(M.Shape(4, False), prog)
    got = verify.calls([0] * M._REGISTERS, m._sections(0, m.n_layers, None, False))
    verify_launches = [c for c in got if c[0] == "launch"]
    assert verify_launches[0][1][0] == prog.embed.recipe.handle
