"""The draft policy's span starts AFTER the previous step is settled, not at the top of the call.

WHY. `decide` runs at the top of a runner call, before `harvest`/`settle` settle the previous step, and
`step_started` was set there. So every span `measured_step` recorded carried the PREVIOUS step's device wait as
well as its own -- the same wait counted twice. Measured at 16k bs1 on `a1799e4`: plain spans 21.45 ms against
12.9 ms steps, verify spans 54.11 against 27.6, i.e. a verify/plain ratio of 2.52 where the steps were 2.14. The
ratio is the comparison that decides whether to draft, so the double count suppressed drafting. `start_step` now
sets the span after the last harvest/settle of the previous step, in every path that runs a decode step.

WHY A SOURCE GATE, AND WHAT IT IS NOT. A timing test needs a card: the executor needs a device, a compiled step
program and a plan, so nothing hardware-free can read `measured_step`'s span. This pins the ORDER instead, which
is the property that was wrong, and it is a STRUCTURAL pin -- it cannot see a wrong clock, only a wrong order. The
timing half is a boot: the run's `DRAFTTIMES` should show `verify:1` near its own steps (about 28-31 ms, not
54) and a ratio near 2.1.
"""

from __future__ import annotations

import re
from pathlib import Path

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "crates"
    / "resin-py"
    / "src"
    / "gaudi_ds41.rs"
)


def _body(source: str, name: str) -> str:
    """The text of `fn name(` up to the next method at the same indent (4 spaces)."""
    start = source.index(f"    fn {name}(")
    end = source.find("\n    fn ", start + 1)
    assert end > start, f"{name} runs to the end of the impl"
    return source[start:end]


def _sites(body: str) -> list[int]:
    return [m.start() for m in re.finditer(r"\bstart_step\(", body)]


def test_decide_does_not_start_the_span():
    """`decide` runs before the previous step is settled, so it may clear the span but never start it."""
    decide = _body(SOURCE.read_text(), "decide")
    assert "step_started = None" in decide, (
        "decide must clear the span for a step that does not measure"
    )
    assert "step_started = Some(" not in decide, (
        "decide starts the span again: it runs before `harvest`, so the span would carry the previous step's "
        "device wait as well as its own -- the double count this gate exists for"
    )


def test_start_step_is_the_only_place_the_span_starts():
    start_step = _body(SOURCE.read_text(), "start_step")
    assert "step_started = Some((Instant::now()" in start_step
    assert "plan.phase != BatchPhase::Decode" in start_step, (
        "a prefill has no step span to measure"
    )


def test_every_path_that_runs_a_decode_step_starts_after_the_settle():
    """Four paths run a decode step: `forward_native` (the synchronous one), `forward_call`'s speculative branch,
    and both branches of `enqueue_call`. In each, the start comes after a harvest/settle and BEFORE the step's own
    submission -- a start after the submission would miss the host work that belongs to the step."""
    source = SOURCE.read_text()
    for name in ("forward_native", "forward_call", "enqueue_call"):
        body = _body(source, name)
        sites = _sites(body)
        assert sites, f"{name} runs a decode step and never starts a span"
        for at in sites:
            before = body[:at]
            settle = max(before.rfind("harvest("), before.rfind("settle("))
            assert settle >= 0, (
                f"{name}: a span starts with no harvest/settle behind it"
            )
            after = body[at:]
            submit = min(
                (
                    i
                    for i in (
                        after.find("speculate("),
                        after.find("decode_pass("),
                        after.find("params("),
                        # the host-Engram split submits the plain path through decode_head (4ca6702)
                        after.find("decode_head("),
                    )
                    if i >= 0
                ),
                default=-1,
            )
            assert submit >= 0, (
                f"{name}: a span starts and the step it measures never submits"
            )
            # nothing may settle the previous step between the start and this step's submission
            between = after[:submit]
            assert "harvest(" not in between and "settle(" not in between, (
                f"{name}: the span starts before a harvest/settle, so it would carry the previous step's wait"
            )


def test_enqueue_starts_the_span_in_both_branches():
    """The speculative branch and the plain asynchronous branch are separate code paths, and a fix to one is not
    a fix to the other: a drafting run takes the first and the plain steps between probes take the second."""
    body = _body(SOURCE.read_text(), "enqueue_call")
    assert len(_sites(body)) == 2, (
        "enqueue_call has a speculative branch and a plain one, and both must start"
    )
