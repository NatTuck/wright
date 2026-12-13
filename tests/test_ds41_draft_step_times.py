"""The draft policy's measured step times, exposed to Python: one boot answers "what does a verify step cost".

Why this file exists. `DraftChoice` measures every decode step it decides (``measured_step``) into
``StepTimes``, keyed ``(kind, bucket)``, and ``DraftChoice::rates`` compares exactly those numbers when it
decides whether a step drafts. Before this accessor the only reader was the policy itself, so a run could
say "drafting is on and it costs 2x" without saying what the verify step cost or what the plain step of
the same columns cost -- and the two are the whole question: a verify step of ``rows`` rows runs
``rows * (draft_tokens + 1)`` COLUMNS, so a ``verify`` bucket is not comparable to the ``plain`` bucket of
the same rows.

What is pinned here is the surface, not a number (a number needs cards):

* it is a property, so a boot reads it without running a step and without a call to get wrong;
* its docstring says what it is (the policy's own view, not a benchmark) and reports the SAMPLE COUNT
  beside each average, because a median over 2 samples and one over 2,000 are not the same number and
  this project has quoted one as the other before;
* the stub declares the same property with the same type, so the two cannot drift apart silently.
"""

from __future__ import annotations

import inspect
import types
from pathlib import Path

import resin._resin as native

ROOT = Path(__file__).resolve().parents[1]
STUB = ROOT / "resin" / "_resin.pyi"
SIGNATURE = "def draft_step_times(self, /) -> dict[tuple[str, int], tuple[float, int]]:"
# The three things the docstring must say, as phrases rather than a paragraph (the stub's wrapping is not
# the runtime's, and neither should have to be edited to keep the other's line breaks).
PHRASES = (
    "(kind, bucket) -> (ms, samples)",
    "NOT a benchmark",
    "the steps that counted",
)


def test_the_accessor_is_a_property_with_its_sample_counts_documented():
    attribute = inspect.getattr_static(native.Ds41Executor, "draft_step_times")
    assert isinstance(attribute, types.GetSetDescriptorType), (
        "draft_step_times must be a property, not a method: a boot reads it without a step to run"
    )
    doc = native.Ds41Executor.draft_step_times.__doc__ or ""
    for phrase in PHRASES:
        assert phrase in doc, (
            f"{phrase!r} is missing from the runtime docstring: {doc!r}"
        )


def test_the_stub_declares_the_same_property():
    stub = STUB.read_text()
    assert SIGNATURE in stub, (
        "the stub does not declare draft_step_times with the runtime's type"
    )
    start = stub.index(SIGNATURE)
    # the docstring that follows the signature, up to the method after it
    body = stub[start:]
    end = body.index("def ", 1)
    block = body[:end]
    for phrase in PHRASES:
        assert phrase in block, (
            f"{phrase!r} is missing from the stub's docstring: {block!r}"
        )


def test_the_bench_dumps_the_table_on_every_exit_path_and_only_when_asked():
    """A property nobody prints is not an instrument. The boot harness must print the table before a worker leaves
    -- `DRAFTTIMES {json}` -- on the same two paths the arrival ring is dumped on, and only when
    RESIN_DS41_DRAFT_TIMES is set: an unset boot must not pay for it, and a boot that forgets the variable must not
    silently report an empty table as "the policy never drafted".

    RED on the bench without the dump: `_dump_draft_times` does not exist, so the boot's only reader is the policy
    itself -- which is exactly the state this test was written against.
    """
    bench = (ROOT / "scripts" / "bench.py").read_text()
    assert "def _dump_draft_times(" in bench, "the harness has no draft-times dump"
    # env-gated, and the gate is the FIRST thing it does: an unset boot must not touch the executor
    start = bench.index("def _dump_draft_times(")
    body = bench[start : bench.index("\ndef ", start + 1)]
    assert 'os.environ.get("RESIN_DS41_DRAFT_TIMES")' in body, "the dump is not gated on RESIN_DS41_DRAFT_TIMES"
    # THE ORDER CHECK IS OVER THE CODE, not the docstring: the docstring names `draft_step_times` before the gate
    # does, and a check that cannot tell prose from code would fail on a correct function.
    code = body[body.index('"""', body.index('"""') + 3) + 3 :]
    assert code.index("RESIN_DS41_DRAFT_TIMES") < code.index("draft_step_times"), (
        "the env gate must come before the read, or an unset boot pays for it"
    )
    assert '"DRAFTTIMES ' in body or "'DRAFTTIMES " in body, "the dump does not print a DRAFTTIMES line"
    # called on both exit paths, beside the arrival ring's dump
    # one definition each plus one call on each of the two exit paths (a follower leaves from `worker.serve()`)
    assert bench.count("_dump_draft_times(raw)") == bench.count("_dump_arrivals(raw)") >= 3, (
        "the dump must run on both exit paths, exactly as the arrival ring's does"
    )
