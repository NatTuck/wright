"""The Engram context's positions under the Engine's decode loop, on CPU: the invariant, stated as a test.

**This is a regression test for the invariant, not a gate on the run-1660 failure.** It passes on the
unfixed tree, and it cannot fail on it -- so it is not evidence that the failure is fixed, and it must
not be read as one. What it does is state, executably, the property the code has and the failure broke:

    after a step that advances a sequence by N committed tokens, `before` at the next position must be
    answered from the sequence's record -- never by `restore` -- unless the sequence has no record at
    all (a prefix hit, or its first step).

`restore` is legitimate only for a sequence with no record: it rebuilds the record from the tail of the
WINDOW block before `pos0`, which is the block's own content. A sequence that already has a record and
is asked for a position that record does not reach is desynchronised, and 127 times in 128 the position
is not page-aligned and `Context::restore` asserts (`context.rs:174-177`) -- which is the run-1660
failure. The other 1 time in 128 the position IS page-aligned, `restore` answers from a block tail, and
the Engram hash then reads tokens that have nothing to do with the sequence's own for the rest of the
run. That silent case is why this test asserts "no restore" rather than "the tokens are right": a
restore at an aligned position returns the right tokens here and would pass a value check.

`notes/engram-window-run1660.md` has the analysis; `scripts/engram_trace.py` is the instrument that
answers the same question from a real boot.

The model is the native executor's own sequence of calls (`crates/resin-py/src/gaudi_ds41.rs`):

  * `forward` (a synchronous step): `harvest(0)`, then a row's `before(pos0)` and `seen(pos0, tokens)`
    for a prefill chunk or a decode step;
  * `enqueue`, speculating: `harvest(0)`, settle the previous verification, `before(starts[r])`, and on
    settle `seen(starts[r], [anchor] + accepted)` -- a verify step presents `width = drafts + 1`
    columns and commits `1 + accepted` of them. A fresh plan's `before` runs before the harvest (its
    anchors come from the plan); a plain continuation's and a verify continuation's after their
    completion's result / the verification's settle;
  * `enqueue`, plain: `harvest(keep)` (`0` with host Engram, `1` with card Engram), `before(positions[r])`,
    `seen(positions[r], [token])` when the plan carries host tokens, and the completion's
    `seen(positions[r] + 1, [sample])` when its result is read.

The Engine is the real one, and the context is the real `Ds41Context` (and the numpy reference beside
it), so the plan sequence -- chain breaks at the publish boundary, retirements, releases, re-admissions,
synchronous fallbacks -- is the Engine's, not the test's.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pytest
from output_helpers import forward_output

from resin import BatchPhase, Engine, RunnerConfig, SamplingParams
from resin.backend.plans import PagedCachePlan
from resin_models_gaudi.deepseek_v41.cache import (
    PAGE_TOKENS,
    WINDOW_GROUP,
    CacheGeometry,
)

N = 3
FAMILY = 10_000
CHUNK = 256
PUBLISH = 2048
K = 3  # draft tokens
ROWS = 2  # DSPARK_ROWS
GEOMETRY = CacheGeometry(2, (0, 1), (1, 1), 128, CHUNK)
OUT = 200


def toks(family: int, start: int, end: int) -> list[int]:
    """The tokens of a family at positions start .. end - 1: every family is one long sequence."""
    return [family * FAMILY + p for p in range(start, end)]


class Context:
    """The Engram context, plus the two properties this test asserts about every call."""

    def __init__(self, kind: str) -> None:
        if kind == "native":
            from resin._resin import Ds41Context

            self.context = Ds41Context(N, GEOMETRY.window_blocks(4096), None)
        else:
            from ds41_reference import EngramContext

            self.context = EngramContext(N, GEOMETRY.window_blocks(4096))
        self.wrong: list[tuple] = []
        """(sequence, position, got, want) of a `before` that returned the wrong tokens"""
        self.late: list[tuple] = []
        """(sequence, position, last recorded end) of a `before` that needed `restore` for a sequence
        that already had a record -- the desynchronisation, and the only case that matters"""
        self.calls: Counter[str] = Counter()
        self.seen_once: set[int] = set()
        self.recorded: dict[int, int] = {}

    def has(self, sequence: int) -> bool:
        return self.context.has(sequence)

    def before(self, sequence: int, pos0: int, first: int, ids) -> list[int]:
        self.calls["before"] += 1
        had = self.context.has(sequence)
        out = [int(t) for t in self.context.before(sequence, pos0, first, ids)]
        if not had and sequence in self.seen_once:
            self.late.append((sequence, pos0, self.recorded.get(sequence)))
        return out

    def seen(self, sequence: int, pos0: int, tokens) -> None:
        self.calls["seen"] += 1
        self.context.seen(sequence, pos0, tokens)
        self.seen_once.add(sequence)
        self.recorded[sequence] = pos0 + len(list(tokens))

    def release(self, ids) -> None:
        self.context.release(ids)


@dataclass
class Feedback:
    positions: list[int]
    completion: "Completion"


class Verification:
    """An enqueued verify step: `result` reads its samples, accepts each row's matching prefix, and records
    the commit -- `[anchor] + accepted`, at `starts`, exactly as `Ds41Verification::settle` does."""

    def __init__(self, runner, sequences, starts, anchors, drafts, samples, counts) -> None:
        self.runner, self.sequences, self.starts = runner, sequences, starts
        self.anchors, self.drafts, self.samples, self.counts = anchors, drafts, samples, counts
        self.positions = [p + c for p, c in zip(starts, counts)]
        self.anchors_out = [s[c - 1] for s, c in zip(samples, counts)]
        self.emitted = [d[: c - 1] + [s[c - 1]] for d, s, c in zip(drafts, samples, counts)]
        self.feedback = self  # a verification is its own feedback (`Ds41Verification.feedback`)
        self.done = False

    def result(self):
        if not self.done:
            self.done = True
            for i, sequence in enumerate(self.sequences):
                self.runner.context.seen(
                    sequence,
                    self.starts[i],
                    [self.anchors[i]] + self.drafts[i][: self.counts[i] - 1],
                )
        return forward_output(self.emitted)


class Completion:
    """An enqueued plain step: `result` records each row's sample at its position + 1."""

    def __init__(self, runner, sequences, positions) -> None:
        self.runner, self.sequences, self.positions = runner, sequences, positions
        self.out = None
        self.feedback = Feedback([p + 1 for p in positions], self)

    def result(self):
        if self.out is None:
            runner = self.runner
            if self in runner.inflight:
                runner.inflight.remove(self)
            for sequence, p in zip(self.sequences, self.positions):
                if runner.context.has(sequence):  # not released meanwhile
                    runner.context.seen(
                        sequence, p + 1, toks(runner.family[sequence], p + 1, p + 2)
                    )
            self.out = forward_output(
                [
                    runner.family[s] * FAMILY + p + 1
                    for s, p in zip(self.sequences, self.positions)
                ]
            )
        return self.out


class Runner:
    """The native executor's Engram calls, and nothing else: the device work is a token generator."""

    def __init__(self, kind: str, *, draft: bool, accept: str, host: bool) -> None:
        self.cache_layout = GEOMETRY.layout(4096)
        self.runner_config = RunnerConfig(
            prefill_chunk_size=CHUNK,
            continuation_prefill=True,
            cache_write_lookahead_tokens=K if draft else 0,
            cache_layout=self.cache_layout,
            max_speculative_rows=ROWS if draft else None,
            continuation_extension=PUBLISH,
        )
        self.context = Context(kind)
        self.draft, self.accept, self.host = draft, accept, host
        self.inflight: list[Completion] = []
        self.family: dict[int, int] = {}
        self.verification: Verification | None = None
        self.steps: Counter[str] = Counter()

    def bind_resources(self, binding) -> None:
        pass

    # -- the executor's own helpers
    def check(self, plan):
        rows = plan.num_sequences
        lookahead = K if (self.draft and rows <= ROWS) else 0
        return PagedCachePlan.from_plan(
            plan, self.cache_layout, decode_lookahead=lookahead
        )

    def harvest(self, keep: int = 0) -> None:
        while len(self.inflight) > keep:
            self.inflight[0].result()
        if keep == 0 and self.verification is not None:
            self.verification.result()
            self.verification = None

    def blocks(self, cache, r):
        win = cache.groups[WINDOW_GROUP]
        ids = GEOMETRY.window_block_id(win.block_slabs(r), win.block_slots(r))
        return int(win.block_table_start_indices[r]), [int(t) for t in ids]

    def before(self, cache, r, pos, sequence=None) -> None:
        batch = cache.batch
        sequence = int(batch.sequence_ids[r]) if sequence is None else sequence
        first, ids = self.blocks(cache, r)
        got = self.context.before(sequence, pos, first, ids)
        want = toks(self.family[sequence], max(0, pos - N), pos)
        if got != want:
            self.context.wrong.append((sequence, pos, got, want))

    def host_rows(self, cache) -> list[int]:
        batch = cache.batch
        ends = []
        for r in range(batch.num_sequences):
            sequence, pos0 = int(batch.sequence_ids[r]), int(batch.context_lengths[r])
            ids = [int(t) for t in batch.token_ids[batch.token_slice(r)]]
            family = ids[0] // FAMILY
            assert ids == toks(family, pos0, pos0 + len(ids)), (ids, pos0)
            self.family[sequence] = family
            self.before(cache, r, pos0)
            self.context.seen(sequence, pos0, ids)
            ends.append(family * FAMILY + pos0 + len(ids))
        return ends

    def accepted(self, sequence, pos) -> int:
        """The drafts this row's target confirms: 0, all of them, or a position-dependent mix."""
        if self.accept == "all":
            return K
        if self.accept == "none":
            return 0
        if self.accept == "vary":
            return (pos * 7 + sequence) % (K + 1)
        raise AssertionError(self.accept)

    def verification_step(self, sequences, starts, anchors) -> Verification:
        """The drafts and the target's samples of one verify step: `width = K + 1` columns a row, of which
        `1 + accepted` are committed. A rejected draft is a token the family never produces, so the target
        cannot confirm it and the accepted prefix ends there -- the real acceptance rule."""
        samples, drafts, counts = [], [], []
        for r, sequence in enumerate(sequences):
            pos = starts[r]
            family = self.family[sequence]
            a = self.accepted(sequence, pos)
            row = toks(family, pos + 1, pos + 1 + a)
            if a < K:
                row += [-7] + [-8] * (K - a - 1)
            samples.append(toks(family, pos + 1, pos + K + 2))
            drafts.append(row)
            counts.append(a + 1)
        return Verification(self, sequences, starts, anchors, drafts, samples, counts)

    # -- the runner surface
    def forward(self, plan):
        self.harvest(0)
        cache = self.check(plan)
        self.steps["forward " + ("prefill" if plan.phase == BatchPhase.PREFILL else "decode")] += 1
        if plan.phase == BatchPhase.PREFILL:
            return forward_output(self.host_rows(cache))
        batch = cache.batch
        sequences = [int(s) for s in batch.sequence_ids]
        if self.draft and batch.num_sequences <= ROWS and not plan.needs_prompt_logprobs:
            # A SYNCHRONOUS step can be a verify step: `forward_call` asks `speculating` before it falls
            # through to `forward_native`, and a synchronous step's positions come from the plan (which a
            # fresh plan states exactly), never from the feedback.
            self.steps["verify"] += 1
            starts = [int(c) for c in batch.context_lengths]
            anchors = [int(t) for t in batch.token_ids]
            for r in range(batch.num_sequences):
                self.before(cache, r, starts[r])
            return self.verification_step(sequences, starts, anchors).result()
        for r in range(batch.num_sequences):
            sequence, pos = sequences[r], int(batch.context_lengths[r])
            token = int(batch.token_ids[batch.token_slice(r)][0])
            assert token == self.family[sequence] * FAMILY + pos
            self.before(cache, r, pos)
            self.context.seen(sequence, pos, [token])
        return forward_output(
            [
                self.family[int(s)] * FAMILY + p + 1
                for s, p in zip(batch.sequence_ids, batch.context_lengths)
            ]
        )

    def enqueue(self, plan, *, feedback=None):
        cache = self.check(plan)
        batch = cache.batch
        if plan.phase != BatchPhase.DECODE:
            return self.forward(plan)
        sequences = [int(s) for s in batch.sequence_ids]
        speculating = (
            self.draft
            and batch.num_sequences <= ROWS
            and not plan.needs_prompt_logprobs
        )
        if speculating:
            self.steps["verify"] += 1
            if isinstance(feedback, Verification):
                feedback.result()
                starts, anchors = feedback.positions, feedback.anchors_out
            elif isinstance(feedback, Feedback):
                starts, anchors = feedback.positions, None
            else:
                starts = [int(c) for c in batch.context_lengths]
                anchors = [int(t) for t in batch.token_ids]
            # The executor runs a fresh step's `before` before the harvest (its anchors come from the plan,
            # and the harvest settles an unrelated completion), and a plain continuation's or a
            # verification's after the settle/result it waits for.
            early = not isinstance(feedback, (Verification, Feedback))
            if early:
                for r in range(batch.num_sequences):
                    self.before(cache, r, starts[r])
            self.harvest(0)
            if isinstance(feedback, Feedback):
                out = feedback.completion.result()
                anchors = [int(t) for t in out.token_ids]
            if not early:
                for r in range(batch.num_sequences):
                    self.before(cache, r, starts[r])
            self.verification = self.verification_step(sequences, starts, anchors)
            return self.verification
        # a plain step
        self.steps["plain"] += 1
        host_continuation = self.host and isinstance(feedback, Feedback)
        self.harvest(0 if host_continuation else int(feedback is not None))
        if isinstance(feedback, Verification):
            done = feedback.result()
            positions, tokens = done.positions, done.anchors_out
        elif host_continuation:
            out = feedback.completion.result()
            positions = list(feedback.positions)
            tokens = [int(t) for t in out.token_ids]
        elif isinstance(feedback, Feedback):
            positions = list(feedback.positions)
            tokens = None  # the tokens stay on the device
        else:
            positions = [int(c) for c in batch.context_lengths]
            tokens = [int(t) for t in batch.token_ids]
        for r in range(batch.num_sequences):
            self.before(cache, r, positions[r])
            if tokens is not None:
                self.context.seen(sequences[r], positions[r], [tokens[r]])
        completion = Completion(self, sequences, positions)
        self.inflight.append(completion)
        return completion

    def release(self, sequence_ids) -> None:
        self.harvest(0)
        self.context.release([int(s) for s in sequence_ids])


def run(kind, *, draft, accept, host, rows, overlap, prefix_cache=False):
    runner = Runner(kind, draft=draft, accept=accept, host=host)
    engine = Engine(
        runner,
        context_length=4096,
        max_running_requests=8,
        enable_overlap=overlap,
        prefix_cache=prefix_cache,
    )
    prompts = [200 + 37 * i for i in range(rows)]
    leases = [
        engine.submit(
            toks(1 + i, 0, n), sampling_params=SamplingParams(max_output_tokens=OUT)
        )
        for i, n in enumerate(prompts)
    ]
    while engine.has_work():
        engine.step()
    results = [lease.take_result() for lease in leases]
    engine.close()
    return runner, results, prompts


MODES = [
    pytest.param("native", id="native"),
    pytest.param("numpy", id="numpy"),
]
HOST = [pytest.param(True, id="host"), pytest.param(False, id="card")]
DRAFT = [
    pytest.param(False, "all", id="draft-off"),
    pytest.param(True, "all", id="draft-all"),
    pytest.param(True, "none", id="draft-none"),
    pytest.param(True, "vary", id="draft-vary"),
]
ROW_COUNTS = [pytest.param(1, id="bs1"), pytest.param(2, id="bs2"), pytest.param(3, id="bs3")]
OVERLAP = [pytest.param(True, id="overlap"), pytest.param(False, id="sync")]


@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("host", HOST)
@pytest.mark.parametrize("draft,accept", DRAFT)
@pytest.mark.parametrize("rows", ROW_COUNTS)
@pytest.mark.parametrize("overlap", OVERLAP)
def test_before_is_never_answered_by_restore_after_a_sequence_has_a_record(
    kind, host, draft, accept, rows, overlap
):
    """The invariant, over the shapes the Engine drives: host and card Engram, drafting off and on with
    acceptance 0, all and mixed, 1-3 rows, overlapped and synchronous. Two requests, so a chain break at a
    publish boundary, a retirement, a release and a re-admission all happen inside the run.

    The assertion is deliberately *not* "the tokens are right": a `restore` at a page-aligned position
    returns the right tokens and would pass a value check while the record is desynchronised. What must
    hold is that `restore` was never needed for a sequence that already had a record.
    """
    runner, results, prompts = run(
        kind, draft=draft, accept=accept, host=host, rows=rows, overlap=overlap
    )
    assert runner.context.late == [], (
        "a `before` needed `restore` for a sequence that already had a record: "
        f"(sequence, pos0, last recorded end) = {runner.context.late[:4]}"
    )
    assert runner.context.wrong == [], (
        f"a `before` returned the wrong tokens: {runner.context.wrong[:4]}"
    )
    for i, (lease, prompt) in enumerate(zip(results, prompts)):
        assert lease == toks(1 + i, prompt, prompt + OUT)
    # the run exercised the shapes it claims to: prefill, decode (through `forward` when the Engine does
    # not overlap, which is why the two are summed), and a verify step when drafting is on
    assert runner.steps["forward prefill"] > 0
    assert runner.steps["plain"] + runner.steps["forward decode"] > 0
    if draft and rows <= ROWS:
        assert runner.steps["verify"] > 0


@pytest.mark.parametrize("kind", MODES)
@pytest.mark.parametrize("draft,accept", DRAFT)
def test_a_prefix_cache_hit_restores_once_and_then_reads_its_record(kind, draft, accept):
    """A prefix hit is the ONE legitimate `restore`: the sequence has no record, so `before` rebuilds it
    from the block tail. Everything after it must come from the record -- which is what the strict
    assertion above checks, and this states the cold half of it explicitly."""
    runner, results, prompts = run(
        kind, draft=draft, accept=accept, host=True, rows=1, overlap=True, prefix_cache=True
    )
    assert runner.context.late == []
    assert runner.context.wrong == []
