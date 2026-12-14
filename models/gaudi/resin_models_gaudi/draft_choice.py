"""Whether a decode step verifies drafts, from each row's recent acceptance and the fitted step costs: for runners on
several cards.

A step verifies drafts when its expected tokens per ms beat a plain step's: each row is expected to commit one token
and its average accepted drafts (``RowAcceptance``), over the verify step's fitted time, against one token a row over
the plain step's fitted time. A row with no verified step yet counts at the average of all rows, and its FIRST record
is weighted fully (``BETA.max(1.0 / n)``, as ``StepTimes`` weights its first steps), so one verify step sets its
expectation to what it observed instead of moving a fifth of the way from the prior. Once a bucket decodes plainly,
its rows' averages do not change, so after a run of plain steps a few steps verify drafts again (a probe). A probe
costs the tokens that plain steps would commit in its time, less the tokens it commits: its first step verifies
zeros (a plain step made no drafts), and the others accept the rows' averages. The run before a probe is long enough
that probes cost at most PROBE_SHARE of the run's tokens; a bucket whose rows have no acceptance record yet probes
after PROBE_FIRST plain steps instead, so a fresh bucket measures early rather than waiting an interval priced
against an acceptance nobody has measured. So a bucket whose rows are near the break-even point probes often (a probe
costs little there, and the text can change to text that the drafter predicts well), and a bucket far below it probes
seldom. The probes do not back off. A bucket probes only where drafts could pay: where a verify step that accepts
every draft beats a plain step. ``MARGIN`` is 1.0: a bucket that verifies drafts keeps them exactly at the
expected-tokens/ms break-even, now that the fitted ratio matches the measured one.

Each rank of a tensor-parallel model decides on its own, and the ranks MUST decide the same: one rank verifying while
another decodes plainly issues a different number of collectives, and the group deadlocks instead of producing a
wrong answer. So the decision reads nothing a rank measures for itself -- only the fitted step costs
(``StepCosts``, a configuration constant) and each row's acceptance (``RowAcceptance``), which comes from the drafts
each row accepted. Those are the same on every rank, because a tensor-parallel model's ranks sample from the same
all-gathered logits; if they were not, the model would already be generating different text on each rank. Every rank
therefore computes the same decision from the same inputs and needs to be told nothing.

Step times are still measured (``StepTimes``, ``measured``) and reported: a plain step's measured time is the
baseline that says whether drafting is paying for itself. They never decide anything. That is deliberate, and it is
the fix for a deadlock this policy actually caused: it once divided by each rank's own measured step times, so four
ranks running the same plan measured four different clocks and one of them issued a speculative step's collectives
while the other three issued a plain step's.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


class RowAcceptance:
    """Each row's drafts accepted a verify step: an average that starts at the average of all rows and weights the
    latest step by BETA (about the last 5 steps); a sequence's FIRST record is weighted fully (``BETA.max(1.0 / n)``
    where n is the number of records for that sequence, as ``StepTimes`` weights its first steps), so one verify
    step sets the row's expectation to what it observed instead of moving 20% from the prior. ``prior`` starts the
    average of all rows, which weights each row's step by PRIOR_BETA."""

    BETA = 0.2
    PRIOR_BETA = 0.02
    LIMIT = 4096  # rows kept (the oldest goes first): a row that ends without a release is dropped in time

    def __init__(self, prior: float) -> None:
        self.prior = float(prior)
        self.rows: dict[int, float] = {}
        self.counts: dict[int, int] = {}  # records behind each row's average

    def expected(self, sequence: int) -> float:
        return self.rows.get(sequence, self.prior)

    def known(self, sequence: int) -> bool:
        """Whether this sequence has any acceptance record yet."""
        return sequence in self.rows

    def record(self, sequence: int, accepted: int) -> None:
        """A verify step of ``sequence`` that verified drafts of its own (not zeros) accepted ``accepted``."""
        old = self.rows.pop(sequence, self.prior)
        n = self.counts.get(sequence, 0) + 1
        self.counts[sequence] = n
        beta = max(self.BETA, 1.0 / n)
        self.rows[sequence] = old + beta * (accepted - old)
        self.prior += self.PRIOR_BETA * (accepted - self.prior)
        if len(self.rows) > self.LIMIT:
            oldest = next(iter(self.rows))
            del self.rows[oldest]
            self.counts.pop(oldest, None)

    def forget(self, sequences: Sequence[int]) -> None:
        for sequence in sequences:
            sequence = int(sequence)
            self.rows.pop(sequence, None)
            self.counts.pop(sequence, None)


@dataclass(frozen=True)
class StepCosts:
    """Fitted decode step times (ms) by rows, ``plain(rows)`` and ``verify(rows)``. These are what the decision is
    made in -- a configuration constant, the same on every rank -- not a starting point that a measurement later
    replaces: see the module docstring for why a measured time must never decide."""

    plain: Callable[[int], float]
    verify: Callable[[int], float]


class StepTimes:
    """Measured decode step times (ms) by kind ("plain" or "verify") and bucket: averages that take the first steps
    equally and then weight the latest step by BETA (about the last 20 steps). A step SPIKE times longer than its
    average is not counted (a host stall), unless SPIKE_RUN such steps come in a row: then the time has changed
    (longer contexts, or other work on the cards)."""

    BETA = 0.05
    SPIKE = 3.0
    SPIKE_RUN = 3

    def __init__(self) -> None:
        self._stats: dict[tuple[str, int], list[float]] = {}  # [steps, average ms, spikes in a row]

    def record(self, kind: str, bucket: int, ms: float) -> None:
        if not ms > 0:
            return
        stats = self._stats.setdefault((kind, bucket), [0, 0.0, 0])
        if stats[0] and ms > self.SPIKE * stats[1]:
            stats[2] += 1
            if stats[2] < self.SPIKE_RUN:
                return
        stats[2] = 0
        stats[0] += 1
        stats[1] += max(self.BETA, 1.0 / stats[0]) * (ms - stats[1])

    def table(self) -> dict[tuple[str, int], float]:
        return {key: stats[1] for key, stats in self._stats.items()}


class DraftChoice:
    """Whether each decode step verifies drafts (see the module docstring). ``max_rows``: steps of more rows decode
    plainly. ``mode``: auto (by the rates), always (every step of up to max_rows rows verifies drafts) or never.
    ``speculate`` must run once a decode step, on every rank in the same order, after the last step's ``verified``:
    the decision is a function of the configuration and the acceptance alone, so the ranks agree without any of them
    being told what the others decided."""

    # a bucket that verifies drafts keeps them while a verify step's expected tokens per ms at least equal a plain
    # step's: MARGIN is 1.0, the expected-tokens/ms break-even, because the fitted ratio matches the measured one
    MARGIN = 1.0
    PROBE_MAX = 512  # the most plain steps in a bucket before a probe
    PROBE_STEPS = 2  # verify steps of a probe; the first verifies zeros (a plain step made no drafts)
    # the most of a plain run's tokens that its probe costs. The probes do not back off after probes that find
    # drafts slower: text changes
    PROBE_SHARE = 0.05
    # the plain steps before a probe when the decision's rows have no acceptance record yet: a fresh bucket
    # measures early instead of waiting ``probe_after``, which prices a probe against an acceptance nobody has
    # measured
    PROBE_FIRST = 8
    MODES = ("auto", "always", "never")

    def __init__(
        self,
        K: int,
        costs: StepCosts,
        *,
        max_rows: int,
        prior: float,
        buckets: Sequence[int],
        mode: str = "auto",
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"draft policy {mode!r}: one of {', '.join(self.MODES)}")
        self.K, self.costs, self.max_rows, self.mode = K, costs, max_rows, mode
        self.buckets = tuple(sorted(buckets))
        self.acceptance = RowAcceptance(prior)
        self.times = StepTimes()
        self._steps = 0
        self._drafting: dict[int, bool] = {}  # each bucket's last decision
        self._plain_run: dict[int, int] = {}  # plain decisions in a row, by bucket
        self._probe = 0  # verify steps left in a probe

    def bucket(self, rows: int) -> int:
        return next((b for b in self.buckets if b >= rows), self.buckets[-1])

    def rates(self, sequences: Sequence[int]) -> tuple[float, float]:
        """The expected tokens per ms of a verify step and of a plain step of these rows, in the fitted step costs --
        never in a measured time, so that every rank computes the same rates (see the module docstring)."""
        rows = len(sequences)
        tokens = sum(1.0 + min(self.acceptance.expected(int(s)), self.K) for s in sequences)
        return tokens / self.costs.verify(rows), rows / self.costs.plain(rows)

    def speculate(self, sequences: Sequence[int]) -> bool:
        rows = len(sequences)
        if not self.K or self.mode != "auto":
            return bool(self.K) and self.mode == "always" and 0 < rows <= self.max_rows
        self._steps += 1
        if not rows or rows > self.max_rows:
            return False
        if self._probe:
            self._probe -= 1
            return True
        b = self.bucket(rows)
        spec, plain = self.rates(sequences)
        drafting = self._drafting.get(b, True)
        decide = spec * self.MARGIN >= plain if drafting else spec > plain
        self._drafting[b] = decide
        if decide:
            self._plain_run[b] = 0
            return True
        run = self._plain_run.get(b, 0) + 1
        # A fresh bucket (no acceptance record on any of its rows) probes after PROBE_FIRST plain steps instead
        # of waiting ``probe_after``, which prices a probe against an acceptance nobody has measured.
        # ``probe_after`` stays the guard on whether drafts could pay at all: an infinite interval is no probe,
        # fresh or not.
        after = self.probe_after(sequences)
        if not any(self.acceptance.known(int(s)) for s in sequences) and math.isfinite(after):
            after = min(float(self.PROBE_FIRST), after)
        if run >= after:
            self._plain_run[b] = 0
            self._probe = self.PROBE_STEPS - 1
            return True
        self._plain_run[b] = run
        return False

    def probe_after(self, sequences: Sequence[int]) -> float:
        """The plain steps of these rows before a probe (inf: drafts cannot pay, even when the rows accept every
        draft). A verify step takes ``ratio`` plain steps' time, in the fitted costs: a probe's first step costs
        ratio - 1 tokens a row (it verifies zeros), and each other step ratio - 1 - the rows' average accepted
        drafts, at least 0."""
        rows = len(sequences)
        ratio = self.costs.verify(rows) / self.costs.plain(rows)
        if 1 + self.K <= ratio:
            return math.inf
        accepted = sum(min(self.acceptance.expected(int(s)), self.K) for s in sequences) / rows
        cost = ratio - 1 + (self.PROBE_STEPS - 1) * max(0.0, ratio - 1 - accepted)
        return min(math.ceil(cost / self.PROBE_SHARE), self.PROBE_MAX)

    def measured(self, kind: str, rows: int, ms: float) -> None:
        """A decode step of ``rows`` rows took ``ms`` (on this rank). Reported (``times``), never used to decide: a
        time measured on one rank would make that rank decide differently from the others."""
        self.times.record(kind, self.bucket(rows), ms)

    def verified(
        self, sequences: Sequence[int], accepted: np.ndarray, own: np.ndarray | None = None
    ) -> None:
        """A finished verify step: each row's accepted drafts. ``own``: the rows that verified drafts of their own
        (None: all); a row that verified zeros (its drafts did not carry over) says nothing of its acceptance."""
        for r, sequence in enumerate(sequences):
            if own is None or own[r]:
                self.acceptance.record(int(sequence), int(accepted[r]))

    def forget(self, sequences: Sequence[int]) -> None:
        self.acceptance.forget(sequences)
