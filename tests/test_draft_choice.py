"""DraftChoice: whether a decode step of a multi-card runner verifies drafts, from each row's recent acceptance and
the fitted step costs -- the same on every rank, because nothing a rank measures for itself may decide."""

from __future__ import annotations

import math

import numpy as np
import pytest

from resin_models_gaudi.draft_choice import (
    DraftChoice,
    RowAcceptance,
    StepCosts,
    StepTimes,
)

BUCKETS = (1, 2, 4, 8, 16, 32, 64)


def glm_like(group: int = 2) -> StepCosts:
    """GLM-5.3-Flash on 4 cards with 7 DFlash 2 drafts: plain 10 ms, a verify launch of up to 2 rows 24.6 ms."""
    return StepCosts(
        lambda rows: 10.0 + 0.25 * (rows - 1),
        lambda rows: math.ceil(rows / group) * (24.6 + 3.0 * (min(rows, group) - 1)),
    )


def choice(mode: str = "auto", max_rows: int = 64, prior: float = 2.8) -> DraftChoice:
    return DraftChoice(7, glm_like(), max_rows=max_rows, prior=prior, buckets=BUCKETS, mode=mode)


def run(c: DraftChoice, rows: list[int], accepted: dict[int, int], steps: int) -> list[bool]:
    """``steps`` decode steps of ``rows``; each verify step accepts ``accepted[row]`` drafts of each row's own."""
    decisions = []
    for _ in range(steps):
        speculate = c.speculate(rows)
        decisions.append(speculate)
        if speculate:
            c.verified(rows, np.array([accepted[r] for r in rows]))
    return decisions


def test_a_row_that_accepts_many_drafts_verifies_and_one_that_accepts_few_decodes_plainly():
    # plain: 0.1 tokens/ms; a verify step pays above 1.46 accepted drafts
    code = run(choice(), [1], {1: 3}, 50)
    assert all(code)
    # the first steps verify (the row starts at the average of all rows) until the row's average falls; then only
    # the probes verify
    story = run(choice(), [2], {2: 1}, 200)
    assert story[0] and sum(story[40:]) <= 0.15 * len(story[40:])


def test_a_new_row_counts_at_the_average_of_all_rows():
    c = choice(prior=2.8)
    assert c.acceptance.expected(9) == 2.8
    assert not c.acceptance.known(9)
    run(c, [1], {1: 0}, 200)
    assert c.acceptance.expected(9) < 2.8
    # a row's FIRST record is weighted fully (like StepTimes' first steps), so one verify step sets the row's
    # expectation to what it observed instead of moving 20% from the average of all rows
    c.acceptance.record(5, 0)
    assert c.acceptance.known(5)
    assert c.acceptance.expected(5) == 0.0
    # the next record weights by 1/n = 0.5 (still above BETA), and later records fall back to the BETA floor
    c.acceptance.record(5, 5)
    assert c.acceptance.expected(5) == pytest.approx(2.5)
    for _ in range(30):
        c.acceptance.record(5, 5)
    assert c.acceptance.expected(5) == pytest.approx(5.0, abs=0.01)


def test_rows_that_verified_zeros_say_nothing_of_their_acceptance():
    c = choice()
    c.verified([1, 2], np.array([0, 4]), own=np.array([False, True]))
    assert 1 not in c.acceptance.rows and 2 in c.acceptance.rows


def probe_gaps(decisions: list[bool], steps: int) -> list[int]:
    """Plain steps between the probes (runs of ``steps`` verify steps) after the first plain step"""
    first_plain = decisions.index(False)
    starts = [i for i in range(first_plain + 1, len(decisions)) if decisions[i] and not decisions[i - 1]]
    for start in starts:
        if start + steps <= len(decisions):
            assert decisions[start : start + steps] == [True] * steps
    return [b - a - steps for a, b in zip(starts, starts[1:], strict=False)]


def test_probes_come_often_near_the_break_even_point_and_seldom_far_below_it():
    # a verify step takes 2.46 plain steps' time: drafts pay above 1.46 accepted drafts a step. A probe costs
    # 1.46 tokens for its first step (it verifies zeros) and 1.46 - accepted for its other step.
    far = probe_gaps(run(choice(), [3], {3: 0}, 1500), DraftChoice.PROBE_STEPS)
    near = probe_gaps(run(choice(), [3], {3: 1}, 1500), DraftChoice.PROBE_STEPS)
    ratio, share = 24.6 / 10.0, DraftChoice.PROBE_SHARE
    # 146 and 96 plain steps: the row's first record is weighted fully, so its expectation is exactly its
    # acceptance from the first verify step on (1 less because the probe starts on the interval-th plain step)
    assert math.ceil((ratio - 1 + (DraftChoice.PROBE_STEPS - 1) * (ratio - 1)) / share) - far[-1] in (0, 1)
    assert math.ceil((ratio - 1 + (DraftChoice.PROBE_STEPS - 1) * (ratio - 2)) / share) - near[-1] in (0, 1)


def test_a_row_gets_drafts_back_soon_after_a_long_plain_run():
    """The probes do not back off: after a long run of text that the drafter predicts badly, text that it predicts
    well (code after prose) gets drafts within one probe interval and keeps them."""
    for before in (1000, 1500, 2000):
        c = choice()
        acceptance = {21: 0}
        run(c, [21], acceptance, before)
        acceptance[21] = 3
        interval = c.probe_after([21])
        decisions = run(c, [21], acceptance, 800)
        assert decisions.index(True) <= interval and sum(decisions) >= 0.6 * len(decisions)


def test_a_probe_that_finds_drafts_paying_again_keeps_them():
    c = choice()
    acceptance = {4: 0}
    decisions = run(c, [4], acceptance, 40)
    assert not decisions[-1]
    acceptance[4] = 6  # the row reaches a part that the drafter predicts well
    decisions = run(c, [4], acceptance, 200)
    assert all(decisions[-50:])


def test_a_bucket_that_verifies_keeps_drafts_within_the_margin():
    # a ratio of exactly 2.5 (plain 10 ms, verify 25 ms), so the break-even acceptance is exactly 1.5 drafts
    exact = StepCosts(lambda rows: 10.0, lambda rows: 25.0)
    c = DraftChoice(7, exact, max_rows=64, prior=2.8, buckets=BUCKETS)
    # MARGIN is 1.0: a bucket that verifies keeps drafts exactly at the break-even (spec == plain) ...
    c.acceptance.rows[6] = 1.5
    spec, plain = c.rates([6])
    assert spec == plain
    assert c.speculate([6])  # drafting by default: keeps drafts at the break-even
    c._drafting[1] = False
    assert not c.speculate([6])  # plain: needs spec > plain to start, so the break-even stays plain
    # ... and above it, both decide to draft
    c.acceptance.rows[6] = 1.6
    c._drafting[1] = False
    assert c.speculate([6])


def test_probes_cost_a_small_share_of_the_tokens_and_come_only_where_drafts_could_pay():
    c = choice()
    decisions = run(c, [3], {3: 0}, 2000)
    # the fitted costs the policy decides in: a bucket-1 verify step against a bucket-1 plain step
    verify_ms, plain_ms = glm_like().verify(1), glm_like().plain(1)
    spent = sum(verify_ms if d else plain_ms for d in decisions[40:])
    # the tokens that plain steps commit in the probes' time, less the probes' tokens (one a step: none accepted)
    lost = sum(verify_ms / plain_ms - 1 for d in decisions[40:] if d)
    assert 0 < lost <= c.PROBE_SHARE * spent / plain_ms * 1.05
    # 16 rows: a verify step of 8 launches loses even with every draft accepted, so no probe
    rows = list(range(10, 26))
    decisions = run(choice(), rows, dict.fromkeys(rows, 0), 2000)
    assert not any(decisions[20:])


def test_large_batches_decode_plainly_when_verify_launches_run_one_after_another():
    c = choice()
    rows = list(range(10, 26))  # 16 rows: 8 verify launches of 2 rows
    decisions = run(c, rows, dict.fromkeys(rows, 5), 20)
    assert not any(decisions[:20])


def test_ranks_that_measure_opposite_clocks_decide_the_same():
    """THE FIX, pinned. The ranks of a tensor-parallel model must decide the same, or one rank verifies while
    another decodes plainly, they issue different numbers of collectives, and the group deadlocks. So the decision
    reads nothing a rank measures for itself: two policies with the same configuration and the same acceptance,
    fed opposite clocks, must decide step for step alike -- on the probe interval too, which is a decision.

    RED on the policy that divided by the measured times. It read them through ``ms``, so a rank whose clock made a
    verify step cheap drafted while a rank whose clock made it expensive decoded plainly, and the group hung with
    the ranks' last collective ordinals one plain step apart.
    """

    rows = [3]
    fast, slow = choice(), choice()
    decisions: list[bool] = []
    for step in range(1200):
        # the acceptance the ranks share: drafts that carry for a while, then drafts that do not
        accepted = 6 if step < 600 else 0
        one, other = fast.speculate(rows), slow.speculate(rows)
        assert one == other, f"the ranks disagree at step {step}: {one} against {other}"
        assert fast.probe_after(rows) == slow.probe_after(rows), f"probe intervals differ at {step}"
        decisions.append(one)
        # opposite clocks: what one rank measures as a cheap step, the other measures as an expensive one
        kind = "verify" if one else "plain"
        fast.measured(kind, len(rows), 1.0 if one else 500.0)
        slow.measured(kind, len(rows), 500.0 if one else 1.0)
        if one:
            for c in (fast, slow):
                c.verified(rows, np.array([accepted]))
    assert set(decisions) == {True, False}, "both decisions must be reached for this to be evidence"
    # and the clocks really did diverge, so this is not two policies that measured the same thing
    assert fast.times.table() != slow.times.table()


def test_measured_times_are_reported_and_never_decide():
    """``measured`` fills ``times``, which is reported and compared against -- and is never read by a decision. A
    rank whose clock says verify steps are slow must not decode plainly where a rank whose clock says they are fast
    drafts.

    RED on the policy that divided by the measured times: 500 ms verify steps against 1 ms plain ones turned
    drafting off, which is exactly the divergence that wedged a four-card boot.
    """

    c = choice()
    rates, probe = c.rates([1]), c.probe_after([1])
    for _ in range(50):
        c.measured("verify", 1, 500.0)  # a clock that says a verify step is very slow
        c.measured("plain", 1, 1.0)  # and a plain step very fast
    assert c.times.table()[("verify", 1)] == pytest.approx(500.0)
    assert c.times.table()[("plain", 1)] == pytest.approx(1.0)
    # the fit still decides: the same rates, the same probe interval, the same decision as before the measurements
    assert c.rates([1]) == pytest.approx(rates)
    assert c.probe_after([1]) == pytest.approx(probe)
    assert c.speculate([1]) is True  # 3.8 tokens over 24.6 ms against 1 over 10 ms: the clock would have said no


def test_the_probe_interval_is_the_fitted_ratio_s_arithmetic():
    """``probe_after`` divides the fitted verify cost by the fitted plain cost at these rows -- not a measured time,
    and not scaled by one -- so it is one number for every rank of the model."""
    c = choice()
    rows = [3]
    ratio = glm_like().verify(len(rows)) / glm_like().plain(len(rows))
    accepted = c.acceptance.prior
    cost = ratio - 1 + (DraftChoice.PROBE_STEPS - 1) * max(0.0, ratio - 1 - accepted)
    interval = min(math.ceil(cost / DraftChoice.PROBE_SHARE), DraftChoice.PROBE_MAX)
    assert c.probe_after(rows) == interval
    # a measurement of any size leaves it alone
    c.measured("verify", len(rows), 1000.0)
    c.measured("plain", len(rows), 0.1)
    assert c.probe_after(rows) == interval
    # above `1 + K` plain steps a verify step cannot pay even with every draft accepted, so there is no probe
    assert choice().probe_after(list(range(1, 41))) == math.inf


def test_modes_and_row_limits():
    assert run(choice("always"), [1], {1: 0}, 40) == [True] * 40
    assert run(choice("never"), [1], {1: 7}, 5) == [False] * 5
    assert not choice(max_rows=4).speculate([1, 2, 3, 4, 5])
    assert not DraftChoice(0, glm_like(), max_rows=8, prior=0, buckets=BUCKETS).speculate([1])
    with pytest.raises(ValueError, match="draft policy"):
        choice("sometimes")


def test_released_rows_are_forgotten_and_old_rows_drop_out():
    c = choice()
    c.verified([1, 2], np.array([5, 5]))
    c.forget([1])
    assert 1 not in c.acceptance.rows and 2 in c.acceptance.rows
    assert 1 not in c.acceptance.counts and 2 in c.acceptance.counts
    acceptance = RowAcceptance(1.0)
    for sequence in range(RowAcceptance.LIMIT + 10):
        acceptance.record(sequence, 1)
    assert len(acceptance.rows) == RowAcceptance.LIMIT and 0 not in acceptance.rows
    assert len(acceptance.counts) == RowAcceptance.LIMIT and 0 not in acceptance.counts


def test_a_fresh_bucket_probes_after_probe_first_and_a_hopeless_one_never_probes():
    """A bucket whose rows have NO acceptance record probes after PROBE_FIRST plain steps instead of waiting
    probe_after, which prices a probe against an acceptance nobody has measured. A fresh row with prior 0 does
    not draft on faith, and a bucket where drafts cannot pay never probes even when it is fresh."""
    c = choice(prior=0.0)
    decisions = run(c, [21], {21: 0}, 60)
    assert not decisions[0], "a row with no evidence must not draft"
    # no acceptance record: the first probe is after PROBE_FIRST plain steps, not probe_after's interval
    assert c.probe_after([21]) > DraftChoice.PROBE_FIRST
    starts = [i for i, d in enumerate(decisions) if d and (i == 0 or not decisions[i - 1])]
    assert starts[0] == DraftChoice.PROBE_FIRST - 1
    assert decisions[starts[0] : starts[0] + DraftChoice.PROBE_STEPS] == [True] * DraftChoice.PROBE_STEPS
    # the probe's verify step is the row's first record, and known() says so
    assert c.acceptance.known(21)
    # 16 rows: a verify step of 8 launches loses even with every draft accepted, so a fresh bucket never probes
    rows = list(range(10, 26))
    decisions = run(choice(prior=0.0), rows, dict.fromkeys(rows, 0), 200)
    assert not any(decisions)


def test_a_lasting_rise_in_step_time_is_measured_and_one_stall_is_not():
    times = StepTimes()
    for _ in range(30):
        times.record("plain", 1, 10.0)
    times.record("plain", 1, 100.0)  # one host stall
    assert times.table()[("plain", 1)] == pytest.approx(10.0)
    for _ in range(StepTimes.SPIKE_RUN + 30):  # the steps take longer from now on
        times.record("plain", 1, 40.0)
    assert times.table()[("plain", 1)] > 30.0
