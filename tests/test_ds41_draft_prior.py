"""The DSv4.1 draft policy's step-cost prior: its numbers, the ratio they imply, and the role they play.

WHY THIS FILE EXISTS. `draft_step_costs` is now the ONLY cost model on the draft decision path -- `rates`,
`speculate` and `probe_after` all read it, and no measurement replaces it (`draft_choice.rs`'s module doc says
why: a rank-local step time in a rank-global decision deadlocked a four-card boot). So this fit's verify/plain
RATIO is the number that decides when DSv4.1 drafts, and it is also the number a reader of `draft_step_times`
compares against. A ratio is exactly the kind of fact that gets "fixed" by refitting to whatever number is
nearest, so the numbers, the ratio and the interval are pinned here, and a deliberate change has to come through
this file.

WHY A SOURCE GATE AND NOT A CALL. `draft_step_costs` lives in `crates/resin-py/src/gaudi_ds41.rs` (the pyo3
extension): the CPU suite cannot call it, because importing the executor's module is one thing and *constructing*
one needs cards and compiled recipes. So the test reads the literals out of the function and derives the prior
the way the function does -- a few lines of arithmetic, in `_shipped` -- and every assertion below is about the
numbers as shipped, not about a copy of them. The derivation is cross-checked against the Python twin
(`resin_models_gaudi.draft_choice`, which `draft_choice.rs` is a port of) for the two things the twin owns: the
first-step decision and the probe interval.

THE MEASURED STEP PERIODS THE FIT IS ANCHORED IN (production config: `draft_tokens = 3`, four cards, launch-log
step periods):

* 2k bs 1:  plain 14.23, verify round 28.41, ratio 1.996
* 20k bs 1: plain 15.13, verify round 31.03, ratio 2.051
* 2k bs 4:  plain 26.37, verify round 76.24, ratio 2.891
* 20k bs 4: plain 30.23, verify round 86.47, ratio 2.860

The shipped fit predicts plain 14.77 / verify 29.70 (ratio 2.011) at bs 1 and plain 28.48 / verify 81.30
(ratio 2.855) at bs 4. Only the fit's ratio is a decision input; the measured periods are what it is judged
against.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from resin_models_gaudi.draft_choice import DraftChoice, StepCosts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "crates" / "resin-py" / "src" / "gaudi_ds41.rs"
# the production preset: `draft_tokens = 3` (deploy/models.py) and `max_batch_size = 8`, which is the `group`
# `draft_step_costs` is called with -- and the acceptance prior the executor passes is 0.0: a row with no
# evidence must not draft on faith
K = 3
GROUP = 8
PRIOR = 0.0
# the measured step periods (plain, verify round) the fit is anchored in, by (context, batch size)
MEASURED = {
    ("2k", 1): (14.23, 28.41),
    ("20k", 1): (15.13, 31.03),
    ("2k", 4): (26.37, 76.24),
    ("20k", 4): (30.23, 86.47),
}
# the literals `draft_step_costs` ships, pinned as shipped
FIT = {"plain_0": 10.2, "plain_row": 4.57, "launch_0": 12.5, "launch_row": 17.2, "scale": 1.0}


def _shipped() -> tuple[dict[str, float], str]:
    """(the fit's literals, the function's doc comment) as `draft_step_costs` is written today."""
    lines = SOURCE.read_text().splitlines()
    fn = next(i for i, line in enumerate(lines) if line.startswith("fn draft_step_costs("))
    start = fn
    while start > 0 and lines[start - 1].startswith("///"):
        start -= 1
    comment = "\n".join(lines[start:fn])
    end = next(i for i in range(fn, len(lines)) if lines[i] == "}")
    body = "\n".join(lines[fn : end + 1])
    fields = {}
    for name in ("plain_0", "plain_row", "launch_0", "launch_row", "scale"):
        match = re.search(rf"{name}: ([\d.]+),", body)
        assert match is not None, f"{name} is not a literal this test reads: {body}"
        fields[name] = float(match.group(1))
    assert "group: group.max(1)," in body, body
    return fields, comment


def _costs(plain: float, verify: float) -> StepCosts:
    """A `StepCosts` whose fit is one plain value and one verify value, for any rows (the unit probes)."""
    return StepCosts(plain=lambda _rows: plain, verify=lambda _rows: verify)


def _prior() -> StepCosts:
    """The shipped prior, as `draft_step_costs` computes it (`launches = ceil(rows / GROUP)`)."""
    fields, _ = _shipped()
    plain_0, plain_row = fields["plain_0"], fields["plain_row"]
    launch_0, launch_row, scale = fields["launch_0"], fields["launch_row"], fields["scale"]

    def plain(rows: int) -> float:
        return plain_0 + plain_row * rows

    def verify(rows: int) -> float:
        launches = math.ceil(rows / GROUP)
        return scale * float(launches) * (launch_0 + launch_row * min(rows, GROUP))

    return StepCosts(plain=plain, verify=verify)


def _policy(costs: StepCosts) -> DraftChoice:
    return DraftChoice(K, costs, max_rows=GROUP, prior=PRIOR, buckets=(1, 2, 4, 8))


def test_the_prior_is_the_measured_plain_and_verify_anchors():
    """14.77 / 29.70 at bs 1 and 28.48 / 81.30 at bs 4: the fit lands inside the measured periods."""
    fields, _ = _shipped()
    assert fields == FIT, "the literals `draft_step_costs` ships are not the ones pinned here"
    costs = _prior()
    assert costs.plain(1) == pytest.approx(14.77)
    assert costs.verify(1) == pytest.approx(29.70)
    assert costs.plain(4) == pytest.approx(28.48)
    assert costs.verify(4) == pytest.approx(81.30)
    # the shape: `launches = ceil(rows / group)` launches of `launch_0 + launch_row * min(rows, group)`.
    # DSv4.1's `DSPARK_ROWS` is 8 = `group`, so `launches` is always 1 for this model and the multi-launch
    # branch never runs here; it is pinned because a model that drafts on more rows than `group` would read it.
    assert costs.verify(8) == pytest.approx(12.5 + 17.2 * 8)
    assert costs.verify(16) == pytest.approx(2 * (12.5 + 17.2 * 8))


def test_the_ratio_is_what_decides_a_buckets_first_step():
    """2.011 at bs 1 and 2.855 at bs 4, inside the measured 1.996-2.051 and 2.860-2.891. The prior is 0.0, so a
    fresh row (1 token a row at MARGIN 1.0) drafts only once its acceptance clears the ratio's break-even."""
    costs = _prior()
    assert costs.verify(1) / costs.plain(1) == pytest.approx(2.01083, abs=1e-5)
    assert costs.verify(4) / costs.plain(4) == pytest.approx(2.85463, abs=1e-5)
    # the policy's own first-step test: tokens (1 + the 0.0 prior) times MARGIN against the ratio
    assert (1 + PRIOR) * DraftChoice.MARGIN == pytest.approx(1.0)
    # THE PRIOR DOES NOT DRAFT: a row with no evidence must not draft on faith
    assert _policy(costs).speculate([7]) is False
    # ... nor on any of the measured periods, whose ratios are all above 1.0
    for plain_ms, verify_ms in MEASURED.values():
        assert _policy(_costs(plain_ms, verify_ms)).speculate([7]) is False
    # the accepted drafts a row needs to break even are ratio / MARGIN - 1 = ratio - 1: 1.011 at bs 1 and 1.855
    # at bs 4, against the measured 1.00-1.05 and 1.86-1.89
    assert costs.verify(1) / costs.plain(1) / DraftChoice.MARGIN - 1 == pytest.approx(1.01083, abs=1e-5)
    assert costs.verify(4) / costs.plain(4) / DraftChoice.MARGIN - 1 == pytest.approx(1.85463, abs=1e-5)


def test_the_probe_interval_the_prior_implies():
    """41 plain steps at the fit's bs1 ratio (accepted 0.0), and the measured pairs' own intervals beside it:
    the same arithmetic, in the probe cadence (PROBE_SHARE 0.05, PROBE_STEPS 2 -> 2*(ratio-1)/share)."""
    assert _policy(_prior()).probe_after([7]) == 41
    pairs = (MEASURED[("2k", 1)], MEASURED[("20k", 1)], MEASURED[("2k", 4)], MEASURED[("20k", 4)])
    for (plain_ms, verify_ms), expected in zip(pairs, (40, 43, 76, 75), strict=True):
        assert _policy(_costs(plain_ms, verify_ms)).probe_after([7]) == expected
    # a bucket whose ratio is at or above 1 + k cannot probe at all, whatever its acceptance
    assert _policy(_costs(1.0, 4.0)).probe_after([7]) == math.inf


def test_the_executor_passes_a_zero_prior():
    """A row with no evidence must not draft on faith: the executor passes prior 0.0, not `0.4 * k`."""
    source = SOURCE.read_text()
    call = re.search(
        r"DraftChoice::new\(\s*draft_tokens\.max\(0\) as usize,\s*draft_step_costs\(.*?\),\s*dspark_rows,\s*([^,]+),",
        source,
        re.S,
    )
    assert call is not None, "the DraftChoice::new call is not the form this test reads"
    assert call.group(1).strip() == "0.0", call.group(0)


def test_the_doc_comment_records_the_ratios_and_the_role_of_the_fit():
    """The numbers mean nothing without the ratios they belong to, and the ratios mean nothing without the claim
    that the fit is what decides, so the comment that carries them is pinned with them.

    The measured periods are the reason not to refit blindly: the fit is anchored in them (plain/verify step
    periods at rows 1 and 4, production config), and the old anchors were 12-14 % high on their ratios. If a
    refit lands, these assertions are what force the comment (and this file) to be updated with it.
    """
    _, comment = _shipped()
    for phrase in (
        # the role: the fit is the whole decision, and no measurement reaches it
        "EVERYTHING THE DRAFT DECISION READS",
        "REPLACED BY THEM",
        "THE UNIT IS NOW A RATIO QUESTION",
        # the measured periods the fit is anchored in
        "14.23",
        "28.41",
        "15.13",
        "31.03",
        "26.37",
        "76.24",
        "30.23",
        "86.47",
        # the fitted ratios and the old anchors' ratios
        "2.011",
        "2.855",
        "2.229",
        "3.206",
        "12-14 %",
        # MARGIN 1.0, prior 0.0 and the probe constants
        "MARGIN` is now 1.0",
        "prior is 0.0",
        "PROBE_FIRST = 8",
        "PROBE_SHARE = 2 %",
        # the throughput numbers that motivated the refit
        "67 vs 69.3 tok/s",
        "148 vs 150.1",
        "22-50 %",
        # the retraction, so the 2x claim cannot come back without a reader meeting the correction
        "overstates a bs1 plain step by 2x",
        "It does not",
        # and the warning that the old mechanism paragraph is history, not a live path
        "Do not read the old gap as a live mechanism",
    ):
        assert phrase in comment, (
            f"{phrase!r} is missing from `draft_step_costs`' comment"
        )
