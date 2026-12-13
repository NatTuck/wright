"""The DSv4.1 draft policy's step-cost prior: its numbers, the ratio they imply, and the unit they are in.

WHY THIS FILE EXISTS. `draft_step_costs` is the only number in the draft policy that no measurement replaces until
a bucket has a measurement of *each* kind, and it is the number a reader of `draft_step_times` compares against.
It decides three things (`DraftChoice::ms`, `rates`/`speculate`, `probe_after`): a bucket's first step, the mixed
step where one kind is measured and the other is not, and the probe interval. It is also in the wrong UNIT -- it
is fitted to bench STEP times while `ms` returns the measured SPAN -- and that is the kind of fact that gets
"fixed" by refitting it to whatever number is nearest, which would bake a measurement defect into a decision rule.
So the numbers, the ratio, the interval and the unit are pinned here, and a deliberate change has to come through
this file.

WHY A SOURCE GATE AND NOT A CALL. `draft_step_costs` lives in `crates/resin-py/src/gaudi_ds41.rs` (the pyo3
extension): the CPU suite cannot call it, because importing the executor's module is one thing and *constructing*
one needs cards and compiled recipes. So the test reads the three literals out of the function and derives the
prior the way the function does -- three lines of arithmetic, in `_shipped` -- and every assertion below is about
the numbers as shipped, not about a copy of them. The derivation is cross-checked against the Python twin
(`resin_models_gaudi.draft_choice`, which `draft_choice.rs` is a port of) for the two things the twin owns: the
first-step decision and the probe interval.

THE UNITS, since everything below depends on which one a number is in. At bucket 1, 16k, on `a1799e4`:

* this prior (step times, 512k):        plain 16.50, verify 36.77, ratio 2.229
* the run's own steps (TIMINGS lines):  plain 12.90, verify 27.60, ratio 2.140
* the policy's spans (`draft_step_times`): plain 21.45, verify 54.11, ratio 2.523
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
# `draft_step_costs` is called with -- and the acceptance prior the executor passes is `0.4 * k`.
K = 3
GROUP = 8
PRIOR = 0.4 * K
# the two measured pairs the doc comment records, in the order (plain, verify)
STEPS = (12.90, 27.60)
SPANS = (21.45, 54.11)


def _shipped() -> tuple[float, float, str]:
    """(plain_0, plain_row, the function's doc comment) as `draft_step_costs` is written today."""
    lines = SOURCE.read_text().splitlines()
    fn = next(
        i for i, line in enumerate(lines) if line.startswith("fn draft_step_costs(")
    )
    start = fn
    while start > 0 and lines[start - 1].startswith("///"):
        start -= 1
    comment = "\n".join(lines[start:fn])
    body = "\n".join(lines[fn : fn + 12])
    anchors = re.search(r"let plain_row = \(([\d.]+) - ([\d.]+)\) / ([\d.]+);", body)
    assert anchors is not None, f"the anchors are not the form this test reads: {body}"
    high, low, span = (float(group) for group in anchors.groups())
    plain_row = (high - low) / span
    # the two anchors must agree on the low end, or `plain_0` is fitted to a different width-1 step than the
    # slope is: the same literal has to be the one subtracted
    assert f"plain_0: {low:g} - plain_row," in body, body
    assert f"launch_0: {low:g} - plain_row," in body, body
    assert "launch_row: plain_row * (k + 1) as f64," in body, body
    assert "scale: 1.0," in body, body
    assert "group: group.max(1)," in body, body
    return low - plain_row, plain_row, comment


def _costs(plain: float, verify: float) -> StepCosts:
    """A `StepCosts` whose fit is one plain value and one verify value, for any rows (the unit probes)."""
    return StepCosts(plain=lambda _rows: plain, verify=lambda _rows: verify)


def _prior() -> StepCosts:
    """The shipped prior, as `draft_step_costs` computes it (`scale` 1.0, one launch up to `group` rows)."""
    plain_0, plain_row, _ = _shipped()

    def plain(rows: int) -> float:
        return plain_0 + plain_row * rows

    def verify(rows: int) -> float:
        launches = math.ceil(rows / GROUP)
        return float(launches) * (plain_0 + plain_row * (K + 1) * min(rows, GROUP))

    return StepCosts(plain=plain, verify=verify)


def _policy(costs: StepCosts) -> DraftChoice:
    return DraftChoice(K, costs, max_rows=GROUP, prior=PRIOR, buckets=(1, 2, 4, 8))


def test_the_prior_is_the_two_anchors_and_the_column_model():
    """16.50 / 36.77 at bucket 1, and `verify(rows) == plain(rows * (k + 1))` exactly below `group`."""
    costs = _prior()
    assert costs.plain(1) == pytest.approx(16.5)
    assert costs.verify(1) == pytest.approx(36.77142857142857)
    # the shape: a verify step costs a plain step of `k + 1` times the columns, at every bucket up to `group`.
    # An edit that breaks this is not a refit, it is a different cost model.
    for rows in (1, 2, 4, 8):
        assert costs.verify(rows) == pytest.approx(costs.plain(rows * (K + 1)))
    # above `group` a verify step is `launches` launches of `group` rows, each the plain cost of `(k + 1) * group`
    # columns -- so the intercept is paid once a launch. DSv4.1's `DSPARK_ROWS` is 8 = `group`, so `launches` is
    # always 1 for this model and this branch never runs here; it is pinned because a model that drafts on more
    # rows than `group` would read it.
    assert costs.verify(16) == pytest.approx(2 * costs.plain((K + 1) * GROUP))


def test_the_ratio_is_what_decides_a_buckets_first_step():
    """2.229 against a 2.42 break-even, and the same comparison in the other two units says something else."""
    costs = _prior()
    ratio = costs.verify(1) / costs.plain(1)
    assert ratio == pytest.approx(2.2285714285714286)
    # the policy's own first-step test: tokens (1 + the 0.4*k prior) times MARGIN against the ratio
    assert (1 + PRIOR) * DraftChoice.MARGIN == pytest.approx(2.42)
    # THE PRIOR DRAFTS: 2.42 / 2.229 = 1.086
    assert _policy(costs).speculate([7]) is True
    # AND SO DO THE MEASURED STEPS: 2.42 / 2.140 = 1.131
    assert _policy(_costs(*STEPS)).speculate([7]) is True
    # AND THE SPANS DO NOT: 2.42 / 2.523 = 0.959 -- the bias, not the fit, is what would turn drafting off
    assert _policy(_costs(*SPANS)).speculate([7]) is False


def test_the_probe_interval_the_prior_implies():
    """27 plain steps at this ratio, 50 at the span's: the same unit gap, in the probe cadence."""
    assert _policy(_prior()).probe_after([7]) == 27
    assert _policy(_costs(*SPANS)).probe_after([7]) == 50
    # a bucket whose ratio is at or above 1 + k cannot probe at all, whatever its acceptance
    assert _policy(_costs(1.0, 4.0)).probe_after([7]) == math.inf


def test_the_doc_comment_records_the_unit_and_both_measured_pairs():
    """The numbers mean nothing without the unit, so the comment that carries them is pinned with them.

    The pairs are the reason not to refit: the prior is in step times, `ms` is in spans, and the doc says which
    is which and why the span is the outlier. If a refit lands, these assertions are what force the comment (and
    this file) to be updated with it.
    """
    _, _, comment = _shipped()
    for phrase in (
        "THE UNIT IS THE MEASURED SPAN",
        "16.50",
        "36.77",
        "2.229",
        "12.90",
        "27.60",
        "2.140",
        "21.45",
        "54.11",
        "2.523",
        # the retraction, so the 2x claim cannot come back without a reader meeting the correction
        "overstates a bs1 plain step by 2x",
        "It does not",
    ):
        assert phrase in comment, (
            f"{phrase!r} is missing from `draft_step_costs`' comment"
        )
