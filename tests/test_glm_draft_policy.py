"""The native draft policy (``resin._resin.GlmDraftPolicy``, ``resin_gaudi::draft_choice``) against
``draft_choice.DraftChoice``: the same random traces of decode steps (rows joining and leaving, acceptance, step
times with spikes) give the same decision at every step, in every mode.

And the property both of them now have to have: THE DECISION READS NO MEASUREMENT. The policy used to decide with
each rank's own measured step times, and on a tensor-parallel model that is a rank-local input to a rank-global
decision -- the ranks issued different numbers of collectives and the group deadlocked (a four-card boot wedged
with a 74-collective gap between rank 0 and the rest, and a trace caught one rank deciding ``true`` where three
decided ``false``). Step times are still recorded and reported; they must not move a decision, and the tests here
are what say so.
"""

from __future__ import annotations

import numpy as np
import pytest

from resin_models_gaudi.draft_choice import DraftChoice
from resin_models_gaudi.glm5_3_flash import native
from resin_models_gaudi.glm5_3_flash.model import DECODE_BUCKETS
from resin_models_gaudi.glm5_3_flash.runner import step_cost_terms, step_costs

_resin = pytest.importorskip("resin._resin", reason="the native extension")
pytestmark = pytest.mark.skipif(
    not hasattr(_resin, "GlmDraftPolicy"), reason="the native extension was built without the gaudi feature"
)


def pair(K: int, nranks: int, drafter: bool, group: int, mode: str):
    max_rows = 16 // (K + 1)
    python = DraftChoice(
        K, step_costs(nranks, K, drafter, group), max_rows=max_rows, prior=0.4 * K, buckets=DECODE_BUCKETS,
        mode=mode,
    )  # fmt: skip
    native = _resin.GlmDraftPolicy(
        K, step_cost_terms(nranks, K, drafter, group), max_rows=max_rows, prior=0.4 * K,
        buckets=list(DECODE_BUCKETS), mode=mode,
    )  # fmt: skip
    return python, native


@pytest.mark.parametrize("mode", ["auto", "always", "never"])
@pytest.mark.parametrize(("K", "nranks", "drafter"), [(1, 4, False), (3, 4, False), (3, 8, False), (7, 4, True)])
def test_the_native_policy_decides_as_python(mode: str, K: int, nranks: int, drafter: bool) -> None:
    rng = np.random.default_rng(K * 100 + nranks)
    group = 2 if drafter else 16 // (K + 1)
    python, native = pair(K, nranks, drafter, group, mode)
    live = list(range(4))
    next_id = 4
    mismatches = []
    for i in range(3000):
        if rng.random() < 0.02 and len(live) < 24:  # a row joins
            live.append(next_id)
            next_id += 1
        if rng.random() < 0.02 and len(live) > 1:  # a row leaves
            gone = live.pop(int(rng.integers(len(live))))
            python.forget([gone])
            native.forget([gone])
        rows = live[: int(rng.integers(1, len(live) + 1))]
        a, b = python.speculate(rows), native.speculate(rows)
        if a != b:
            mismatches.append(i)
            continue
        kind = "verify" if a else "plain"
        ms = float(rng.uniform(5, 40)) * (1 + len(rows) / 8)
        if rng.random() < 0.03:
            ms *= 5  # a host stall
        python.measured(kind, len(rows), ms)
        native.measured(kind, len(rows), ms)
        if a:
            # a phase where drafts pay, then one where they do not
            good = (i // 600) % 2 == 0
            accepted = rng.integers(0, K + 1 if good else 1, len(rows))
            own = rng.random(len(rows)) < 0.8
            python.verified(rows, accepted, own)
            native.verified(rows, accepted.tolist(), own.tolist())
    assert not mismatches, f"decisions differ at steps {mismatches[:10]}"
    # THE NATIVE POLICY APPLIES A QUEUED RECORD AT ITS NEXT DECISION, so its acceptance is one record behind
    # until one comes. That is the design -- the drain is the mutation point -- and it means the state is only
    # comparable AT a decision. One more step on BOTH keeps the two in step and drains the queue.
    last = live[:1]
    python.speculate(last)
    native.speculate(last)
    for s in live:
        assert python.acceptance.expected(s) == pytest.approx(native.expected(s), rel=1e-12)


def as_built(K: int = 3, nranks: int = 4):
    """The policy as ``native.build_executor`` and ``GlmExecutor`` make it, with the shape the four-card preset
    uses: 3 drafts a row, 4 rows a step, the ``0.4 * K`` prior."""
    return _resin.GlmDraftPolicy(
        K, step_cost_terms(nranks, K, False, 4), max_rows=4, prior=0.4 * K,
        buckets=list(DECODE_BUCKETS), mode="auto",
    )  # fmt: skip


def test_no_measurement_moves_a_decision() -> None:
    """Two policies as the executor builds them, the same acceptance, and step times that disagree by 6x.

    This is the property the ranks need and the one whose absence wedged a boot: on the pre-fix code the first
    policy (a verify step measured at six times a plain one) stops drafting at bucket 1 while the second (the
    reverse) keeps drafting, so the first assertion fails. A gate that cannot fail on the unfixed code is
    decoration, so this one is written to be the exact negative of the defect.
    """
    quiet = as_built()
    loud = as_built()
    for _ in range(200):
        loud.measured("verify", 1, 60.0)  # six times a plain step
        loud.measured("plain", 1, 10.0)
    decisions = []
    for step in range(300):
        if step % 4 == 0:
            quiet.verified([7], [1], None)
            loud.verified([7], [1], None)
        a, b = quiet.speculate([7]), loud.speculate([7])
        assert a == b, f"a measurement moved the decision at step {step}"
        decisions.append(a)
    assert any(decisions), "neither policy ever drafted: the assertion above would pass on a dead policy"


def test_there_is_no_way_to_share_a_table() -> None:
    """The ranks used to align by sending the first rank's step times to the others (``native._share``,
    ``DraftChoice.set_shared``). Nothing reads a shared table now, so nothing may offer one: a re-introduced
    ``share`` would be plumbing that looks live and is not, which is what the deadlock cost us to find."""
    assert not hasattr(native, "_share")
    assert not hasattr(_resin.GlmDraftPolicy, "sync_due")
    assert not hasattr(_resin.GlmDraftPolicy, "set_shared")
    assert not hasattr(_resin.GlmDraftPolicy, "ms")
    assert not hasattr(DraftChoice, "ms")
