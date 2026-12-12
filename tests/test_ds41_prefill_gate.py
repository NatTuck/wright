"""The 20k prefill gate's DECISION LOGIC, tested without a device.

WHY THIS FILE EXISTS AT ALL. The gate itself needs four HPU cards and a four-minute model load, so its own
report is the only thing a boot produces -- and a report is exactly the artifact that can look complete while
being blind. Two failure shapes have already happened in this project: an instrument whose summary printed
forty healthy lines that could not be compared to anything, and a gate whose "0 divergences" was a count over
an empty file set. So every judgement the gate makes is a pure function here, and each one is shown to be able
to return the OTHER answer:

  * a synthetic solo/batch mismatch at a decision the reference held by the threshold is a DEFECT;
  * the same mismatch with no reference margin is UNCLASSIFIED -- the goal grants near-tie flips, so an oracle
    is what makes a flip a defect, and without one the finding is "the same request, a different answer";
  * a matching pair produces neither (a detector that always fires is not a detector);
  * a divergence on a decision the reference held by the predeclared margin is a DEFECT, the same divergence
    below it is ALLOWED, and no margin at all is UNCLASSIFIED -- never silently allowed;
  * an empty continuation raises instead of reading as agreement.

The RED demonstration is `test_the_verdict_fires_on_a_synthetic_solo_vs_batch_mismatch_at_a_robust_decision`
against `test_a_mismatch_with_no_reference_margin_is_unclassified_not_a_defect`: the same function over two
inputs that differ in exactly one dimension (whether the reference margin is known), which is the arm shape the
opt manual asks for.
"""

from __future__ import annotations

import pytest

from scripts.prefill_gate import (
    _budget,
    _classify,
    _exhausted,
    _first_divergence,
    _params,
    _reference_ids,
    _reference_margin,
    _row_split,
    _same,
    _top5,
    _verdicts,
)

# The schema `gguf-oracle`'s completed references actually use: `per_step_top5` is a list of
# {"step", "margin_nats", "chosen", "top": [{"id", "logit"}, ...]}. Step 0 is held by 6 nats, step 2 by 0.05.
REFERENCE = {
    "n_predict": 4,
    "results": [
        {
            "id": "p20k_up",
            "generated_tokens": [50010, 50011, 50012, 50013],
            "per_step_top5": [
                {"step": 0, "margin_nats": 6.0, "chosen": 50010,
                 "top": [{"id": 50010, "logit": 20.0}, {"id": 50011, "logit": 14.0}]},
                {"step": 1, "margin_nats": 4.0, "chosen": 50011,
                 "top": [{"id": 50011, "logit": 19.0}, {"id": 50012, "logit": 15.0}]},
                {"step": 2, "margin_nats": 0.05, "chosen": 50012,
                 "top": [{"id": 50012, "logit": 18.0}, {"id": 50013, "logit": 17.95}]},
            ],
        }
    ],
}


def _arm(ids, cached=0, steps=13):
    return {"arm": "x", "cached_tokens": cached, "failure": None, "steps": steps,
            "generated": list(ids), "top5": {}, "top5_steps": 0, "finished_at": None}


def _compare(a_ids, b_ids):
    """The shape `_verdicts` reads, built from two id streams for the SAME request."""
    return {"solo_vs_batch": {"p20k_up": _same(_arm(a_ids), _arm(b_ids), "solo", "batch")}}


def _stable():
    """A solo-repeat control that PASSED: the same request twice in one process agrees."""
    return _same(_arm([50010, 50011]), _arm([50010, 50011]), "solo", "solo2")


# ------------------------------------------------------------------ the id comparison


def test_first_divergence_is_the_first_index_and_none_only_on_equality():
    assert _first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert _first_divergence([1, 2, 3], [1, 9, 3]) == 1
    # a prefix is a divergence at the shorter length, not a match
    assert _first_divergence([1, 2], [1, 2, 3]) == 2
    assert _first_divergence([], []) is None


def test_detects_a_synthetic_solo_vs_batch_mismatch():
    """One id differs: the pair is NOT ok, at that index. The first token still agrees, and that is separate."""
    pair = _same(_arm([50010, 50011, 50012]), _arm([50010, 50011, 50099]), "solo", "batch")
    assert pair["ok"] is False
    assert pair["first_divergence"] == 2
    assert pair["first_token"]["ok"] is True


def test_a_first_token_mismatch_is_caught_by_the_first_token_gate():
    pair = _same(_arm([50010, 1]), _arm([50011, 1]), "solo", "batch")
    assert pair["first_token"]["ok"] is False
    assert pair["first_divergence"] == 0


def test_a_matching_pair_is_a_match():
    solo = _arm([50010, 50011, 50012])
    assert _same(solo, _arm([50010, 50011, 50012]), "solo", "batch")["ok"] is True


# ------------------------------------------------------------------ the oracle comparison


def test_a_robust_divergence_is_a_defect_and_an_indifferent_one_is_not():
    want = REFERENCE["results"][0]["generated_tokens"]
    robust = _classify([50010, 50077], want, "p20k_up", REFERENCE, 2.0)  # index 1: the reference held 4.0
    assert robust["ok"] is False and robust["first_divergence"] == 1
    assert robust["steps"][0]["robust"] is True
    assert robust["verdict"].startswith("DEFECT")

    indifferent = _classify([50010, 50011, 50077], want, "p20k_up", REFERENCE, 2.0)  # index 2: held 0.05
    assert indifferent["ok"] is False and indifferent["steps"][0]["robust"] is False
    assert indifferent["verdict"].startswith("indifference band")


def test_a_divergence_with_no_reference_margin_is_unclassified_not_allowed():
    """The trap: an absent margin is not a small one. A missing diagnostic must be visible."""
    sparse = {"results": [{"id": "p", "generated_tokens": [1, 2, 3, 4],
                           "per_step_top5": [{"step": 0, "margin_nats": 5.0}]}]}
    out = _classify([1, 2, 3, 9], [1, 2, 3, 4], "p", sparse, 2.0)
    assert out["first_divergence"] == 3
    assert out["steps"][0]["reference_margin_nats"] is None
    assert out["steps"][0]["robust"] is None
    assert out["verdict"].startswith("UNCLASSIFIED")


def test_margin_is_read_from_the_real_per_step_top5_schema():
    """The schema the completed references use. Reading only `steps`/`top_logprobs` made every real case
    UNCLASSIFIED -- a gate that answers nothing while looking complete."""
    assert _reference_margin(REFERENCE, "p20k_up", 0) == 6.0
    assert _reference_margin(REFERENCE, "p20k_up", 2) == 0.05
    # steps the reference does not carry, and ids it does not know: None, never 0.0
    assert _reference_margin(REFERENCE, "p20k_up", 3) is None
    assert _reference_margin(REFERENCE, "p20k_up", 99) is None
    assert _reference_margin(REFERENCE, "other", 0) is None
    # a margin derived from a bare top-2 is still readable, and a step with neither is None
    derived = {"results": [{"id": "p", "per_step_top5": [{"step": 0, "top": [[7, -0.5], [8, -2.5]]}]}]}
    assert _reference_margin(derived, "p", 0) == 2.0
    assert _reference_margin({"results": [{"id": "p", "per_step_top5": [{"step": 0}]}]}, "p", 0) is None
    # `step0_top5` is the single-step form the older `reference-greedy.json` carries
    assert _reference_margin({"results": [{"id": "p", "step0_top5": {"margin_nats": 3.5}}]}, "p", 0) == 3.5


def test_reference_ids_absent_is_none_so_the_case_is_reported_unclassified():
    assert _reference_ids(REFERENCE, "p20k_up") == [50010, 50011, 50012, 50013]
    assert _reference_ids(REFERENCE, "missing") is None


# ------------------------------------------------------------------ the verdict


def test_the_verdict_fires_on_a_synthetic_solo_vs_batch_mismatch_at_a_robust_decision():
    """RED, and the acceptance-critical one: a mismatch where the reference held the decision by 6.0 nats."""
    verdicts = _verdicts(_compare([50010, 50011], [50077, 50011]), _stable(), None, REFERENCE, 2.0)
    assert any(v.startswith("DEFECT") and "first token" in v for v in verdicts), verdicts


def test_a_mismatch_with_no_reference_margin_is_unclassified_not_a_defect():
    """The goal grants near-tie flips. Without an oracle there is no margin, so the answer is 'unclassified'."""
    verdicts = _verdicts(_compare([50010, 50011], [50077, 50011]), _stable(), None, None, 2.0)
    assert any(v.startswith("UNCLASSIFIED") for v in verdicts), verdicts
    assert not any(v.startswith("DEFECT") for v in verdicts), verdicts


def test_the_verdict_is_quiet_when_everything_agrees():
    """The other side: a detector that always fires is not a detector either."""
    verdicts = _verdicts(_compare([50010, 50011], [50010, 50011]), _stable(), None, None, 2.0)
    assert not any(v.startswith("DEFECT") for v in verdicts)
    # and with no reference the report says so, rather than implying the model was checked
    assert any(v.startswith("ORACLE SKIPPED") for v in verdicts)


def test_a_non_reproducible_solo_arm_makes_the_comparison_inconclusive_not_a_defect():
    """Without this control, the known cross-request contamination would be read as a batching defect."""
    unstable = _same(_arm([50010]), _arm([50099]), "solo", "solo2")
    verdicts = _verdicts(_compare([50010], [50077]), unstable, None, REFERENCE, 2.0)
    assert any(v.startswith("INCONCLUSIVE") for v in verdicts), verdicts
    assert not any(v.startswith("DEFECT") for v in verdicts), verdicts
    assert any(v.startswith("CONTAMINATION PRESENT") for v in verdicts), verdicts


def test_the_verdict_classifies_an_oracle_divergence_by_the_predeclared_margin():
    want = REFERENCE["results"][0]["generated_tokens"]

    def entry(got):
        return {"p20k_up": {"solo": _classify(got, want, "p20k_up", REFERENCE, 2.0),
                            "batch": _classify(got, want, "p20k_up", REFERENCE, 2.0)}}

    robust = _verdicts(_compare([1], [1]), _stable(), entry([50010, 50077]), REFERENCE, 2.0)
    assert any(v.startswith("DEFECT") for v in robust), robust
    indifferent = _verdicts(_compare([1], [1]), _stable(), entry([50010, 50011, 50077]), REFERENCE, 2.0)
    assert any(v.startswith("ALLOWED") for v in indifferent), indifferent
    assert not any(v.startswith("DEFECT") for v in indifferent), indifferent


# ------------------------------------------------------------------ the harness's own guards


def test_an_empty_continuation_raises_rather_than_reading_as_agreement():
    """The step budget that ran out once left `out` empty and read as 'the engine said nothing'."""
    with pytest.raises(RuntimeError, match="stopped listening"):
        _exhausted("A_solo", [], 24, 20480, 24)
    _exhausted("A_solo", [7], 24, 20480, 24)  # a real token does not raise


def test_the_budget_covers_the_prefill_rows_and_not_only_the_answer():
    """`answer_tokens + 8` was the budget that ran out before the last prefill round of a 102400 prompt."""
    assert _budget(20480, 24) > _budget(2048, 24)
    assert _budget(20480, 24) >= 5 + 24  # five rows at a 4096-token chunk, then the answer
    # a cohort's rows may be served one request at a time, so two requests get more than one request's steps
    assert _budget(20480, 24, requests=2) > _budget(20480, 24, requests=1)


def test_top_k_logprobs_are_off_by_default_because_this_runner_cannot_produce_them():
    """MEASURED at 20,480 tokens: the CP4 sample path fills no `top_*` arrays, so the Engine rejects a request
    that asks for them -- `RuntimeError: runner did not return requested top logprobs` -- and the first gate boot
    died on its first sampled token for that reason. The default must therefore be off, and the report must say
    that Wright-side top-5 is absent rather than leaving an empty list to be read as "no near tie"."""
    default = _params(4)
    assert default.logprobs is False
    assert default.top_logprobs == 0
    asked = _params(4, top5=5)
    assert asked.logprobs is True
    assert asked.top_logprobs == 5


class _Event:
    def __init__(self, logprobs):
        self.logprobs = logprobs


class _Logprobs:
    def __init__(self, top):
        self.top_logprobs = top


def test_top5_is_read_from_the_nested_field_and_absence_is_visible():
    """`event.top_logprobs` does not exist; reading it returned None and recorded 'no top-5' silently."""
    assert _top5(_Event(_Logprobs([(50010, -0.1), (50011, -3.0)]))) == [[50010, -0.1], [50011, -3.0]]
    assert _top5(_Event(None)) == []
    assert _top5(_Event(_Logprobs(None))) == []

    class Wrong:
        top_logprobs = [(1, 0.0)]

    assert _top5(Wrong()) == []


class _Model:
    """Just the two attributes the router needs: the round's TP width and the rank count."""

    cp4_tp = 1024
    nranks = 4


def test_the_row_split_asks_the_models_own_router_and_does_not_reimplement_its_threshold(monkeypatch):
    """The path claim must come from the producer. A gate that re-derived the rule would agree with itself.

    And it must come from the producer the PREFILL USES: `cp4_round()` exists but nothing in the serving path
    calls it, so a split computed from it would describe a function that never runs. `C4.plan_route` is what
    `runner.py:290` calls.

    `CP4_WRITE` is patched to 4096 because that is what it IS in a CP4 boot -- `row_tokens(1024)` -- while
    without `RESIN_DS41_CP4` in the environment it evaluates to `TMAX` (2048) at import. A constant that
    depends on the environment is how a 4096-token chunk was read as 2048 in this very session.
    """
    from resin_models_gaudi.deepseek_v41 import model as _model

    monkeypatch.setattr(_model, "CP4_WRITE", 4096)
    split = _row_split(_Model(), list(range(20480)))
    assert split["chunk"] == 4096
    assert [r["end"] for r in split["rows"]] == [4096, 8192, 12288, 16384, 20480]
    # the first two rows' prompts end at or below `min_prompt` (8192): SELECTION, a choice rather than a
    # fallback. The last three are CP4 rounds.
    assert [r["cp4"] for r in split["rows"]] == [False, False, True, True, True]
    assert split["cp4_rows"] == 3
    assert split["refusals"] == []
    # the LAST row is a round, which is what makes the first generated token a CP4 prefill output
    assert split["rows"][-1]["n_real"] == 4096
    assert split["rows_per_step"] == 1


def test_a_row_the_router_refuses_is_recorded_as_a_refusal_not_as_the_ordinary_path():
    """A refusal means the runner RAISES. Recording it as `cp4: False` would read as a fallback."""
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    # a row LONGER than one round: the Engine caps a prefill row at the round's span, so this is a chunking
    # bug rather than a short row
    rnd, reason = C4.plan_route(1024, 4, 2048, 1, [0], [20480])
    assert rnd is None
    assert reason and "chunking bug" in reason

    # TWO whole rounds in one plan: a round is one row, so the runner would serve both rows row 0's token
    rnd, reason = C4.plan_route(1024, 4, 2048, 2, [8192, 12288], [4096, 4096])
    assert rnd is None
    assert reason and "ONE row" in reason


def test_the_row_split_records_a_failure_instead_of_claiming_a_path(monkeypatch):
    """A diagnostic must never be what fails the run, and a broken router must not read as a clean route."""

    def boom(*args, **kwargs):
        raise RuntimeError("no rounds here")

    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    monkeypatch.setattr(C4, "plan_route", boom)
    split = _row_split(_Model(), [0] * 4096)
    assert split["cp4_rows"] == 0
    assert "no rounds here" in split["rows"][0]["error"]
