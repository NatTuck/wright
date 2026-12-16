"""The sequence gate's judgement, tested without a device.

WHY. `scripts/prefill_seq.py` runs on four cards and prints one report; this file is where every judgement it
makes is a pure function that can be shown to return the OTHER answer. The warm-prefix rule is the one that
matters most, because its failure mode is silent: identical ids from a COLD cache look exactly like identical ids
from a warm one, and a harness that accepted that would report a pass for a question it never asked.

So each rule has a test that makes it fire and a test that makes it stay quiet:

  * identical ids + non-zero hit            -> PASS
  * identical ids + ZERO hit                -> INCONCLUSIVE (never a pass)
  * DIFFERENT ids + non-zero hit            -> DEFECT, and the verdict names the carrier
  * a hit that is not 256-aligned, or one that leaves nothing to prefill -> INVALID
  * a cut-off or failed arm                 -> INVALID, before any comparison
  * retrieval by EXACT ids                  -> PASS / DEFECT / INCONCLUSIVE at the cap
  * a reference divergence at the first token on a robust decision -> DEFECT; later -> decode; weak -> UNCLASSIFIED
"""

from __future__ import annotations

import re
from pathlib import Path

from scripts.prefill_gate import _row_split
from scripts.prefill_seq import _judge

PROMPT_LENS = {"p": 20480, "q": 20480, "a": 20480, "b": 20480}


def _arm(ids, cached=0, n_predict=None, failure=None, finished_at=None):
    """An arm that COMPLETED by default: `n_predict` defaults to the number of ids it produced, so the only
    truncated arms in these tests are the ones that say so."""
    ids = list(ids)
    n_predict = len(ids) if n_predict is None else n_predict
    return {
        "generated": ids, "cached_tokens": cached, "n": len(ids), "n_predict": n_predict,
        "failure": failure, "finished_at": len(ids) - 1 if finished_at is None and ids else finished_at,
        "eos_at": None, "terminal": bool(len(ids) >= n_predict or finished_at is not None),
        "complete": bool(len(ids) >= n_predict), "steps": 29,
    }


def _records(**named):
    """The shape `run_prefill_seq` actually builds: `members` is a DICT for a batch, and the names live in
    `member_names`. A fixture with a different shape let a key collision through to a boot."""
    out = {}
    for label, rec in named.items():
        if rec.get("kind") == "batch":
            out[label] = {"kind": "batch", "members": rec["members"], "prompt": "p",
                          "member_names": list(rec["members"])}
        else:
            out[label] = dict(rec, kind="single", prompt=rec.get("prompt", "p"), members={},
                              member_names=[rec.get("prompt", "p")])
    return out


def _judge_one(records, requests, notes=None, refs=None, threshold=2.0):
    plan = {"requests": requests}
    return _judge(plan, records, PROMPT_LENS, refs or {}, notes or {}, threshold, lambda ids: "")


def test_identical_ids_with_a_real_hit_pass():
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=20224))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("PASS") and "20224" in v for v in verdicts), verdicts
    assert not any(v.startswith(("DEFECT", "INCONCLUSIVE", "INVALID")) for v in verdicts), verdicts


def test_identical_ids_with_a_ZERO_hit_are_inconclusive_not_a_pass():
    """THE FALSE PASS: a cold cache and a warm one give the same ids, and only the count tells them apart."""
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=0))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("INCONCLUSIVE") and "NOT reused" in v for v in verdicts), verdicts
    assert not any(v.startswith("PASS") for v in verdicts), verdicts


def test_different_ids_with_a_non_zero_hit_name_the_carrier():
    """The most informative outcome the gate can produce: the planner named a prefix and the answer changed."""
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 9, 3], cached=20224))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("DEFECT") and "localizes the carrier" in v for v in verdicts), verdicts


def test_a_hit_that_cannot_be_a_prefix_reuse_is_invalid():
    """`cached_tokens` is a block-table match, so it must be 256-aligned and must leave a token to prefill."""
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=100))  # not a multiple of 256
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("INVALID") and "multiple of 256" in v for v in verdicts), verdicts

    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=20480))  # the whole prompt
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("INVALID") for v in verdicts), verdicts


def test_a_cut_off_or_failed_arm_is_invalid_before_any_comparison():
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=20224, failure="boom"))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("INVALID") and "boom" in v for v in verdicts), verdicts

    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=20224, n_predict=24, finished_at=None))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold"},
    ])
    assert any(v.startswith("INVALID") and "cut-off" in v for v in verdicts), verdicts


def test_retrieval_by_exact_ids_pass_defect_and_cap():
    notes = {"p#expect": [[10, 11, 12], [99, 10, 11, 12]]}
    recs = _records(hit=_arm([10, 11, 12] + [0] * 21))
    _, verdicts = _judge_one(recs, [{"label": "hit", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("PASS") for v in verdicts), verdicts

    recs = _records(hit=_arm([99, 10, 11, 12] + [0] * 20))
    _, verdicts = _judge_one(recs, [{"label": "hit", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("PASS") for v in verdicts), verdicts  # the declared alternate form

    # a full-budget miss is a DEFECT; a miss short of the cap is INCONCLUSIVE
    recs = _records(miss=_arm([7] * 24))
    _, verdicts = _judge_one(recs, [{"label": "miss", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("DEFECT") for v in verdicts), verdicts

    ran_out = _arm([7] * 5, n_predict=24)
    ran_out["finished_at"] = None  # no finished event: the budget ran out
    ran_out["terminal"] = False
    recs = _records(short=ran_out)
    _, verdicts = _judge_one(recs, [{"label": "short", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("INCONCLUSIVE") for v in verdicts), verdicts


def test_a_mid_answer_divergence_is_distinguished_from_no_retrieval_at_all():
    notes = {"p#expect": [[10, 11, 12]]}
    recs = _records(mid=_arm([10, 11, 77] + [0] * 21))
    _, verdicts = _judge_one(recs, [{"label": "mid", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any("CODE PREFIX matched" in v for v in verdicts), verdicts


def test_reference_divergence_is_classified_by_its_margin_and_by_where_it_lands():
    ref = {"results": [{"id": "p", "generated_tokens": [1, 2, 3] + [0] * 21,
                        "per_step_top5": [{"step": 0, "margin_nats": 6.0}]}]}
    recs = _records(first=_arm([9, 2, 3] + [0] * 21))
    _, verdicts = _judge_one(recs, [{"label": "first", "suite": "s", "prompt": "p", "kind": "single"}],
                             refs={"s": ref})
    assert any(v.startswith("DEFECT") and "FIRST token" in v for v in verdicts), verdicts

    recs = _records(late=_arm([1, 2, 9] + [0] * 21))
    _, verdicts = _judge_one(recs, [{"label": "late", "suite": "s", "prompt": "p", "kind": "single"}],
                             refs={"s": ref})
    assert any(v.startswith("UNCLASSIFIED") and "decode" in v for v in verdicts), verdicts

    recs = _records(ok=_arm([1, 2, 3] + [0] * 21))
    _, verdicts = _judge_one(recs, [{"label": "ok", "suite": "s", "prompt": "p", "kind": "single"}],
                             refs={"s": ref})
    assert any(v.startswith("PASS") and "matches the reference" in v for v in verdicts), verdicts


def test_the_route_at_217k_comes_from_the_router_not_from_a_docstring(monkeypatch):
    """217,000 tokens: 53 ROWS is arithmetic; how many are CP4 ROUNDS is the router's answer, and only its.

    Whether a row is a round is the router's answer: a row is one when its prompt is at least `CP4_MIN_TOKENS`
    (2,048) long and its length is at least `CP4_MIN_ROUND_TOKENS` (2,048). At 217,000 tokens every one of the 53
    rows qualifies -- the 4,008-token tail included -- so here the count and the rounds coincide; at the old
    8,192 threshold the first two rows were ordinary, which is what "53 rows is not 53 rounds" was about. This
    pins the real split and fails if either the chunking or the thresholds move.
    """
    from resin_models_gaudi.deepseek_v41 import model as _model

    monkeypatch.setattr(_model, "CP4_WRITE", 4096)  # what it is in a CP4 boot: row_tokens(CP4_TP)

    class _M:
        cp4_tp = 1024
        nranks = 4

    split = _row_split(_M(), list(range(217000)))
    assert split["chunk"] == 4096
    assert len(split["rows"]) == 53, len(split["rows"])
    assert [r["end"] for r in split["rows"][:3]] == [4096, 8192, 12288]
    assert split["rows"][-1]["end"] == 217000
    assert split["rows"][-1]["length"] == 4008
    # EVERY row is a round: each ends at or above `min_prompt` (2,048) and each is at least
    # `CP4_MIN_ROUND_TOKENS` (2,048) long -- the 4,008-token tail included. At the old 8,192 threshold the
    # first two rows were ordinary by selection.
    assert split["rows"][0]["cp4"] is True
    assert split["rows"][1]["cp4"] is True
    assert split["cp4_rows"] == 53, split["cp4_rows"]
    assert split["refusals"] == []
    assert split["rows"][-1]["cp4"] is True


def test_a_batch_member_is_compared_against_ITS_OWN_cold_arm():
    """The second half of the same bug: `compare_with` alone compared batch member B against A's ids, because
    `ids_of` ignores `member` for a single record. `compare_with_map` is what makes the baseline per member."""
    recs = _records(
        a_cold=_arm([1, 2, 3]),
        b_cold=_arm([7, 8, 9]),
        ab={"kind": "batch", "members": {"a": _arm([1, 2, 3], cached=2048),
                                        "b": _arm([7, 8, 9], cached=20224)}},
    )
    _, verdicts = _judge_one(recs, [
        {"label": "a_cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "b_cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "ab", "suite": "s", "batch": ["a", "b"], "kind": "batch_warm",
         "compare_with_map": {"a": "a_cold", "b": "b_cold"}},
    ])
    assert not any(v.startswith("DEFECT") for v in verdicts), verdicts
    assert sum(1 for v in verdicts if v.startswith("PASS")) == 2, verdicts


def test_the_record_shape_the_runner_builds_is_what_the_judge_reads():
    """A batch record's `members` is a dict and its names are `member_names`; indexing the dict by name must
    work and the names must not be stored in the same key. This is the exact crash the reviewer found."""
    recs = _records(ab={"kind": "batch", "members": {"a": _arm([1]), "b": _arm([2])}})
    rec = recs["ab"]
    assert isinstance(rec["members"], dict)
    assert rec["member_names"] == ["a", "b"]
    assert rec["members"]["a"]["generated"] == [1]
    _, verdicts = _judge_one(recs, [{"label": "ab", "suite": "s", "batch": ["a", "b"], "kind": "single"}])
    assert not any(v.startswith("INVALID") for v in verdicts), verdicts


# ------------------------------------------------------------------ the expected-hit rules (review 2-6)

def _warm_pair(cached, expect=None, kind="warm"):
    recs = _records(cold=_arm([1, 2, 3]), warm=_arm([1, 2, 3], cached=cached))
    req = [{"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
           {"label": "warm", "suite": "s", "prompt": "p", "kind": kind, "compare_with": "cold"}]
    if expect is not None:
        req[1]["expect_hit_min"] = expect
    return _judge_one(recs, req)


def test_a_partial_hit_is_inconclusive_not_a_pass():
    """256 cached tokens of a 20,480-token prompt is a hit that proves almost nothing about prefix reuse."""
    _, verdicts = _warm_pair(256)
    assert any(v.startswith("INCONCLUSIVE") and "below the" in v for v in verdicts), verdicts
    # NO PASS THAT CLAIMS PREFIX REUSE: the id-stability line is allowed and is labelled as such, the
    # cache-claim PASS is not.
    assert not any(v.startswith("PASS:") for v in verdicts), verdicts


def test_a_declared_floor_is_what_the_arm_must_reach():
    _, verdicts = _warm_pair(512, expect=512)
    assert any(v.startswith("PASS") for v in verdicts), verdicts
    _, verdicts = _warm_pair(256, expect=512)
    assert any(v.startswith("INCONCLUSIVE") for v in verdicts), verdicts


def test_a_cold_arm_that_reports_a_hit_is_invalid():
    """If the clear did not take, the baseline is not a baseline."""
    recs = _records(cold=_arm([1, 2, 3], cached=256))
    _, verdicts = _judge_one(recs, [{"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"}])
    assert any(v.startswith("INVALID") and "clear did not take" in v for v in verdicts), verdicts


def test_a_cleared_mixed_control_is_a_cold_identity_control_not_a_warm_miss():
    """It exists to show the ids are stable WITHOUT the cache, so a zero hit must not make it INCONCLUSIVE."""
    recs = _records(cold=_arm([1, 2, 3]), again=_arm([1, 2, 3], cached=0))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "again", "suite": "s", "prompt": "p", "kind": "mixed_cleared", "compare_with": "cold"},
    ])
    assert any(v.startswith("PASS") and "cache cleared" in v for v in verdicts), verdicts
    assert not any(v.startswith("INCONCLUSIVE") for v in verdicts), verdicts


def test_an_eos_completed_retrieval_miss_is_a_defect_and_a_truncated_one_is_inconclusive():
    notes = {"p#expect": [[10, 11, 12]]}
    # stopped on its own after 5 tokens: a completed answer without the key -> DEFECT
    recs = _records(m=_arm([7] * 5, n_predict=32, finished_at=4))
    _, verdicts = _judge_one(recs, [{"label": "m", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("DEFECT") and "finished on its own" in v for v in verdicts), verdicts
    # ran out of budget: INCONCLUSIVE, and the message quotes a NUMBER of tokens, not a bool
    truncated = _arm([7] * 5, n_predict=32)
    truncated["finished_at"] = None
    truncated["terminal"] = False
    recs = _records(m=truncated)
    _, verdicts = _judge_one(recs, [{"label": "m", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("INCONCLUSIVE") and "27 token(s) short" in v for v in verdicts), verdicts


def test_a_member_missing_from_the_reference_is_reported_id_only():
    ref = {"results": [{"id": "other", "generated_tokens": [1],
                        "per_step_top5": [{"step": 0, "margin_nats": 6.0}]}]}
    recs = _records(a=_arm([1, 2, 3]))
    _, verdicts = _judge_one(recs, [{"label": "a", "suite": "s", "prompt": "p", "kind": "single"}],
                             refs={"s": ref})
    assert any(v.startswith("UNCLASSIFIED") and "ID-ONLY" in v for v in verdicts), verdicts


# ------------------------------------------------------------------ the four preflight NO-GO cases

def test_a_failed_retrieval_arm_cannot_pass():
    """A failure is not a result: the comparability gate must run BEFORE the retrieval branch. It used to run
    after it, so an arm with `failure="boom"` and the expected ids reported PASS."""
    notes = {"p#expect": [[10, 11, 12]]}
    recs = _records(x=_arm([10, 11, 12] + [0] * 21, failure="boom"))
    _, verdicts = _judge_one(recs, [{"label": "x", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("INVALID") and "boom" in v for v in verdicts), verdicts
    assert not any(v.startswith("PASS") for v in verdicts), verdicts


def test_a_cleared_control_that_reports_a_hit_is_invalid():
    """A cleared arm reporting a hit means the clear did not take, so it is not the control it claims to be."""
    recs = _records(cold=_arm([1, 2, 3]), again=_arm([1, 2, 3], cached=256))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "again", "suite": "s", "prompt": "p", "kind": "mixed_cleared", "compare_with": "cold"},
    ])
    assert any(v.startswith("INVALID") and "clear did not take" in v for v in verdicts), verdicts
    assert not any(v.startswith("PASS") for v in verdicts), verdicts


def test_mixed_and_batch_warm_arms_need_a_real_hit_too():
    """The 256-hit false pass was still open for `mixed` and `batch_warm`, which declared no floor."""
    for kind in ("mixed", "batch_warm"):
        recs = _records(cold=_arm([1, 2, 3]), again=_arm([1, 2, 3], cached=256))
        _, verdicts = _judge_one(recs, [
            {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
            {"label": "again", "suite": "s", "prompt": "p", "kind": kind, "compare_with": "cold"},
        ])
        assert any(v.startswith("INCONCLUSIVE") and "below the" in v for v in verdicts), (kind, verdicts)
        assert not any(v.startswith("PASS:") for v in verdicts), (kind, verdicts)


def test_a_key_only_retrieval_arm_does_not_crash_and_reports_truncation():
    """`truncated` was defined only in the exact-ids branch and read in the key branch, so a key-only arm raised
    UnboundLocalError. The key branch must also quote a NUMBER of tokens."""
    notes = {"p#key": "ZQ7X-4412"}
    truncated = _arm([7] * 5, n_predict=32)
    truncated["finished_at"] = None
    truncated["terminal"] = False
    recs = _records(x=truncated)
    _, verdicts = _judge_one(recs, [{"label": "x", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("INCONCLUSIVE") and "27 token(s) short" in v for v in verdicts), verdicts

    stopped = _arm([7] * 5, n_predict=32)
    recs = _records(x=stopped)
    _, verdicts = _judge_one(recs, [{"label": "x", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("DEFECT") and "finished on its own" in v for v in verdicts), verdicts


def test_a_retrieval_arm_still_reports_id_stability():
    """Boot 1 hid a real non-determinism because the retrieval branch returned before the identity check: the
    same prompt gave two different continuations in one process and the report said nothing about it."""
    notes = {"p#key": "ZQ7X-4412"}
    recs = _records(cold=_arm([7] * 24), warm=_arm([7, 8] + [0] * 22))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "single"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "single", "compare_with": "cold"},
    ], notes)
    assert any(v.startswith("DEFECT") and "diverge at 1" in v for v in verdicts), verdicts


def test_a_construction_miss_is_labelled_a_semantic_failure_not_an_implementation_defect():
    """At 217k there is no independent oracle and llama.cpp failed the same design at 20k, so a full-budget miss
    is a statement about the construction and the model's retrieval -- not proof of a Wright bug."""
    notes = {"p#expect": [[10, 11, 12]], "p#label": "construction"}
    recs = _records(x=_arm([7] * 24))
    _, verdicts = _judge_one(recs, [{"label": "x", "suite": "s", "prompt": "p", "kind": "single"}], notes)
    assert any(v.startswith("CONSTRUCTION/SEMANTIC RETRIEVAL FAIL") for v in verdicts), verdicts
    assert not any(v.startswith("DEFECT") for v in verdicts), verdicts


def test_a_warm_RETRIEVAL_arm_is_still_gated_on_its_cache_hit():
    """The 217k verification arm is a retrieval arm, and the retrieval branch used to `continue` past the cache
    validation -- so `expect_hit_min` was enforced for every arm EXCEPT the one the boot was built on. A
    retrieval verdict answers "did the model produce the answer"; it says nothing about prefix reuse."""
    notes = {"p#expect": [[10, 11, 12]]}
    for cached, expect_inconclusive in ((0, "cached_tokens was 0"), (256, "below the")):
        recs = _records(cold=_arm([10, 11, 12] + [0] * 21),
                        warm=_arm([10, 11, 12] + [0] * 21, cached=cached))
        _, verdicts = _judge_one(recs, [
            {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
            {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold",
             "expect_hit_min": 20224},
        ], notes)
        assert any(v.startswith("INCONCLUSIVE") and expect_inconclusive in v for v in verdicts), (cached, verdicts)
        assert not any(v.startswith("PASS:") and "reused" in v for v in verdicts), (cached, verdicts)


def test_a_warm_RETRIEVAL_arm_at_or_above_its_floor_passes_the_cache_claim():
    notes = {"p#expect": [[10, 11, 12]]}
    recs = _records(cold=_arm([10, 11, 12] + [0] * 21),
                    warm=_arm([10, 11, 12] + [0] * 21, cached=20224))
    _, verdicts = _judge_one(recs, [
        {"label": "cold", "suite": "s", "prompt": "p", "kind": "cold"},
        {"label": "warm", "suite": "s", "prompt": "p", "kind": "warm", "compare_with": "cold",
         "expect_hit_min": 20224},
    ], notes)
    assert any(v.startswith("PASS") and "reused 20224" in v for v in verdicts), verdicts


def test_a_shared_arm_with_NO_baseline_still_checks_its_hit():
    """`B_shared` shares the previous request's prefix and has no earlier arm of its own to compare ids with --
    its reference is the baseline. A hit check that lived only inside `if base:` never ran on it, so a zero hit
    would have passed silently."""
    for cached, want in ((0, "cached_tokens=0"), (256, "below the"), (20224, "PASS")):
        recs = _records(shared=_arm([1, 2, 3], cached=cached))
        _, verdicts = _judge_one(recs, [
            {"label": "shared", "suite": "s", "prompt": "p", "kind": "shared", "expect_hit_min": 20224},
        ])
        if want == "PASS":
            assert any(v.startswith("PASS") and "reused 20224" in v for v in verdicts), verdicts
        else:
            assert any(v.startswith("INCONCLUSIVE") and want in v for v in verdicts), (cached, verdicts)
            assert not any(v.startswith("PASS:") for v in verdicts), (cached, verdicts)


def test_the_clear_and_the_cache_stats_reach_the_LOCAL_engine():
    """The live engine is a `DistributedEngine` that does not forward `prefix_cache_stats` or
    `clear_prefix_cache`. Reading the wrapper reported the cache OFF on a run that reused 216,832 tokens, and
    every `clear: true` was a no-op -- which is why "cleared" arms kept their hits. Both must go to `.local`."""
    source = Path("scripts/prefill_seq.py").read_text()
    assert 'local_engine = getattr(engine, "local", engine)' in source
    # the clear
    clear_at = source.index("local_engine.clear_prefix_cache()")
    assert clear_at > 0
    assert not re.search(r"(?<!local_)engine\.clear_prefix_cache\(\)", source), (
        "the clear still goes to the wrapper"
    )
    # the stats
    stats_at = source.index("stats = getattr(local_engine")
    assert stats_at > 0
    assert not re.search(r'stats = getattr\(engine, "prefix_cache_stats"', source), (
        "the stats still read the wrapper"
    )
