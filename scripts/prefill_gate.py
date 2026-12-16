"""The 20k PREFILL correctness gate: solo vs batch-2 equality, and the oracle on the first token.

WHY THIS GATE AND NOT ANOTHER ONE. Every gate in this tree until now ran at 64 tokens (the alignment check) or
on prompts under 8192 tokens (the whole oracle set), i.e. on the ORDINARY full-layer path only. The product
serves 20k+ prompts, and above the CP4 threshold the last prefill rows are CP4 rounds. So the shape that ships
was the shape nothing gated. This mode takes two 20,480-token prompts -- one shared 20,434-token prefix (the
first index at which `prompts-20k.json`'s two id lists differ, measured from the file and not from the
description of it: an earlier report of 20,431 was 3 tokens out), two distinct 46-token continuations -- and
asks the three questions that a serving config can actually fail:

  1. PREFILL CORRECTNESS, DIRECTLY: the FIRST generated token is the argmax over the prefill's last position, so
     it is the prefill's own output. It is compared against the independent reference's first token, on the
     decisions whose reference margin clears the predeclared threshold. This is the primary number.
  2. SOLO vs BATCH-2: the same request, alone and in a batch of two, must produce the same ids. Batch-2 changes
     the row layout the prefill runs at (two requests share a step), so a difference is a real defect -- but
     only where the reference margin says the decision is robust, and only if the same request twice in one
     process agrees (see arm A2: without that control, the known cross-request contamination is
     indistinguishable from a batching defect).
  3. LATER TOKENS, KEPT PREFILL-VISIBLE: a 24-token greedy continuation is mostly DECODE, and a divergence at
     token 7 is not evidence about the prefill. `RESIN_PREFILL_GATE_TF=K` walks the reference's own first K
     tokens as a growing PREFILL (prompt + reference[:k], one token out) in solo and in batch-2, so positions
     1..K-1 are decided by a 20k prefill rather than by a decode chain.

WHAT IT DELIBERATELY DOES NOT DO. No tensor dump, no arena zeroing, no scratch poisoning, no per-layer capture,
and `RESIN_DS41_CP4_DEBUG` off: the primary run is the production configuration, because a gate that measures a
debug configuration measures a configuration. Prefix caching stays ENABLED (it is mandatory in the product), and
every request reports `cached_tokens` so a prefix-cache hit can never be mistaken for a prefill.

PATHS AND COUNTS ARE RECORDED, NOT ASSUMED. A false pass here has two shapes: an empty continuation read as
agreement, and a run that never entered CP4 read as "CP4 is correct". So the report carries, per prompt, the row
split and -- for each row -- whether the MODEL's own `cp4_round()` returns a round (the producer's decision, not
a reimplementation of its threshold); and per arm the number of `engine.step()` calls actually taken, the ids,
the per-step top-5, and the lease's `failure`. A budget that runs out raises; it never returns an empty list.

REFERENCE SCHEMA (the interface agreed with `gguf-oracle`), tolerant to either shape:

    {"n_predict": 24,
     "results": [{"id": "p20k_up",
                  "generated_tokens": [ids...],
                  "steps": [{"top": [[id, logit_or_logprob], ...], "margin_nats": f}, ...]}]}

`steps[i].margin_nats` is the reference's own top1-top2 gap at the step that produced token i; a prompt whose
margins never reach the threshold is usable as an id reference but not as a margin-gated test, and this mode
says so instead of widening the tolerance.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

EOS = 1
DEFAULT_MARGIN = 2.0


def _top5(event) -> list[list[float]]:
    """The step's top-5, read from `event.logprobs.top_logprobs`.

    `event.top_logprobs` does not exist. Reading the wrong attribute returns None, which an earlier mode
    silently recorded as "no top-5" -- so the one diagnostic the near-tie allowance needs was empty while the
    run looked complete. A missing list is returned as `[]` and the report counts how many steps had one.
    """
    lp = getattr(event, "logprobs", None)
    return [[int(pair[0]), float(pair[1])] for pair in (getattr(lp, "top_logprobs", None) or [])]


def _params(n_predict: int, eos: int | None = EOS, top5: int = 0):
    """The sampling parameters, with top-k logprobs OPTIONAL and OFF by default.

    `top_logprobs > 0` is not a free diagnostic on this runner: the DeepSeek-V4.1 CP4 sample path returns
    `ForwardOutput(token_ids, logprobs, logprob_indptr)` and never fills `top_indptr`/`top_token_ids`/
    `top_logprobs`, so the Engine's own validation (`crates/resin-py/src/lib.rs:2231`) rejects the request with
    `runner did not return requested top logprobs` -- measured, on the first sampled token of a 20,480-token
    prompt, after three CP4 rounds had completed. The ordinary path computes top-k host-side
    (`resin/backend/sampling.py:format_output`), which is why every earlier gate at <= 8192 tokens could read
    it. The acceptance criterion here does not need Wright's top-5 (the reference's margins classify a
    divergence), so the default is off and the report states that it was off and why.
    """
    from resin._resin import SamplingParams

    return SamplingParams(
        max_output_tokens=n_predict,
        temperature=0.0,
        stop_token_ids=[] if eos is None else [eos],
        logprobs=top5 > 0,
        top_logprobs=top5,
    )


def _budget(prompt_tokens: int, n_predict: int, requests: int = 1) -> int:
    """Steps a run needs: one a prefill ROW, then one a generated token -- BOTH multiplied by the cohort.

    `answer_tokens + 8` was the budget that once ran out before the last prefill round, leaving `out` empty and
    reading as "the engine said nothing". Sized from the chunk here, and multiplied by the request count
    because a cohort is served one request at a time in BOTH phases: the rows, and the generated tokens too.
    MEASURED on the 20k CP4 pool probe: the 2-request cohort's 42 steps (`rounds*2 + n_predict + 8`, i.e. only
    the prefill rows doubled) yielded 24 + 18 tokens -- one a step, not two -- so the second request was cut
    six tokens short and the arm read INVALID. Doubling the token phase too is `(rounds + n_predict) * n`.
    """
    chunk = 4096
    try:
        from resin_models_gaudi.deepseek_v41 import cp4 as _C4
        from resin_models_gaudi.deepseek_v41.model import TMAX as _TMAX

        chunk = _C4.row_tokens(_C4.TP) if _C4.enabled(4) else _TMAX
    except Exception:  # noqa: BLE001 - the budget must not be what fails the run
        pass
    rounds = -(-prompt_tokens // max(1, chunk))
    return (rounds + n_predict) * max(1, requests) + 8


def _exhausted(name: str, out: list, steps: int, prompt_tokens: int, n_predict: int) -> None:
    """A budget that ran out is an ERROR, never an empty continuation."""
    if not out:
        raise RuntimeError(
            f"arm {name}: the step budget ({steps}) ran out with no token sampled after {prompt_tokens} "
            f"prompt tokens and a cap of {n_predict}. An empty continuation means the harness stopped "
            f"listening, not that the engine said nothing"
        )


def _run_one(engine, name: str, prompt_ids, n_predict: int, eos: int | None = EOS, top5: int = 0) -> dict:
    """One request, alone. Records the ids, the per-step top-5 and the steps actually taken."""
    lease = engine.submit(list(prompt_ids), sampling_params=_params(n_predict, eos, top5))
    want = getattr(lease, "request_id", None)
    out: list[int] = []
    tops: dict[int, list] = {}
    finished_at = None
    steps = 0
    budget = _budget(len(prompt_ids), n_predict)
    for _ in range(budget):
        steps += 1
        for event in engine.step():
            if want is not None and event.request_id != want:
                continue
            tops[len(out)] = _top5(event)
            out.append(int(event.token_id))
            if getattr(event, "finished", False) and finished_at is None:
                finished_at = len(out) - 1
        if len(out) >= n_predict or finished_at is not None:
            break
    _exhausted(name, out, steps, len(prompt_ids), n_predict)
    if getattr(engine, "cancel", None) is not None and not getattr(lease, "done", True):
        try:
            engine.cancel(lease)
        except Exception:  # noqa: BLE001 - a finished request has nothing to cancel
            pass
    return _arm_record(name, lease, steps, out, tops, finished_at, n_predict)


def _arm_record(name, lease, steps, out, tops, finished_at, n_predict) -> dict:
    """One arm's record, WITH the terminal facts a comparison needs to refuse a false pass.

    `terminal` is the important one. An arm that stopped without a `finished` event and produced fewer than
    `n_predict` tokens did not answer the question -- it was cut off -- and two cut-off arms with the same
    prefix would otherwise compare EQUAL and read as agreement. `failure` is the other half: a failed request's
    short answer is not a shorter answer.
    """
    eos_at = out.index(EOS) if EOS in out else None
    return {
        "arm": name,
        "cached_tokens": int(getattr(lease, "cached_tokens", 0)),
        "failure": getattr(lease, "failure", None),
        "steps": steps,
        "generated": out,
        "n": len(out),
        "n_predict": n_predict,
        "top5": {str(k): v for k, v in tops.items()},
        "top5_steps": sum(1 for v in tops.values() if v),
        "finished_at": finished_at,
        "eos_at": eos_at,
        "terminal": bool(len(out) >= n_predict or finished_at is not None),
        "complete": bool(len(out) >= n_predict),
    }


def _invalid(arm: dict) -> str | None:
    """Why this arm cannot be compared at all, or None. A precondition failure is INCONCLUSIVE, never a
    negative: the opt manual's rule, and the reason two equally-truncated arms must not read as a match."""
    if arm.get("failure"):
        return f"the request failed: {arm['failure']}"
    if not arm.get("terminal"):
        return (
            f"the arm stopped after {arm.get('n')} of {arm.get('n_predict')} tokens with no finished event: "
            f"a cut-off arm is not a short answer"
        )
    return None


def _run_batch(engine, names: list[str], prompts: dict[str, list[int]], n_predict: int,
               eos: int | None = EOS, top5: int = 0) -> dict[str, dict]:
    """Every request submitted BEFORE the first step, then stepped together.

    Submitted before the first step on purpose: admission happens at `submit`, so with the prefix cache cleared
    beforehand every request in the cohort is admitted against an empty cache and each reports
    `cached_tokens == 0`. A cohort where the second request instead reuses the first's prefix is a different
    measurement (that is what arm `AB` is for when the cache is NOT cleared), and mixing the two would make the
    solo-vs-batch comparison uninterpretable.
    """
    leases = {}
    for name in names:
        leases[name] = engine.submit(list(prompts[name]), sampling_params=_params(n_predict, eos, top5))
    by_id = {}
    for name, lease in leases.items():
        rid = getattr(lease, "request_id", None)
        if rid is not None:
            by_id[rid] = name
    out: dict[str, list[int]] = {name: [] for name in names}
    tops: dict[str, dict[int, list]] = {name: {} for name in names}
    finished_at: dict[str, int | None] = {name: None for name in names}
    steps = 0
    widest = max(len(prompts[name]) for name in names)
    budget = _budget(widest, n_predict, requests=len(names))
    for _ in range(budget):
        steps += 1
        for event in engine.step():
            name = by_id.get(event.request_id)
            if name is None:
                continue
            tops[name][len(out[name])] = _top5(event)
            out[name].append(int(event.token_id))
            if getattr(event, "finished", False) and finished_at[name] is None:
                finished_at[name] = len(out[name]) - 1
        if all(len(out[name]) >= n_predict or finished_at[name] is not None for name in names):
            break
    for name in names:
        _exhausted(name, out[name], steps, len(prompts[name]), n_predict)
        if getattr(engine, "cancel", None) is not None and not getattr(leases[name], "done", True):
            try:
                engine.cancel(leases[name])
            except Exception:  # noqa: BLE001
                pass
    return {
        name: _arm_record(
            f"{'+'.join(names)}_batch", leases[name], steps, out[name], tops[name], finished_at[name],
            n_predict,
        )
        for name in names
    }


def _clear(engine) -> None:
    """Empty the prefix cache so an arm is a fresh prefill rather than a cache hit.

    The cache itself stays ENABLED -- it is mandatory in the product and a gate that disabled it would measure a
    configuration nobody serves. Clearing between arms only removes the ORDER dependence, and every arm reports
    its own `cached_tokens` so a hit is visible rather than assumed away.
    """
    clear = getattr(engine, "clear_prefix_cache", None)
    if clear is None:
        # `DistributedEngine` (the multi-card harness's engine) does not forward this call; the cache lives in
        # the driver's own `Engine`, which it exposes as `local`. Without this the clear was a SILENT no-op and
        # every arm after the first ran as a 16,384-token cache hit (its own `cached_tokens` said so) instead of
        # the fresh prefill its name claims -- and `A_solo` (cold) was compared against `A_solo2` (a hit).
        clear = getattr(getattr(engine, "local", None), "clear_prefix_cache", None)
    if clear is None:
        print(
            "[pgate] WARNING: this engine exposes no clear_prefix_cache, so the prefix cache is NOT cleared "
            "between arms: an arm after the first may be a cache hit (see its cached_tokens)",
            flush=True,
        )
        return
    clear()


def _row_split(model, tokens: list[int]) -> dict:
    """The rows this prompt is served as, and where the MODEL's own router sends each one.

    `cp4_round()` would be the obvious call and it is the WRONG one: nothing in the serving path calls it, so a
    split computed from it would be a prediction about a function that never runs. The router the prefill
    actually goes through is `C4.plan_route` (runner.py:290), which calls `selected`/`plan_round` and returns
    the round itself, so the decision, the reason and the round cannot disagree. It is called here exactly as
    the runner calls it -- ONE ROW per plan, because a CP4 round is one row and the runner declares
    `prefill_rows_per_step=1`, which makes the scheduler truncate a prefill cohort to a single row -- and with
    the model's ROUND GEOMETRIES (`C4.round_tps`), so a 2,048-token row reports the `tp = 512` round it takes.

    THE SPLIT ITSELF IS NOMINAL (`chunk` tokens a row, then the remainder). Since the chunker merges a ragged
    tail into the row that can carry it (`crates/resin-core/src/planning.rs`), that IS the Engine's own split
    for the production layout (`replay_suffix_tokens = 0`): 20,480 -> [4096 x 5], 14,336 -> [4096 x 3, 2048].
    """
    try:
        from resin_models_gaudi.deepseek_v41 import cp4 as _C4
        from resin_models_gaudi.deepseek_v41.model import TMAX as _TMAX
    except Exception as error:  # noqa: BLE001 - a diagnostic must not be what fails the run
        return {"error": str(error), "rows": [], "cp4_rows": 0}
    _nranks = int(getattr(model, "nranks", 4) or 4)
    try:
        chunk = _C4.row_tokens(_C4.TP) if _C4.enabled(_nranks) else _TMAX
    except Exception as error:  # noqa: BLE001 - a diagnostic must not be what fails the run
        return {"error": str(error), "rows": [], "cp4_rows": 0}
    tp = _C4.round_tps(model)
    ranks = int(getattr(model, "nranks", 0) or 0)
    rows = []
    cursor = 0
    while cursor < len(tokens):
        length = min(chunk, len(tokens) - cursor)
        end = cursor + length
        row = {"start": cursor, "length": length, "end": end, "cp4": False}
        try:
            rnd, reason = _C4.plan_route(tp, ranks, _TMAX, 1, [cursor], [length])
        except Exception as error:  # noqa: BLE001
            row["error"] = str(error)
            rnd, reason = None, None
        if reason is not None:
            # A REFUSAL IS NOT A ROUTE. Recording it as `cp4: False` would turn "the runner would raise here"
            # into "the ordinary path served it", which is the exact substitution this gate exists to catch.
            row["refusal"] = reason
        if rnd is not None:
            row.update(
                cp4=True,
                tp=int(getattr(rnd, "tp", 0)),
                start_pos=int(getattr(rnd, "start_pos", 0)),
                n_real=int(getattr(rnd, "n_real", 0)),
                n_slices=int(getattr(rnd, "n_slices", 0)),
            )
        rows.append(row)
        cursor = end
    return {
        "chunk": chunk,
        "ordinary_max": _TMAX,
        "rows": rows,
        "cp4_rows": sum(1 for r in rows if r["cp4"]),
        "refusals": [r["end"] for r in rows if "refusal" in r],
        "rows_per_step": 1,
    }


def _first_divergence(a: list[int], b: list[int]) -> int | None:
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def _margin_of_step(step) -> float | None:
    """The reference's top1-top2 gap for one step record, in whichever shape the reference stores it.

    `gguf-oracle`'s completed references use `{"step", "margin_nats", "chosen", "top": [{"id", "logit"}, ...]}`
    (the `per_step_top5` list). An earlier reading of this file only understood `steps`/`top_logprobs`, which
    would have classified every divergence in a real reference as UNCLASSIFIED -- a gate that answers nothing
    while looking complete.
    """
    if isinstance(step, dict):
        for key in ("margin_nats", "margin", "top1_top2"):
            if step.get(key) is not None:
                return float(step[key])
        top = step.get("top") or step.get("top5") or []
        values = []
        for entry in top[:2]:
            value = entry.get("logit", entry.get("logprob")) if isinstance(entry, dict) else entry[1]
            if value is None:
                return None
            values.append(float(value))
        return abs(values[0] - values[1]) if len(values) >= 2 else None
    if isinstance(step, (list, tuple)) and len(step) >= 2:
        return abs(float(step[0][1]) - float(step[1][1]))
    return None


def _reference_margin(reference: dict, name: str, index: int) -> float | None:
    """The reference's own top1-top2 gap at the step that produced token `index`, or None.

    None is not zero and not "large": an absent margin means this decision cannot be classified, which the
    report states rather than assuming it is robust.
    """
    for case in reference.get("results", []):
        if case.get("id") != name:
            continue
        # `step0_top5` is the single-step form some references carry for step 0 only
        if index == 0 and case.get("step0_top5"):
            return _margin_of_step(case["step0_top5"])
        for key in ("per_step_top5", "steps", "top_logprobs"):
            steps = case.get(key)
            if not steps:
                continue
            # A `per_step_top5` list names its own step index; a list without one is positional.
            if isinstance(steps, list) and steps and isinstance(steps[0], dict) and "step" in steps[0]:
                for entry in steps:
                    if int(entry.get("step", -1)) == index:
                        return _margin_of_step(entry)
                return None
            if index < len(steps):
                return _margin_of_step(steps[index])
            return None
        return None
    return None


def _reference_ids(reference: dict, name: str) -> list[int] | None:
    for case in reference.get("results", []):
        if case.get("id") == name:
            ids = case.get("generated_tokens") or case.get("tokens")
            return None if ids is None else [int(v) for v in ids]
    return None


def _classify(got: list[int], want: list[int], name: str, reference: dict, threshold: float) -> dict:
    """Where the two id streams diverge, and whether the reference held that decision by the threshold.

    A divergence on a step whose reference margin is BELOW the threshold is the indifference band the goal
    grants; one at or above it is a defect. The distinction is made from the reference's margins, not from
    Wright's, because Wright's margins are the thing under test.
    """
    at = _first_divergence(got, want)
    out = {
        "first_divergence": at,
        "ok": at is None,
        "threshold_nats": threshold,
        # WHICH PATH DECIDED IT. Index 0 is the prefill's own last-column argmax; every later index is a decode
        # step and a divergence there says nothing about the prefill on its own. Kept as its own field so a
        # report can never read a token-7 divergence as a prefill finding.
        "attribution": (
            None if at is None else "prefill" if at == 0 else f"decode (index {at}): NOT prefill evidence"
        ),
        "steps": [],
    }
    if at is None:
        return out
    for index in range(at, min(at + 4, max(len(got), len(want)))):
        margin = _reference_margin(reference, name, index)
        out["steps"].append(
            {
                "index": index,
                "wright": got[index] if index < len(got) else None,
                "reference": want[index] if index < len(want) else None,
                "reference_margin_nats": margin,
                "robust": None if margin is None else margin >= threshold,
            }
        )
    first = out["steps"][0]
    out["verdict"] = (
        "DEFECT: the reference held this decision by "
        f"{first['reference_margin_nats']} nats >= {threshold}"
        if first["robust"]
        else "indifference band: the reference's margin here is "
        f"{first['reference_margin_nats']} nats < {threshold}"
        if first["robust"] is False
        else "UNCLASSIFIED: the reference has no margin at this step"
    )
    return out


def _same(a: dict, b: dict, label_a: str, label_b: str) -> dict:
    """Two arms of the same request: the first token on its own, then the rest.

    THREE WAYS THIS MUST NOT SAY "MATCH", all of which it used to:
      * either arm failed -- a failed request's answer is not a shorter answer;
      * either arm was cut off (no `finished`, fewer than `n_predict` tokens) -- two equally truncated arms
        share a prefix and used to compare EQUAL, which is the false pass this guard exists for;
      * the arms stopped at different points -- an EOS at token 3 against a run to 24 is a divergence at 3,
        not a match over the 3 they share. `_first_divergence` already reports a length mismatch at the shorter
        length; `eos` records where each side stopped so a reader can see which case it is.
    """
    got, want = a["generated"], b["generated"]
    at = _first_divergence(got, want)
    why = _invalid(a) or _invalid(b)
    return {
        "pair": [label_a, label_b],
        "valid": why is None,
        "invalid_reason": why,
        "first_token": {"a": got[0] if got else None, "b": want[0] if want else None,
                        "ok": bool(got) and bool(want) and got[0] == want[0]},
        "first_divergence": at,
        "ok": why is None and at is None,
        "n_a": len(got),
        "n_b": len(want),
        "eos_a": a.get("eos_at"),
        "eos_b": b.get("eos_at"),
        "a_cached_tokens": a["cached_tokens"],
        "b_cached_tokens": b["cached_tokens"],
        "a_steps": a["steps"],
        "b_steps": b["steps"],
    }


def _checkpoint_fingerprint(path: str | None) -> dict:
    """Which WEIGHTS the ids came from, identified by more than a directory name.

    Two snapshots of this model exist on this box and they are NOT the same weights: `config.json` and
    `model.safetensors.index.json` are byte-identical between them while the tensors differ (98 % of a bf16
    tensor's elements, 40-47 % of the int8 expert codes). So a report that names only a path cannot be told
    apart from one where the comparison crossed artifacts. Hashing the config and the shard index gives a cheap
    identity that is stable across re-downloads and that distinguishes these two.
    """
    import hashlib

    info: dict = {"path": path}
    if not path:
        return info
    base = Path(path)
    for name, key in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        file = base / name
        if file.exists():
            info[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    return info


def _reference_fingerprint(path: str | None, reference: dict | None, wanted: list[str]) -> dict:
    """Which file was compared, its hash, and WHICH PROMPTS IT ACTUALLY COVERS.

    A reference produced incrementally is a partial artifact for as long as its writer is running, and a report
    that says only "reference present: true" cannot be told apart from one where every prompt was gated. So the
    hash of the exact bytes read, the size, and the ids that carry generated tokens are recorded -- a count
    without its file set is a number without its conditions.
    """
    import hashlib

    info: dict = {"path": path, "present": reference is not None}
    if path and Path(path).exists():
        raw = Path(path).read_bytes()
        info["sha256"] = hashlib.sha256(raw).hexdigest()
        info["bytes"] = len(raw)
    if reference is not None:
        covered = []
        for case in reference.get("results", []):
            if case.get("generated_tokens") or case.get("tokens"):
                covered.append(str(case.get("id")))
        info["covers"] = covered
        info["missing"] = [name for name in wanted if name not in covered]
        info["partial"] = bool(info["missing"])
        if info["partial"]:
            info["note"] = (
                f"PARTIAL REFERENCE: it covers {covered} and has no generated tokens for {info['missing']}. "
                f"A prompt it does not cover is reported UNCLASSIFIED (no reference ids) -- neither allowed nor "
                f"a defect -- and a separate final report must be produced against the completed reference"
            )
    return info


def _verdicts(compare: dict, repeats: dict, oracle: dict | None, reference: dict | None,
              threshold: float) -> list[str]:
    """The gate's judgement, as a pure function, because this is the part that must be shown able to say the
    OTHER thing.

    FOUR OUTCOMES, and none of them is a default:
      INVALID      an arm failed or was cut off, so there is nothing to compare. A precondition failure is
                   INCONCLUSIVE, never a negative -- and two equally truncated arms sharing a prefix is exactly
                   the false pass this replaced.
      DEFECT       the reference held the decision by >= threshold, or (with no reference at all) a
                   contradiction that cannot be explained as a near tie.
      UNCLASSIFIED sub-threshold, or no reference margin. NOT "allowed": the indifference band has not been
                   calibrated on this workload, so calling a sub-2-nat divergence "allowed" would be a claim
                   nobody has measured. It is reported with its margin and left unclassified.
      (quiet)      agreement on a valid pair.

    The repeat control is PER PROMPT: a solo-vs-batch difference on prompt B cannot be excused by prompt A's
    reproducibility, which is what a single global control would have done.
    """
    verdicts = []
    # `.get(...) or {}`: an older or partial report may have no comparison section at all, and the
    # comparator that is supposed to REPORT a missing arm must not raise on the first one
    for name, pair in (compare.get("solo_vs_batch") or {}).items():
        repeat = repeats.get(name)
        if not pair.get("valid", True):
            verdicts.append(f"INVALID: {name} cannot be compared -- {pair.get('invalid_reason')}")
            continue
        if pair["ok"]:
            continue
        if repeat is None:
            verdicts.append(
                f"INVALID: {name} differs solo vs batch-2 but has NO repeat control, so the difference cannot "
                f"be attributed to batching rather than to the known cross-request contamination"
            )
            continue
        if not repeat.get("valid", True):
            verdicts.append(f"INVALID: {name} repeat control -- {repeat.get('invalid_reason')}")
            continue
        if not repeat["ok"]:
            verdicts.append(
                f"INCONCLUSIVE: {name} differs solo vs batch-2, but the same request twice in one process also "
                f"differs (at {repeat['first_divergence']}) -- not attributable to batching"
            )
            continue
        at = 0 if not pair["first_token"]["ok"] else pair["first_divergence"]
        where = "the FIRST token (a prefill decision)" if at == 0 else (
            f"ids at {at}, which is DECODE and not prefill evidence on its own"
        )
        margin = _reference_margin(reference, name, at) if reference is not None else None
        if margin is None:
            verdicts.append(
                f"UNCLASSIFIED: {name} differs solo vs batch-2 on {where} with no reference margin there. A "
                f"serving non-determinism finding (the same request, a different answer), NOT a proven defect"
            )
        elif margin >= threshold:
            verdicts.append(
                f"DEFECT: {name} differs solo vs batch-2 on {where}, a decision the reference held by {margin} "
                f"nats >= {threshold}, and the request is reproducible solo"
            )
        else:
            verdicts.append(
                f"UNCLASSIFIED: {name} differs solo vs batch-2 on {where}; the reference held it by {margin} "
                f"nats, below the {threshold}-nat threshold. The indifference band is NOT calibrated on this "
                f"workload, so this is reported with its margin and not excused"
            )
    if oracle is None:
        verdicts.append("ORACLE SKIPPED: no reference file, so no id comparison was made")
        return verdicts
    for name, entry in oracle.items():
        if "error" in entry:
            verdicts.append(f"UNCLASSIFIED: {name} -- {entry['error']}")
            continue
        for arm_name in ("solo", "batch"):
            res = entry.get(arm_name) or {}
            if "invalid" in res:
                verdicts.append(
                    f"INVALID: {name} {arm_name} cannot be compared with the reference -- {res['invalid']}"
                )
                continue
            if "error" in res:
                verdicts.append(f"UNCLASSIFIED: {name} {arm_name} -- {res['error']}")
                continue
            if res["ok"]:
                continue
            first = res["steps"][0] if res["steps"] else {}
            at = res["first_divergence"]
            where = "the FIRST token (prefill)" if at == 0 else f"ids at {at} (decode, not prefill evidence)"
            if first.get("robust"):
                verdicts.append(
                    f"DEFECT: {name} {arm_name} diverges from the reference at {where} on a decision the "
                    f"reference held by {first['reference_margin_nats']} nats"
                )
            elif first.get("robust") is False:
                verdicts.append(
                    f"UNCLASSIFIED: {name} {arm_name} diverges at {where}; reference margin "
                    f"{first['reference_margin_nats']} nats is below {threshold} and the indifference band is "
                    f"not calibrated here"
                )
            else:
                verdicts.append(
                    f"UNCLASSIFIED: {name} {arm_name} diverges at {where} with no reference margin at that step"
                )
    return verdicts


def run_prefill_gate(engine, raw, spec, checkpoint, options) -> int:
    """The arms, the comparison, and the report. Every number below is from this process."""
    prompts_path = Path(os.environ["RESIN_PREFILL_GATE"])
    payload = json.loads(prompts_path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("prompts") or payload.get("results") or []
    prompts: dict[str, list[int]] = {}
    for entry in payload:
        name = str(entry.get("id") or entry.get("name") or f"p{len(prompts)}")
        ids = entry.get("tokens") or entry.get("prompt_tokens")
        if not ids:
            continue
        prompts[name] = [int(v) for v in ids]
    names = list(prompts)
    if len(names) < 2:
        raise RuntimeError(
            f"{prompts_path} gave {len(names)} prompt(s); this gate compares a solo request against the SAME "
            f"request in a batch of two, so it needs two distinct prompts"
        )
    names = names[:2]
    n_predict = int(os.environ.get("RESIN_PREFILL_GATE_N", "24"))
    # top-k logprobs OFF by default: see `_params`. The runner cannot produce them on the CP4 path and the
    # Engine rejects the request rather than returning an empty list.
    top5 = int(os.environ.get("RESIN_PREFILL_GATE_TOP5", "0"))
    threshold = float(os.environ.get("RESIN_PREFILL_GATE_MARGIN", str(DEFAULT_MARGIN)))
    tf_k = int(os.environ.get("RESIN_PREFILL_GATE_TF", "0"))
    reference_path = os.environ.get("RESIN_PREFILL_GATE_REFERENCE")
    reference = None
    if reference_path and Path(reference_path).exists():
        try:
            loaded = json.loads(Path(reference_path).read_text())
        except Exception as error:  # noqa: BLE001 - a diagnostic must not be what kills the boot
            # A ZERO-BYTE FILE IS NOT A REFERENCE. `gguf-oracle` creates the output path when its run STARTS
            # and writes it when the run EXITS, so `exists()` is true for the whole 20 minutes in between. A
            # bare `json.loads` here would kill the boot AFTER the model load, which is the most expensive
            # possible way to discover that a file was still being produced.
            print(
                f"[pgate] reference {reference_path} exists but does not parse yet ({error}): treating it as "
                f"ABSENT. The id comparison is skipped and the report says so; the saved ids can be compared "
                f"offline once the file is complete",
                flush=True,
            )
            loaded = None
        if loaded and loaded.get("results"):
            reference = loaded
            print(f"[pgate] reference {reference_path}: {len(reference['results'])} case(s)", flush=True)
        elif loaded is not None:
            print(f"[pgate] reference {reference_path} has no results: treated as ABSENT", flush=True)
    elif reference_path:
        print(
            f"[pgate] reference {reference_path} DOES NOT EXIST: the id comparison against the oracle is "
            f"SKIPPED, and nothing below is evidence about the model rather than about Wright",
            flush=True,
        )

    model = getattr(raw, "model", None)
    paths = {name: (_row_split(model, prompts[name]) if model is not None else None) for name in names}
    for name in names:
        info = paths[name]
        print(
            f"[pgate] {name}: {len(prompts[name])} prompt tokens"
            + (
                f", chunk {info['chunk']}, rows {len(info['rows'])}, CP4 rows {info['cp4_rows']} "
                f"({[r['end'] for r in info['rows'] if r['cp4']]})"
                if info
                else " (no model handle: row split UNKNOWN)"
            ),
            flush=True,
        )

    A, B = names
    arms: dict[str, dict] = {}

    _clear(engine)
    arms[f"{A}_solo"] = _run_one(engine, f"{A}_solo", prompts[A], n_predict, top5=top5)
    _clear(engine)
    arms[f"{B}_solo"] = _run_one(engine, f"{B}_solo", prompts[B], n_predict, top5=top5)
    # THE CONTROL ARMS: each request a second time in the same process. PER PROMPT, because a solo-vs-batch
    # difference on B cannot be excused by A's reproducibility -- one global control would have done exactly
    # that.
    _clear(engine)
    arms[f"{A}_solo2"] = _run_one(engine, f"{A}_solo2", prompts[A], n_predict, top5=top5)
    _clear(engine)
    arms[f"{B}_solo2"] = _run_one(engine, f"{B}_solo2", prompts[B], n_predict, top5=top5)
    _clear(engine)
    batch = _run_batch(engine, [A, B], prompts, n_predict, top5=top5)
    arms[f"{A}_batch"] = batch[A]
    arms[f"{B}_batch"] = batch[B]

    for name, arm in arms.items():
        print(
            f"[pgate] {name:<14} first {arm['generated'][:1]} ids {arm['generated'][:8]} "
            f"steps {arm['steps']} cached {arm['cached_tokens']} top5 {arm['top5_steps']} "
            f"failure {arm['failure']}",
            flush=True,
        )

    repeats = {
        A: _same(arms[f"{A}_solo"], arms[f"{A}_solo2"], f"{A}_solo", f"{A}_solo2"),
        B: _same(arms[f"{B}_solo"], arms[f"{B}_solo2"], f"{B}_solo", f"{B}_solo2"),
    }
    compare = {
        "solo_vs_batch": {
            A: _same(arms[f"{A}_solo"], arms[f"{A}_batch"], f"{A}_solo", f"{A}_batch"),
            B: _same(arms[f"{B}_solo"], arms[f"{B}_batch"], f"{B}_solo", f"{B}_batch"),
        },
        "solo_vs_solo_repeat": repeats,
    }
    # `.get(...) or {}`: an older or partial report may have no comparison section at all, and the
    # comparator that is supposed to REPORT a missing arm must not raise on the first one
    for name, pair in (compare.get("solo_vs_batch") or {}).items():
        ids = "MATCH" if pair["ok"] else f"diverge at {pair['first_divergence']}"
        print(
            f"[pgate] {name}: solo vs batch-2 first token {pair['first_token']} | ids {ids}"
            f" | cached solo/batch {pair['a_cached_tokens']}/{pair['b_cached_tokens']}",
            flush=True,
        )
    for name, repeat in repeats.items():
        ids = "MATCH" if repeat["ok"] else f"diverge at {repeat['first_divergence']}"
        print(
            f"[pgate] {name}: solo vs solo-again first token {repeat['first_token']} | ids {ids}"
            f" | valid {repeat['valid']}",
            flush=True,
        )

    oracle: dict[str, dict[str, Any]] | None = None
    if reference is not None:
        oracle = {}
        for name in names:
            want = _reference_ids(reference, name)
            if want is None:
                oracle[name] = {"error": "the reference has no generated_tokens for this id"}
                print(f"[pgate] {name}: NO reference ids", flush=True)
                continue
            oracle[name] = {"reference_ids": want}
            for arm_name in ("solo", "batch"):
                arm = arms[f"{name}_{arm_name}"]
                why = _invalid(arm)
                # A CUT-OFF ARM HAS NOT DIVERGED FROM ANYTHING: it never produced the token at the index where
                # its list ends, so classifying it against the reference's margin THERE invented a DEFECT at
                # index 18 out of a step-budget cut-off (the reference's 8.6-nat decision was about a token
                # the arm never emitted).
                oracle[name][arm_name] = (
                    {"invalid": why}
                    if why is not None
                    else _classify(arm["generated"], want, name, reference, threshold)
                )
            for arm_name, res in (("solo", oracle[name]["solo"]), ("batch", oracle[name]["batch"])):
                detail = (
                    f"NOT COMPARABLE -- {res['invalid']}"
                    if "invalid" in res
                    else "MATCH on ids"
                    if res["ok"]
                    else f"diverge at {res['first_divergence']} -- {res['verdict']}"
                )
                print(f"[pgate] {name} {arm_name}: vs reference {detail}", flush=True)

    tf = None
    if reference is not None and tf_k > 0:
        tf = _teacher_forced(engine, names, prompts, reference, tf_k, n_predict, model)

    report = {
        "gate": "prefill-20k",
        "prompts_file": str(prompts_path),
        "checkpoint": _checkpoint_fingerprint(str(checkpoint) if checkpoint else None),
        "reference_file": reference_path,
        "reference_present": reference is not None,
        "reference": _reference_fingerprint(reference_path, reference, names),
        "margin_threshold_nats": threshold,
        "n_predict": n_predict,
        "wright_top5_requested": top5,
        "wright_top5_note": (
            "top-k logprobs are OFF: the CP4 sample path returns no top_indptr/top_token_ids/top_logprobs and the Engine rejects a request that asks for them (measured at 20,480 tokens: 'runner did not return requested top logprobs'). The classification uses the REFERENCE's margins, which is the correct side of the comparison anyway"
            if top5 == 0 else "top-k requested from Wright"
        ),
        "prefix_cache": True,
        "paths": paths,
        "arms": arms,
        "compare": compare,
        "oracle": oracle,
        "teacher_forced": tf,
    }

    # THE VERDICT. Two independent questions, never collapsed into one:
    #   * solo-vs-batch on the first token (a defect regardless of any reference);
    #   * the oracle's first token on robust decisions (a defect only where the reference held it).
    verdicts = _verdicts(compare, repeats, oracle, reference, threshold)

    report["verdicts"] = verdicts
    print("[pgate] VERDICT", flush=True)
    for line in verdicts:
        print(f"[pgate]   {line}", flush=True)
    out_path = os.environ.get("RESIN_PREFILL_GATE_OUT")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=1) + "\n")
        print(f"[pgate] report -> {out_path}", flush=True)
    # ALWAYS 0: a diagnostic's verdict belongs in its report, not its exit status. A non-zero exit is how a
    # HARNESS failure is signalled, and conflating the two once made a complete result look like a crash.
    return 0


def _teacher_forced(engine, names, prompts, reference, k: int, n_predict: int, model=None) -> dict:
    """Positions 1..k-1 decided by a 20k PREFILL, not by a decode chain.

    Each position is a fresh submission of `prompt + reference[:j]` asking for one token, so the decision at
    position j is the argmax over a prefill whose last column is position j -- the same mechanism the serving
    path uses, at the same length. Run solo and as a batch of two, because a batching defect that only shows
    up on a forced path is still a batching defect.
    """
    out: dict[str, dict] = {}
    for j in range(k):
        forced = {}
        refs: dict[str, list[int]] = {}
        for name in names:
            want = _reference_ids(reference, name)
            if want is None or j >= len(want):
                forced[name] = None
                continue
            refs[name] = want
            forced[name] = list(prompts[name]) + list(want[:j])
        live = {name: ids for name, ids in forced.items() if ids is not None}
        if not live:
            continue
        _clear(engine)
        solo = {name: _run_one(engine, f"tf{j}_{name}_solo", ids, 1, eos=None) for name, ids in live.items()}
        _clear(engine)
        batch = _run_batch(engine, list(live), live, 1, eos=None)
        for name in live:
            want = refs[name][j]
            out.setdefault(name, {"positions": []})
            # WHAT DECIDED THIS POSITION. Forcing a token makes the prompt 20,480 + j tokens, and the last row
            # of that prompt is a TAIL (shorter than CP4_MIN_ROUND_TOKENS) unless j is large enough to fill a
            # row -- so at j=1..3 the deciding row is an ordinary tail reading the CP4 rounds' KV, not a CP4
            # round. A
            # report that called all four positions "CP4" would be wrong about three of them, so the route is
            # recorded per position from the model's own router.
            route = _row_split(model, live[name]) if model is not None else None
            last = route["rows"][-1] if route and route["rows"] else None
            row = {
                "position": j,
                "prompt_tokens": len(live[name]),
                "route": None if route is None else {
                    "rows": len(route["rows"]),
                    "cp4_rows": route["cp4_rows"],
                    "refusals": route["refusals"],
                    "last_row": last,
                    "decided_by": (
                        "a CP4 round (the last row is a round)" if last and last.get("cp4")
                        else "an ORDINARY TAIL row reading the CP4 rounds' state (not a CP4 round)"
                        if last and not last.get("cp4")
                        else "unknown"
                    ),
                },
                "reference": want,
                "solo": solo[name]["generated"][:1],
                "batch": batch[name]["generated"][:1],
                "solo_ok": solo[name]["generated"][:1] == [want],
                "batch_ok": batch[name]["generated"][:1] == [want],
                "solo_vs_batch": solo[name]["generated"][:1] == batch[name]["generated"][:1],
                "reference_margin_nats": _reference_margin(reference, name, j),
                "solo_steps": solo[name]["steps"],
                "batch_steps": batch[name]["steps"],
                "solo_cached": solo[name]["cached_tokens"],
                "batch_cached": batch[name]["cached_tokens"],
            }
            out[name]["positions"].append(row)
            print(
                f"[tf20k] {name} pos {j} prompt {row['prompt_tokens']} ref {want} solo {row['solo']} "
                f"batch {row['batch']} margin {row['reference_margin_nats']} "
                f"rows {row['route']['rows'] if row['route'] else '?'} "
                f"decided_by {row['route']['decided_by'] if row['route'] else '?'}",
                flush=True,
            )
    return out
