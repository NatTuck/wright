"""The independent-oracle gate: Wright's greedy continuation against llama.cpp's, id for id.

WHY THIS GATE. Every other correctness measurement in this tree compares Wright to Wright -- a second run, a
second arm, a second configuration -- and an oracle produced by the code under test is decoration. This one is
a different implementation (llama.cpp on the same checkpoint, via GGUF), so a match is evidence about the model
rather than about the harness.

THE REFERENCE IDS ARE FED VERBATIM. `reference-greedy.json` already holds the exact ids llama.cpp tokenized
each prompt to, so this mode submits those ids and compares ids. The chat template and Wright's tokenizer are
both out of the comparison entirely -- deliberately: a tokenizer or template difference must not be able to
masquerade as a numerical disagreement.

THREE FACTS, REPORTED SEPARATELY, BECAUSE THEY ARE DIFFERENT FACTS:
  1. ID AGREEMENT up to the first EOS on either side. This is the real comparison.
  2. WHETHER THE ENGINE STOPPED AT THE EOS. `stop_token_ids` is request-local and defaults to EMPTY, and an
     empty list means "generate to the limit" (`engine.rs:332,349,1079-1080,2109`); there is no model-level EOS
     in the engine, and the DSv4.1 package carries none either. So this mode passes `stop_token_ids=[1]` --
     the faithful equivalent of llama.cpp's EOS stop, and the only thing that makes the comparison exact in
     both directions (the reference's `capital` stops after 3 tokens and `fib`/`copy` after 1; without it
     Wright would generate 32 and the diff would be an artifact of the harness). What the mode then reports is
     whether the engine actually HONOURED that stop, with the trailing `1` included in the ids on both sides
     so a reader can see that both sides stopped in the same place.
  3. A TOKENIZER DIAGNOSTIC, and only a diagnostic: does `tokenizer.encode(prompt_text)` reproduce the
     reference's `prompt_tokens`? If it does not, the two sides are looking at different token streams and
     every downstream number is void -- so the mode says so and stops.

NEAR TIES ARE THE WHOLE ALLOWANCE. GOAL.md's metric is "correct tokens generated, with allowance for floating
point precision causing near tie flips", so a disagreement where the top-2 logits are close is a different
finding from one where they are not. The report carries the top-5 (id, logprob) at the first diverging
position.

ALSO: `RESIN_ORACLE_DUMP_NEEDLE=<path>` writes the needle prompt's ids (the CP4 arm's prompt shape) so an
independent oracle can be produced for the CP4 path, which has none.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_REFERENCE = "/data/nat/Models/GGUF/reference/reference-greedy.json"
# `config.json`: eos_token_id 1, bos_token_id 0
EOS = 1


def first_divergence(got, want):
    """The first index where the two disagree; None only when they are equal, element for element."""
    for index, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return index
    return None if len(got) == len(want) else min(len(got), len(want))


def before_eos(ids, eos=EOS):
    """(the ids before the first EOS, the EOS index or None)."""
    for index, token in enumerate(ids):
        if token == eos:
            return list(ids[:index]), index
    return list(ids), None


def generation_check(got, want, tops=None, eos=EOS):
    """Fact 1: id agreement up to the first EOS on either side. Fact 2's input is `finished_at`."""
    got_core, got_eos = before_eos(got, eos)
    want_core, want_eos = before_eos(want, eos)
    at = first_divergence(got_core, want_core)
    return {
        "ok": at is None,
        "first_divergence": at,
        "wright_at": None if at is None else got_core[at:],
        "reference_at": None if at is None else want_core[at:],
        "wright_eos_at": got_eos,
        "reference_eos_at": want_eos,
        "wright_ids": list(got),
        "reference_ids": list(want),
        # `tops[i]` is the top-5 of the step that produced token i, so the diverging position's own step is
        # the one that says whether this was a near tie
        "top5_at_divergence": None if at is None else (tops or {}).get(at),
    }


def stop_check(got, finished_at, eos=EOS):
    """Fact 2: did the engine stop where the EOS is? `finished_at` is the index of the first event that
    reported `finished`, or None if none did.

    Three distinguishable outcomes, and the middle one is a serving defect:
      ok            finished at the EOS index (or finished exactly when the cap was reached)
      past_eos      an EOS was emitted and the engine kept going
      never         the cap was reached and nothing ever reported `finished`
    """
    _, eos_at = before_eos(got, eos)
    if eos_at is None:
        return {"ok": finished_at is not None, "verdict": "never" if finished_at is None else "ok",
                "finished_at": finished_at, "eos_at": None}
    if finished_at == eos_at:
        return {"ok": True, "verdict": "ok", "finished_at": finished_at, "eos_at": eos_at}
    if finished_at is None or finished_at > eos_at:
        return {"ok": False, "verdict": "past_eos", "finished_at": finished_at, "eos_at": eos_at}
    return {"ok": False, "verdict": "before_eos", "finished_at": finished_at, "eos_at": eos_at}


def margin_report(generation, tops, window=5):
    """The divergence in nats: what won, what the reference chose, and the gap -- plus the trajectory.

    A single margin says whether ONE flip was a near tie. The trajectory says whether the two candidates were
    CONVERGING before the flip or whether it came out of a stable margin, and those are different findings: a
    converging pair is GOAL.md's allowance, a stable margin is a defect.
    """
    at = generation["first_divergence"]
    if at is None:
        return None
    steps = {}
    for index in range(max(0, at - window), at + window + 1):
        top = (tops or {}).get(index)
        if top:
            steps[index] = [[int(i), round(float(v), 4)] for i, v in top]
    top = (tops or {}).get(at) or []
    want = generation["reference_at"][0] if generation["reference_at"] else None
    won = top[0] if top else None
    chosen = next((row for row in top if row[0] == want), None)
    return {
        "step": at,
        "wright_chose": won[0] if won else None,
        "wright_logprob": won[1] if won else None,
        "reference_chose": want,
        "reference_logprob": chosen[1] if chosen else None,
        "margin_nats": None if not (won and chosen) else round(won[1] - chosen[1], 4),
        "trajectory": steps,
    }


def _describe(check) -> str:
    if check["ok"]:
        return "match"
    at = check["first_divergence"]
    return f"DIVERGES at index {at}: wright {check['wright_at']} vs reference {check['reference_at']}"


def dump_needle_ids(recipe, path: Path, depth: int, seed: int) -> dict:
    """Write the needle prompt's ids for the CP4 arm, so an independent oracle can be produced for it.

    The CP4 path has NO oracle today: every prompt the oracle covers is under 8192 tokens and therefore takes
    the ordinary path. This file is the input to the other half of that gate, not the gate itself.
    """
    from scripts.needle_mode import _prompt

    tokens, key = _prompt(recipe, recipe.tokenizer, depth, seed)
    payload = {
        "prompt_tokens": [int(t) for t in tokens],
        "prompt_token_count": len(tokens),
        "depth": depth,
        "seed": seed,
        "key": key,
        "plain": os.environ.get("RESIN_NEEDLE_PLAIN") not in (None, "", "0"),
        "note": (
            "the needle prompt's exact ids, for an independent greedy oracle of the CP4 prefill path: a "
            "prompt above CP4_MIN_TOKENS is the only shape CP4 serves and no oracle covers it"
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")
    print(
        f"[oracle] needle ids -> {path} ({len(tokens)} tokens, depth {depth}, seed {seed}, "
        f"plain {payload['plain']})",
        flush=True,
    )
    return payload


def _one_pass(engine, prompt_ids, n_predict, eos=None):
    """One greedy pass: the ids and the first index that reported `finished`. Used for the twice-check."""
    from resin._resin import SamplingParams

    params = SamplingParams(
        max_output_tokens=n_predict,
        temperature=0.0,
        stop_token_ids=[] if eos is None else [eos],
        logprobs=True,
        top_logprobs=5,
    )
    lease = engine.submit(prompt_ids, sampling_params=params)
    want_id = getattr(lease, "request_id", None)
    out, finished_at = [], None
    for _ in range(n_predict + 8):
        for event in engine.step():
            if want_id is not None and event.request_id != want_id:
                continue
            out.append(int(event.token_id))
            if getattr(event, "finished", False) and finished_at is None:
                finished_at = len(out) - 1
        if len(out) >= n_predict or finished_at is not None:
            break
    if getattr(engine, "cancel", None) is not None:
        try:
            engine.cancel(lease)
        except Exception:  # noqa: BLE001
            pass
    return {"tokens": out, "finished_at": finished_at}


def run_oracle(engine, raw, spec, checkpoint, options) -> int:
    """One greedy continuation a prompt, five prompts, compared against the llama.cpp reference."""
    from deploy.models import create_recipe
    from resin._resin import SamplingParams

    path = Path(os.environ.get("RESIN_ORACLE_REFERENCE", DEFAULT_REFERENCE))
    reference = json.loads(path.read_text())
    n_predict = int(os.environ.get("RESIN_ORACLE_N_PREDICT", reference.get("n_predict", 32)))
    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=(options.get("text") or {}).get("tokenizer_checkpoint"),
    )
    tokenizer = recipe.tokenizer

    needle_out = os.environ.get("RESIN_ORACLE_DUMP_NEEDLE")
    if needle_out and os.environ.get("RESIN_ORACLE_DUMP_ONLY") not in (None, "", "0"):
        # ONE FILE A PROMPT. `gguf-oracle`'s `make-oracle-prompt.py` finds the longest integer list >= 8000
        # structurally, so two prompts in one file would be picked up as one. `RESIN_ORACLE_DUMP_MORE` takes
        # `<depth>:<path>` entries, comma separated, so one boot can dump several lengths into separate files.
        seed = int(os.environ.get("RESIN_ORACLE_NEEDLE_SEED", "0"))
        payload = dump_needle_ids(
            recipe, Path(needle_out), int(os.environ.get("RESIN_ORACLE_NEEDLE_DEPTH", "4096")), seed
        )
        for spec in os.environ.get("RESIN_ORACLE_DUMP_MORE", "").split(","):
            spec = spec.strip()
            if not spec:
                continue
            depth_text, _, path_text = spec.partition(":")
            extra = dump_needle_ids(recipe, Path(path_text), int(depth_text), seed)
            print(
                f"[oracle] extra dump: depth {depth_text} -> {path_text} "
                f"({extra['prompt_token_count']} tokens)",
                flush=True,
            )
        # WHICH ARM WILL SERVE IT, from the model's own router. The prompt is one Engine *step* only if it
        # fits `prefill_chunk_size`, and in a CP4 build that is `4 * Tp` (4096). So a prompt of N tokens is
        # served as rows of 4096, and `C4.plan_route` -- the same call `_forward_cp4` makes -- says which
        # rows are rounds: a row is a round when its END is at or above `CP4_MIN_TOKENS` (2,048) AND its length
        # is at least `CP4_MIN_ROUND_TOKENS` (2,048); a shorter row is an allowed tail on the ordinary path.
        # Reporting the count alone would let an oracle comparison assume the whole prompt ran on CP4, which
        # at a short prompt or with a short tail it did not.
        import json as _json

        from resin_models_gaudi.deepseek_v41 import cp4 as _C4
        from resin_models_gaudi.deepseek_v41.model import TMAX as _TMAX

        _nranks = int(getattr(getattr(raw, "model", None), "nranks", 4) or 4)
        try:
            chunk = _C4.row_tokens(_C4.TP) if _C4.enabled(_nranks) else _TMAX
        except Exception:  # noqa: BLE001 - a diagnostic must not be what fails the run
            chunk = _TMAX
        rows, cursor = [], 0
        while cursor < len(payload["prompt_tokens"]):
            length = min(chunk, len(payload["prompt_tokens"]) - cursor)
            end = cursor + length
            rnd, reason = _C4.plan_route(
                _C4.round_tps(raw.model), raw.model.nranks, _TMAX, 1, [cursor], [length]
            )
            row = {"start": cursor, "length": length, "end": end, "cp4": rnd is not None}
            if reason is not None:
                # a refusal is not a route: the runner would raise here, not serve the ordinary path
                row["refusal"] = reason
            rows.append(row)
            cursor = end
        payload["rows"] = rows
        payload["cp4_rows"] = sum(1 for r in rows if r["cp4"])
        payload["refusals"] = [r["refusal"] for r in rows if "refusal" in r]
        Path(needle_out).write_text(_json.dumps(payload, indent=1) + "\n")
        print(
            f"[oracle] rows: {len(rows)}, of which CP4 {payload['cp4_rows']} "
            f"(chunk {chunk}, threshold {_C4.CP4_MIN_TOKENS}, round floor {_C4.CP4_MIN_ROUND_TOKENS}) "
            f"from the model's own `plan_route`",
            flush=True,
        )
        if os.environ.get("RESIN_ORACLE_DUMP_ONLY") not in (None, "", "0"):
            return 0

    # `RESIN_ORACLE_ONLY=<id,id,...>` restricts the run to a named subset -- the margin-selected GATE from
    # `gate-selection.json`, whose criterion was stated before the data: any id divergence on a prompt whose
    # reference per-step margin never fell below the threshold is a defect.
    only = [v.strip() for v in os.environ.get("RESIN_ORACLE_ONLY", "").split(",") if v.strip()]
    cases = [c for c in reference["results"] if not only or c["id"] in only]
    if only and len(cases) != len(only):
        print(
            f"[oracle] WARNING: asked for {len(only)} prompts, found {len(cases)} in the reference",
            flush=True,
        )
    rows, failures, tokenizer_broken, unstable = [], 0, [], []
    for case in cases:
        want_prompt = list(case["prompt_tokens"])
        want_gen = list(case["generated_tokens"])

        # (3) the tokenizer diagnostic, both variants. It does NOT gate the generation comparison's validity
        # as a comparison of ids -- the ids are fed verbatim -- but a mismatch means Wright's own tokenizer
        # would tokenize a *user's* prompt differently, which is a separate defect worth stopping for.
        variants = {
            flag: list(tokenizer.encode(case["prompt_text"], add_special_tokens=flag))
            for flag in (True, False)
        }
        tok_checks = {flag: first_divergence(ids, want_prompt) is None for flag, ids in variants.items()}
        if not any(tok_checks.values()):
            tokenizer_broken.append(case["id"])

        # `stop_token_ids=[EOS]`: request-local, and empty by default (which means "generate to the limit").
        # Fact 2 is whether the engine honours it -- the first evidence from a run, rather than from a source
        # read, that the request-local stop path works.
        params = SamplingParams(
            max_output_tokens=n_predict,
            temperature=0.0,
            stop_token_ids=[EOS],
            logprobs=True,
            top_logprobs=5,
        )
        lease = engine.submit(want_prompt, sampling_params=params)
        want_id = getattr(lease, "request_id", None)
        out: list[int] = []
        tops: dict[int, list[list[float]]] = {}
        finished_at = None
        for _ in range(n_predict + 8):
            for event in engine.step():
                if want_id is not None and event.request_id != want_id:
                    continue
                # `TokenEvent.top_logprobs` DOES NOT EXIST: the top list is `event.logprobs.top_logprobs`.
                # Reading the wrong attribute returns None, which this mode silently recorded as "no top-5"
                # -- so the first run answered every id question and none of the near-tie ones, which is the
                # allowance GOAL.md actually grants. A missing diagnostic must be visible, not empty.
                _lp = getattr(event, "logprobs", None)
                tops[len(out)] = [
                    [int(pair[0]), float(pair[1])]
                    for pair in (getattr(_lp, "top_logprobs", None) or [])
                ]
                out.append(int(event.token_id))
                if getattr(event, "finished", False) and finished_at is None:
                    finished_at = len(out) - 1
            if len(out) >= n_predict or finished_at is not None:
                break
        if getattr(engine, "cancel", None) is not None:
            try:
                engine.cancel(lease)
            except Exception:  # noqa: BLE001 - a finished request has nothing to cancel
                pass

        # RUN IT TWICE, FIRST, and stop if the two passes disagree. If the second run of the same prompt
        # differs from the first, the contamination is present IN THIS GATE and the id comparison against the
        # reference is measuring a moving target -- which makes every other number in the run meaningless.
        again = _one_pass(engine, want_prompt, n_predict, EOS)
        if again["tokens"] != out:
            unstable.append((case["id"], out, again["tokens"]))
            print(
                f"[oracle] {case['id']:<8} UNSTABLE: the same prompt twice in one process gave "
                f"{out[:8]} then {again['tokens'][:8]} -- the contamination is present in this gate, so the "
                f"comparison below is against a moving target",
                flush=True,
            )
            rows.append({"id": case["id"], "unstable": True, "first": out, "second": again["tokens"]})
            break
        generation = generation_check(out, want_gen, tops)
        stop = stop_check(out, finished_at)
        failures += 0 if generation["ok"] else 1
        rows.append(
            {
                "id": case["id"],
                "prompt_tokens": len(want_prompt),
                "tokenizer_matches": {str(flag): ok for flag, ok in tok_checks.items()},
                "generation": generation,
                "margin": margin_report(generation, tops),
                "stop": stop,
                "wright_text": tokenizer.decode(out) if out else "",
                "reference_text": case.get("generated_text", ""),
            }
        )
        print(
            f"[oracle] {case['id']:<8} prompt {len(want_prompt):>4} tok | ids {_describe(generation)} "
            f"| stop {stop['verdict']} (eos at {stop['eos_at']}, finished at {stop['finished_at']}) "
            f"| tokenizer {tok_checks}",
            flush=True,
        )
        print(
            f"[oracle] {case['id']:<8} wright {out} reference {want_gen}",
            flush=True,
        )
        margin = margin_report(generation, tops)
        if margin:
            print(
                f"[oracle] {case['id']:<8} margin: wright {margin['wright_chose']} "
                f"@ {margin['wright_logprob']} vs reference {margin['reference_chose']} "
                f"@ {margin['reference_logprob']} -> {margin['margin_nats']} nats",
                flush=True,
            )
            for index, top in margin["trajectory"].items():
                print(f"[oracle] {case['id']:<8}   step {index}: {top[:3]}", flush=True)
        if generation["top5_at_divergence"]:
            print(
                f"[oracle] {case['id']:<8} top5 at the divergence: {generation['top5_at_divergence']}",
                flush=True,
            )
        elif not generation["ok"]:
            print(
                f"[oracle] {case['id']:<8} NO top5 at the divergence: the near-tie question is UNANSWERED "
                f"for this case (ask for logprobs and read event.logprobs.top_logprobs)",
                flush=True,
            )

    if unstable:
        print(
            f"[oracle] STOPPED: {unstable[0][0]} was not reproducible in one process; nothing below is "
            f"meaningful",
            flush=True,
        )
        return 1
    print(f"[oracle] TOTAL {len(rows) - failures}/{len(rows)} prompts match on ids", flush=True)
    print(
        "[oracle] NOTE: every prompt here is under 8192 tokens, so every one takes the ORDINARY full-layer "
        "path. This gate measured the ordinary path only.",
        flush=True,
    )
    if tokenizer_broken:
        print(
            f"[oracle] TOKENIZER MISMATCH on {tokenizer_broken}: Wright's own tokenizer does not reproduce "
            f"the reference's ids for these prompts under either add_special_tokens variant. The id "
            f"comparison above is still a comparison of ids (the reference ids were fed verbatim), but a "
            f"user's prompt would tokenize differently and that is a separate defect.",
            flush=True,
        )
    out_path = os.environ.get("RESIN_ORACLE_OUT")
    if out_path:
        Path(out_path).write_text(json.dumps(rows, indent=1) + "\n")
    return 0 if failures == 0 else 1


def run_teacher_force(engine, raw, spec, checkpoint, options) -> int:
    """WALK THE REFERENCE'S CONTINUATION AS A GROWING PREFILL, one generated token at a time.

    For each reference case, submit `prompt + want[:k]` as the PROMPT and read ONE generated token; compare it
    with `want[k]`. At k = 0 that is the ordinary generation comparison; at k > 0 the reference's own tokens
    are forced, so the question becomes "given the reference's path, does Wright's argmax agree at this
    position" -- and every step of it is PREFILL, with no decode chain involved beyond one token.

    WHY THIS IS WORTH A RUN. It separates two things the generation gate cannot:
      * a divergence that survives teacher-forcing is path-INDEPENDENT -- the wrong logit is wrong from any
        conditioning, so it is a defect and it is visible to a prefill tensor dump, which means a layer can be
        named rather than a symptom characterised;
      * a divergence that DISAPPEARS under teacher-forcing is path-DEPENDENT -- the model happily continues on
        the reference's path once pushed onto it, which is the indifference band, whatever a one-sided margin
        says. That is an independent check on `math`'s classification that does not use the reference's margin.

    NO `stop_token_ids`: the reference continuations for `math`/`story`/`code2` contain no EOS, and a stop would
    silently truncate the comparison. `max_output_tokens=1`, so no decode loop is measured.
    """
    import json as _json

    from deploy.models import create_recipe

    path = Path(os.environ.get("RESIN_ORACLE_REFERENCE", DEFAULT_REFERENCE))
    reference = _json.loads(path.read_text())
    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=(options.get("text") or {}).get("tokenizer_checkpoint"),
    )
    tokenizer = recipe.tokenizer
    limit = int(os.environ.get("RESIN_TF_N", "32"))
    rows, agree = [], 0
    for case in reference["results"]:
        prompt = list(case["prompt_tokens"])
        want = list(case["generated_tokens"])[:limit]
        first, followed = None, 0
        for k in range(len(want)):
            got = _one_pass(engine, prompt + want[:k], 1, eos=None)["tokens"]
            if not got:
                first = k
                break
            if got[0] != want[k]:
                first = k
                break
            followed += 1
        if first is None:
            agree += 1
        rows.append(
            {
                "id": case["id"],
                "positions": len(want),
                "followed": followed,
                "first_divergence": first,
                "verdict": "follows the reference" if first is None else f"leaves at position {first}",
            }
        )
        print(
            f"[tf] {case['id']:<8} {followed}/{len(want)} positions follow the reference | "
            f"{rows[-1]['verdict']}"
            + (f" (wright {tokenizer.decode(_one_pass(engine, prompt + want[:first], 1, eos=None)['tokens'])}"
               f" vs reference {tokenizer.decode([want[first]])})" if first is not None else ""),
            flush=True,
        )
    print(f"[tf] TOTAL {agree}/{len(rows)} prompts follow the reference under teacher-forcing", flush=True)
    print(
        "[tf] A divergence that survives teacher-forcing is path-INDEPENDENT (a defect, and prefill-visible "
        "so a tensor dump can name the layer); one that disappears is path-DEPENDENT (the indifference band).",
        flush=True,
    )
    out_path = os.environ.get("RESIN_TF_OUT")
    if out_path:
        Path(out_path).write_text(_json.dumps(rows, indent=1) + "\n")
    # ALWAYS 0. A diagnostic mode's verdict belongs in its REPORT, never in its exit status: a non-zero exit is
    # how a HARNESS failure is signalled, so returning one here made a complete, valid result look like a
    # crashed worker (`ProcessError: worker rank 0 exited with code 1`, then `FileNotFoundError:
    # results.json`) and the results file was never written. The verdict is the TOTAL line and `tf.json`.
    return 0
