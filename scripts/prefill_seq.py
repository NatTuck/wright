"""Many prefill requests, ONE loaded engine, no reboots: cold, warm, shared-prefix, mixed and batch arms.

WHY A SEQUENCE AND NOT MORE BOOTS. Every question below is about STATE ACROSS REQUESTS on the same engine -- does
a second submission of the same prompt reuse its cached prefix, does a request that shares a prefix with an
earlier one reuse it, does a third request disturb a fourth. A fresh process per arm cannot answer any of them,
and a model load is ~6.5 minutes, so the arms have to share one.

THE RULE THAT MAKES THIS A GATE AND NOT A RITUAL. A warm arm PASSES only if the ids are identical AND
`cached_tokens > 0`. **A cache miss is INCONCLUSIVE, never a pass**: identical ids from a cold cache say nothing
about warm prefixes. And the reverse is the most informative outcome the gate can produce -- a NON-ZERO hit whose
ids differ. The count is computed by the planner from the block-table match before any compute, while the bytes
live in an arena that is never zeroed between requests, so a "hit" can name blocks holding another request's
bytes. That outcome is reported as a finding, not smoothed into a pass or a plain failure.

PROMPT SOURCES, because the suites differ in kind:
  * `ids`   -- an exact id list inline (the 217k prompt, where the length must be exactly what was sent);
  * `file`  -- `{"file": path, "key": "id"}` into a `[{ "id", "tokens" }]` file;
  * `needle`-- rendered here through the recipe's chat template with a random key at depth N, so a
              same-construction retrieval control needs no external artifact.

ROUTE FACTS ARE RECORDED PER REQUEST from the model's own router -- `C4.plan_route`, one row per plan, exactly as
`runner.py:290` calls it -- and never inferred here. **No count is hardcoded in this file**: the route is printed
and stored before any request runs, and the `[cp4hprof]` lines in the boot log are the independent execution
evidence that rounds actually ran. (An earlier draft of this docstring said "at 217k it is 53 rounds", which was
wrong twice over: 53 is the number of ROWS, and the CP4 rounds are only the rows whose end passes the threshold --
the first rows of a long prompt are ordinary by selection. The measured split for 20,480 is 5 rows with 3 CP4;
for 217,000 the router's own answer is recorded in the report and checked by
`tests/test_ds41_prefill_seq.py::test_the_route_at_217k_comes_from_the_router_not_from_a_docstring`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from scripts.prefill_gate import (
    _first_divergence,
    _invalid,
    _reference_ids,
    _reference_margin,
    _row_split,
    _run_batch,
    _run_one,
)

HIT_GRANULE = 256


def _prompt_ids(entry: dict, recipe) -> tuple[list[int], str | None, str]:
    """(ids, retrieval key or None, a description of where they came from)."""
    if "ids" in entry:
        ids = [int(v) for v in entry["ids"]]
        return ids, entry.get("key_text"), f"{len(ids)} ids given inline"
    if "file" in entry:
        payload = json.loads(Path(entry["file"]).read_text())
        if isinstance(payload, dict):
            payload = payload.get("prompts") or payload.get("results") or []
        wanted = entry.get("key")
        for case in payload:
            if str(case.get("id")) == str(wanted):
                ids = case.get("tokens") or case.get("prompt_tokens")
                key = entry.get("key_text") or case.get("key_text") or case.get("key")
                return [int(v) for v in ids], key, f"{len(ids)} ids from {Path(entry['file']).name} id={wanted}"
        raise RuntimeError(f"{entry['file']} has no id {wanted!r}")
    if "needle" in entry:
        from scripts.needle_mode import _prompt

        spec = entry["needle"]
        ids, key = _prompt(recipe, recipe.tokenizer, int(spec["depth"]), int(spec.get("seed", 0)))
        return [int(v) for v in ids], key, f"needle depth {spec['depth']} seed {spec.get('seed', 0)}"
    raise RuntimeError(f"prompt entry has no ids/file/needle: {sorted(entry)}")


def _suite_prompts(plan: dict, recipe) -> tuple[dict, dict, dict]:
    """(suite -> {name: ids}, suite -> reference dict or None, name -> description, plus `name#key`)."""
    suites: dict[str, dict[str, list[int]]] = {}
    refs: dict[str, dict | None] = {}
    notes: dict[str, str | list[list[int]]] = {}
    for suite, spec in (plan.get("suites") or {}).items():
        suites[suite] = {}
        for name, entry in (spec.get("prompts") or {}).items():
            ids, key, note = _prompt_ids(entry, recipe)
            suites[suite][name] = ids
            notes[name] = note
            if key:
                notes[f"{name}#key"] = str(key)
            expect = entry.get("expect_ids")
            if entry.get("retrieval_label"):
                notes[f"{name}#label"] = str(entry["retrieval_label"])
            if expect:
                notes[f"{name}#expect"] = [[int(v) for v in seq] for seq in expect]
        ref_path = spec.get("reference")
        refs[suite] = None
        if ref_path and Path(ref_path).exists():
            try:
                loaded = json.loads(Path(ref_path).read_text())
            except Exception as error:  # noqa: BLE001 - a diagnostic must not be what kills the boot
                print(f"[pseq] reference {ref_path} does not parse ({error}): treated as ABSENT", flush=True)
                loaded = None
            if loaded and loaded.get("results"):
                refs[suite] = loaded
    return suites, refs, notes


def _decode(tokenizer, ids: list[int]) -> str:
    try:
        return tokenizer.decode(ids)
    except Exception:  # noqa: BLE001 - a missing decode is a missing diagnostic, not a failure
        return ""


def _judge(plan, records, prompt_lens, refs, notes, threshold, decode) -> tuple[list[dict], list[str]]:
    """The gate's judgement, as a pure function over the request records.

    PURE because this is the part that must be shown able to say the OTHER thing. Four rules, each with a
    counterpart that must be reachable:

      * a warm/shared arm needs identical ids AND a non-zero, block-aligned hit that leaves a token to prefill --
        otherwise INCONCLUSIVE (zero hit) or INVALID (a hit that cannot be a prefix reuse);
      * a warm arm whose ids DIFFER is a DEFECT, and if its hit was non-zero the verdict says so explicitly,
        because that combination localizes the carrier to block reuse;
      * a retrieval arm distinguishes "the key was not produced with room to spare" (DEFECT) from "the key was
        not produced because generation hit the cap" (INCONCLUSIVE);
      * a reference divergence at the FIRST token on a robust decision is a DEFECT; a later divergence is
        DECODE and says so; a sub-threshold one is UNCLASSIFIED, because the indifference band is not calibrated.
    """
    def ids_of(label, member=None):
        rec = records.get(label)
        if rec is None:
            return None
        if rec["kind"] == "single":
            return list(rec["generated"])
        sub = rec["members"].get(member or rec["members"][0])
        return None if sub is None else list(sub["generated"])

    def arm_of(label, member=None):
        rec = records.get(label)
        if rec is None:
            return None
        if rec["kind"] == "single":
            return rec
        return rec["members"].get(member or rec["members"][0])

    checks: list[dict] = []
    verdicts: list[str] = []
    for entry in plan.get("requests") or []:
        label = str(entry["label"])
        kind = str(entry.get("kind", "single"))
        base_map = entry.get("compare_with_map") or {}
        base = entry.get("compare_with")
        suite = str(entry["suite"])
        rec = records.get(label)
        if rec is None:
            verdicts.append(f"INVALID: {label} never ran")
            continue
        members = list(rec["member_names"]) if rec["kind"] == "batch" else [rec["prompt"]]
        for member in members:
            arm = arm_of(label, member)
            if arm is None:
                verdicts.append(f"INVALID: {label}/{member} has no record")
                continue
            got = ids_of(label, member) or []
            why = _invalid(arm)
            retrieval = f"{member}#expect" in notes or f"{member}#key" in notes
            if why and (arm.get("failure") or not retrieval):
                verdicts.append(f"INVALID: {label}/{member} -- {why}")
                continue
            # (1) THE COMPARABILITY GATE RUNS FIRST. A failed or cut-off arm cannot pass ANYTHING, including a
            # retrieval check: this used to run after the retrieval branch, so an arm with `failure="boom"` and
            # the expected answer ids reported PASS. A precondition failure is INCONCLUSIVE, never a positive.
            # (4) THE TERMINAL FACTS, COMPUTED ONCE for both retrieval branches. `truncated` was defined only in
            # the exact-ids branch and read in the key branch, so every key-only arm raised UnboundLocalError.
            prompt_len = int(prompt_lens.get(member, 0))
            hit = int(arm["cached_tokens"])
            cap = int(arm.get("n_predict") or 0)
            short = max(0, cap - len(got))
            stopped_early = bool(arm.get("finished_at") is not None and len(got) < cap)
            truncated = bool(short > 0 and not stopped_early)
            # (2)+(3) A CLEARED ARM MUST BE CLEARED, and a cold baseline must be cold: if the cache was emptied
            # and the request still reports a hit, the clear did not take and nothing downstream is comparable.
            if (kind == "cold" or kind == "mixed_cleared" or bool(rec.get("cleared"))) and hit != 0:
                verdicts.append(
                    f"INVALID: {label}/{member} had the cache CLEARED but reports cached_tokens={hit}: the "
                    f"clear did not take, so this arm is not the cold/cleared control it claims to be"
                )
                continue
            # (c) RETRIEVAL, one branch for both forms: EXACT expected ids when they are declared (integer
            #     prefixes, so the tokeniser is not part of the criterion), otherwise a string key. Both
            #     distinguish a COMPLETED miss (the model stopped on its own without the answer -> DEFECT) from
            #     running out of budget (INCONCLUSIVE), and both quote numbers instead of printing a bool.
            expect = notes.get(f"{member}#expect")
            key = notes.get(f"{member}#key")
            label_kind = notes.get(f"{member}#label")
            if expect or key:
                if expect:
                    answered = any(len(seq) <= len(got) and got[: len(seq)] == seq for seq in expect)
                    prefix_ok = any(len(seq) >= 2 and got[:2] == seq[:2] for seq in expect)
                    detail = f"expected {[seq for seq in expect]}"
                else:
                    flat = decode(got).replace(",", "").replace(" ", "")
                    answered = str(key) in flat
                    prefix_ok = False
                    detail = f"key {key!r}"
                checks.append(
                    {"label": label, "member": member, "kind": "retrieval", "answered": answered,
                     "expected": detail, "generated_tokens": len(got), "n_predict": cap,
                     "short": short, "stopped_early": stopped_early, "got_prefix": got[:8]}
                )
                if base:
                    want_base = ids_of(base, member)
                    if want_base is not None:
                        at_base = _first_divergence(got, want_base)
                        checks.append({"label": label, "member": member, "kind": "retrieval_identity",
                                       "against": base, "ids_equal": at_base is None,
                                       "first_divergence": at_base, "cached_tokens": hit})
                        verdicts.append(
                            f"{'PASS' if at_base is None else 'DEFECT'}: {label}/{member} vs {base} ids "
                            f"{'identical' if at_base is None else f'diverge at {at_base}'} "
                            f"(retrieval arms are compared for IDENTITY as well as for the answer: a retrieval "
                            f"branch that returns early hides a non-deterministic prompt)"
                        )
                # (3) THE CACHE CLAIM, for a warm-like retrieval arm. A retrieval verdict answers "did the
                # model produce the answer" and says NOTHING about whether the prefix was reused, so a zero
                # hit or a sub-floor hit must still be reported here -- `continue`-ing past this let a
                # 217k warm arm pass with cached_tokens=0.
                if kind in ("warm", "shared", "batch_warm", "mixed", "mixed_cleared"):
                    expected = int(entry.get("expect_hit_min") or 0)
                    if expected <= 0 and kind in ("warm", "mixed", "batch_warm", "mixed_cleared"):
                        expected = (prompt_len - 1) // HIT_GRANULE * HIT_GRANULE
                    checks.append({"label": label, "member": member, "kind": "retrieval_cache",
                                   "cached_tokens": hit, "expected_hit_min": expected,
                                   "prompt_tokens": prompt_len,
                                   "hit_block_aligned": hit % HIT_GRANULE == 0,
                                   "hit_leaves_a_token": 0 <= hit < prompt_len})
                    if prompt_len <= 0 or hit % HIT_GRANULE or not (0 <= hit < prompt_len):
                        verdicts.append(
                            f"INVALID: {label}/{member} reports cached_tokens={hit} against a {prompt_len}-token "
                            f"prompt: a hit must be a multiple of {HIT_GRANULE} and must leave a token to "
                            f"prefill, so this cannot be a prefix reuse"
                        )
                    elif hit <= 0:
                        verdicts.append(
                            f"INCONCLUSIVE: {label}/{member} produced its answer but cached_tokens was 0, so the "
                            f"prefix was NOT reused and this is not evidence about a warm prefix"
                        )
                    elif expected and hit < expected:
                        verdicts.append(
                            f"INCONCLUSIVE: {label}/{member} cached_tokens={hit} is below the {expected} the arm "
                            f"must reuse, so the PREFIX was not substantially reused"
                        )
                    else:
                        verdicts.append(
                            f"PASS: {label}/{member} reused {hit} cached prefix tokens (floor {expected})"
                        )
                if answered:
                    verdicts.append(f"PASS: {label}/{member} produced the answer for {detail}")
                elif label_kind == "construction":
                    verdicts.append(
                        f"CONSTRUCTION/SEMANTIC RETRIEVAL FAIL: {label}/{member} produced no answer for {detail} "
                        f"in {len(got)} tokens (cap {cap}). This is NOT proof of an implementation defect: there "
                        f"is no independent oracle at this length, and llama.cpp failed the same far-needle "
                        f"design at 20,480 tokens. See the same-construction short control for context"
                    )
                elif stopped_early:
                    verdicts.append(
                        f"DEFECT: {label}/{member} finished on its own after {len(got)} tokens without the "
                        f"answer for {detail} (the cap was {cap}): a completed answer that does not contain it "
                        f"is a retrieval failure, not a truncation"
                    )
                elif truncated:
                    verdicts.append(
                        f"INCONCLUSIVE: {label}/{member} did not produce the answer for {detail} and stopped "
                        f"{short} token(s) short of the {cap}-token cap: running out of budget is not a "
                        f"retrieval failure"
                    )
                else:
                    verdicts.append(
                        f"DEFECT: {label}/{member} did not produce the answer for {detail} in {len(got)} tokens "
                        f"with the full budget used"
                        + (" (the CODE PREFIX matched and it diverged mid-answer)" if prefix_ok else "")
                        + f": got {got[:8]}"
                    )
                continue
            base = base_map.get(member, base)
            # (a) IDENTITY AGAINST A PREVIOUS ARM OF THE SAME PROMPT
            if base:
                want = ids_of(base, member)
                if want is not None:
                    at = _first_divergence(got, want)
                    row = {
                        "label": label, "member": member, "kind": kind, "against": base,
                        "ids_equal": at is None, "first_divergence": at,
                        "cached_tokens": hit, "prompt_tokens": prompt_len,
                        "hit_block_aligned": hit % HIT_GRANULE == 0,
                        "hit_leaves_a_token": 0 <= hit < prompt_len,
                    }
                    checks.append(row)
                    # A `cleared` mixed control is a COLD identity control, not a warm arm: it exists to show
                    # that the ids are stable WITHOUT the cache, so it must not be judged as a warm miss.
                    if kind in ("warm", "shared", "batch_warm", "mixed_cleared", "mixed"):
                        if prompt_len <= 0:
                            verdicts.append(
                                f"INVALID: {label}/{member} has no recorded prompt length, so a hit cannot be "
                                f"checked against it"
                            )
                            continue
                        if not row["hit_block_aligned"] or not row["hit_leaves_a_token"]:
                            verdicts.append(
                                f"INVALID: {label}/{member} reports cached_tokens={hit} against a "
                                f"{prompt_len}-token prompt: a hit must be a multiple of {HIT_GRANULE} and must "
                                f"leave at least one token to prefill, so this cannot be a prefix reuse"
                            )
                            continue
                        # (2) A PASS NEEDS AN EXPECTED HIT, not merely a non-zero one. 256 tokens of a
                        # 20,480-token prompt is a hit and proves almost nothing about prefix reuse, so the
                        # arm declares the floor it must reach (a same-prompt warm arm: the block floor of the
                        # whole prompt; a shared arm: the block floor of the actual common prefix).
                        # A FLOOR FOR EVERY WARM-LIKE KIND, not just `warm`: a 256-token hit on a 20,480-token
                        # prompt passed a `mixed` arm before this, which is the exact false pass the floor
                        # exists to stop. A `shared` arm's floor is declared (the common prefix), everything
                        # else defaults to the block floor of the whole prompt.
                        expected = int(entry.get("expect_hit_min") or 0)
                        if expected <= 0 and kind in ("warm", "mixed", "batch_warm", "mixed_cleared"):
                            expected = (prompt_len - 1) // HIT_GRANULE * HIT_GRANULE
                        row["expected_hit_min"] = expected
                        row["hit_fraction"] = round(hit / prompt_len, 4) if prompt_len else None
                        if kind == "mixed_cleared" or (kind == "mixed" and row.get("cleared")):
                            if not row["ids_equal"]:
                                verdicts.append(
                                    f"DEFECT: {label}/{member} differs from {base} at {at} with the cache "
                                    f"CLEARED, so this is not a cache effect: cached_tokens={hit}"
                                )
                            else:
                                verdicts.append(
                                    f"PASS: {label}/{member} matched {base} with the cache cleared "
                                    f"(cached_tokens={hit}) -- id stability without the cache"
                                )
                            continue
                        if not row["ids_equal"]:
                            verdicts.append(
                                f"DEFECT: {label}/{member} differs from {base} at {at} with cached_tokens="
                                f"{hit}"
                                + (
                                    " -- A NON-ZERO HIT WITH DIFFERENT IDS: the planner named a cached prefix "
                                    "and the answer changed, which localizes the carrier to block reuse"
                                    if hit > 0
                                    else ""
                                )
                            )
                        elif hit <= 0:
                            verdicts.append(
                                f"INCONCLUSIVE: {label}/{member} matched {base} but cached_tokens was 0, so the "
                                f"prefix was NOT reused and this is not evidence about warm prefixes"
                            )
                        elif expected and hit < expected:
                            verdicts.append(
                                f"PASS (id stability only): {label}/{member} matched {base} on all "
                                f"{len(want)} ids with cached_tokens={hit} ({row['hit_fraction']} of the prompt)"
                            )
                            verdicts.append(
                                f"INCONCLUSIVE: {label}/{member} cached_tokens={hit} is below the {expected} "
                                f"the arm must reuse, so the PREFIX was not substantially reused and this is "
                                f"not evidence about warm prefixes"
                            )
                        else:
                            verdicts.append(
                                f"PASS: {label}/{member} matched {base} on all {len(want)} ids with {hit} "
                                f"cached prefix tokens ({row['hit_fraction']} of {prompt_len})"
                            )
                    else:
                        verdicts.append(
                            f"{'PASS' if row['ids_equal'] else 'DEFECT'}: {label}/{member} vs {base} ids "
                            f"{'identical' if row['ids_equal'] else f'diverge at {at}'}"
                        )
            # (a2) A WARM-LIKE ARM WITH NO BASELINE STILL OWES A CACHE VERDICT. `B_shared` shares the previous
            # request's prefix and has no earlier arm of its own to compare ids with -- its reference is the
            # baseline -- so a hit check that lived only inside `if base:` never ran on it and a zero hit would
            # have passed silently.
            if not base and kind in ("warm", "shared", "batch_warm", "mixed"):
                expected = int(entry.get("expect_hit_min") or 0)
                if expected <= 0:
                    expected = (prompt_len - 1) // HIT_GRANULE * HIT_GRANULE
                checks.append({"label": label, "member": member, "kind": "cache_only",
                               "cached_tokens": hit, "expected_hit_min": expected,
                               "prompt_tokens": prompt_len,
                               "hit_block_aligned": hit % HIT_GRANULE == 0,
                               "hit_leaves_a_token": 0 <= hit < prompt_len})
                if prompt_len <= 0 or hit % HIT_GRANULE or not (0 <= hit < prompt_len):
                    verdicts.append(
                        f"INVALID: {label}/{member} reports cached_tokens={hit} against a {prompt_len}-token "
                        f"prompt: a hit must be a multiple of {HIT_GRANULE} and must leave a token to prefill"
                    )
                elif hit <= 0:
                    verdicts.append(
                        f"INCONCLUSIVE: {label}/{member} has no earlier arm to compare ids with and reports "
                        f"cached_tokens=0, so the prefix was NOT reused and this is not evidence about a warm "
                        f"prefix"
                    )
                elif hit < expected:
                    verdicts.append(
                        f"INCONCLUSIVE: {label}/{member} cached_tokens={hit} is below the {expected} it must "
                        f"reuse, so the PREFIX was not substantially reused"
                    )
                else:
                    verdicts.append(
                        f"PASS: {label}/{member} reused {hit} cached prefix tokens (floor {expected})"
                    )
            # (b) AGAINST THE SUITE'S REFERENCE, on robust decisions only
            reference = refs.get(suite)
            want_ref = _reference_ids(reference, member) if reference else None
            if reference is not None and want_ref is None:
                covered = [str(c.get("id")) for c in reference.get("results", [])]
                verdicts.append(
                    f"UNCLASSIFIED: {label}/{member} has no reference ids (the reference covers {covered}), so "
                    f"this arm is ID-ONLY and is not margin-gated"
                )
            if want_ref:
                at = _first_divergence(got, want_ref)
                margin = _reference_margin(reference, member, 0)
                checks.append(
                    {"label": label, "member": member, "kind": "reference", "ids_equal": at is None,
                     "first_divergence": at, "reference_margin_step0": margin}
                )
                if at is None:
                    verdicts.append(f"PASS: {label}/{member} matches the reference on all {len(want_ref)} ids")
                elif at == 0 and margin is not None and margin >= threshold:
                    verdicts.append(
                        f"DEFECT: {label}/{member} diverges from the reference at the FIRST token, a decision "
                        f"the reference held by {margin} nats"
                    )
                else:
                    verdicts.append(
                        f"UNCLASSIFIED: {label}/{member} diverges from the reference at {at} "
                        f"({'decode, not prefill evidence' if at else 'no margin at that step'})"
                    )
            # (c) RETRIEVAL, for a prompt that carries a key (the 3k control and the 217k case)
            key = notes.get(f"{member}#key")
            if key:
                text = decode(got)
                flat = text.replace(",", "").replace(" ", "")
                found = str(key) in flat
                room = len(got) < int(arm.get("n_predict") or 0)
                checks.append(
                    {"label": label, "member": member, "kind": "retrieval", "key": key, "hit": found,
                     "generated_tokens": len(got), "n_predict": arm.get("n_predict"), "text": text[:200]}
                )
                if found:
                    verdicts.append(f"PASS: {label}/{member} retrieved the key {key}")
                elif truncated:
                    verdicts.append(
                        f"INCONCLUSIVE: {label}/{member} did not produce {key} and stopped {room} token(s) short "
                        f"of the {arm.get('n_predict')}-token cap -- a miss at the cap is not a retrieval failure"
                    )
                else:
                    verdicts.append(
                        f"DEFECT: {label}/{member} did not produce {key} in {len(got)} generated tokens, with "
                        f"the full {arm.get('n_predict')}-token budget used: {text[:80]!r}"
                    )
    return checks, verdicts


def run_prefill_seq(engine, raw, spec, checkpoint, options) -> int:
    """Execute the plan's requests in order, then judge them. One engine, no reboots."""
    from deploy.models import create_recipe

    plan_path = Path(os.environ["RESIN_PREFILL_SEQ"])
    plan = json.loads(plan_path.read_text())
    out_path = os.environ.get("RESIN_PREFILL_SEQ_OUT")
    n_default = int(os.environ.get("RESIN_PREFILL_SEQ_N", "24"))
    threshold = float(os.environ.get("RESIN_PREFILL_SEQ_THRESH", "2.0"))
    top5 = int(os.environ.get("RESIN_PREFILL_SEQ_TOP5", "0"))

    recipe = create_recipe(
        spec, checkpoint, runner=raw,
        tokenizer_checkpoint=(options.get("text") or {}).get("tokenizer_checkpoint"),
    )
    tokenizer = recipe.tokenizer
    suites, refs, notes = _suite_prompts(plan, recipe)
    model = getattr(raw, "model", None)

    # THE ROUTE, BEFORE ANY REQUEST. A prompt the router refuses is a boot that would raise on its first row, so
    # it is reported up front rather than discovered as a crash.
    routes: dict[str, dict] = {}
    for suite, prompts in suites.items():
        for name, ids in prompts.items():
            routes[name] = _row_split(model, ids) if model is not None else {}
            info = routes[name]
            detail = "route UNKNOWN (no model handle)"
            if info and info.get("rows"):
                last = info["rows"][-1]
                detail = (
                    f"chunk {info.get('chunk')}, rows {len(info['rows'])}, CP4 rows {info.get('cp4_rows')}, "
                    f"refusals {info.get('refusals')}, last row {last['length']} tok cp4 {last['cp4']}"
                )
            print(f"[pseq] route {suite}/{name}: {len(ids)} tokens | {detail}", flush=True)

    records: dict[str, dict] = {}
    order: list[str] = []
    for entry in plan.get("requests") or []:
        label = str(entry["label"])
        suite = str(entry["suite"])
        n = int(entry.get("n", n_default))
        clear = bool(entry.get("clear", False))
        local_engine = getattr(engine, "local", engine)
        if clear and getattr(local_engine, "clear_prefix_cache", None) is not None:
            local_engine.clear_prefix_cache()
        members = [str(m) for m in (entry.get("batch") or [entry.get("prompt")]) if m]
        prompts = {m: suites[suite][m] for m in members}
        rec: dict[str, Any]
        if len(members) == 1:
            rec = _run_one(engine, label, prompts[members[0]], n, top5=top5)
            rec["kind"] = "single"
        else:
            got = _run_batch(engine, members, prompts, n, top5=top5)
            rec = {"kind": "batch", "members": {m: got[m] for m in members}}
        rec.update(
            # `members` is the DICT for a batch (the per-request records) and the name LIST is `member_names`:
            # the first version updated `members` with the list and the very next line indexed it as a dict,
            # which is a TypeError in the print and in the judge -- a crash at the batch arm, i.e. at request 14
            # of 19, before the report was written. Names and records must not share a key.
            label=label, suite=suite, prompt=members[0],
            member_names=members,
            cleared=clear, route={m: routes.get(m, {}) for m in members}, n_predict=n,
        )
        if rec["kind"] == "single":
            rec["members"] = {}
        records[label] = rec
        order.append(label)
        if rec["kind"] == "single":
            print(
                f"[pseq] {label:<26} {len(prompts[members[0]]):>6} tok | cached {rec['cached_tokens']:>6} | "
                f"steps {rec['steps']:>3} | ids {rec['generated'][:6]} | terminal {rec['terminal']} "
                f"eos {rec['eos_at']} failure {rec['failure']}",
                flush=True,
            )
        else:
            for m in rec["member_names"]:
                r = rec["members"][m]
                print(
                    f"[pseq] {label:<26} {m:<12} cached {r['cached_tokens']:>6} | steps {r['steps']:>3} | "
                    f"ids {r['generated'][:6]} | terminal {r['terminal']} failure {r['failure']}",
                    flush=True,
                )

    prompt_lens = {n: len(ids) for suite in suites.values() for n, ids in suite.items()}
    checks, verdicts = _judge(
        plan, records, prompt_lens, refs, notes, threshold, lambda ids: _decode(tokenizer, ids)
    )
    # WHETHER THE CACHE WAS ACTUALLY ON, from the engine rather than from a flag we think we passed: the
    # prefix-cache stats exist only when the Engine was built with a cache. Boot 1 ran with it OFF because
    # `--prefix-cache` was never passed and its default is off, and nothing in the report said so.
    # A DIAGNOSTIC THAT REPORTS ABSENT WHERE THE VALUE IS KNOWN IS WORSE THAN NONE. `prefix_cache_stats` came
    # back None on a boot whose warm request then hit 216,832 cached tokens -- so the property is not a reliable
    # witness for "the cache is on". Two fields, both recorded: what the engine REPORTS, and what the requests
    # OBSERVED (any cached_tokens > 0 is proof the cache matched a prefix, whatever the stats say).
    local_engine = getattr(engine, "local", engine)
    stats = getattr(local_engine, "prefix_cache_stats", None)
    print(f"[pseq] prefix cache stats (local engine): {stats!r}", flush=True)
    report = {
        "gate": "prefill-sequence",
        "prefix_cache_stats_reported": repr(stats),
        "prefix_cache_engine": type(local_engine).__name__,
        "prefix_cache_clear_forwarded": local_engine is not engine,
        "prefix_cache_observed": any(
            int(r.get("cached_tokens") or 0) > 0 for r in records.values() if r["kind"] == "single"
        ) or any(
            int(m.get("cached_tokens") or 0) > 0
            for r in records.values() if r["kind"] == "batch" for m in r["members"].values()
        ),
        "plan": str(plan_path),
        "checkpoint": str(checkpoint),
        "threshold_nats": threshold,
        "wright_top5_requested": top5,
        "suite_prompt_tokens": {n: len(ids) for suite in suites.values() for n, ids in suite.items()},
        "suite_notes": notes,
        "reference_coverage": {
            s: (None if r is None else [str(c.get("id")) for c in r["results"]]) for s, r in refs.items()
        },
        "suite_references": {s: (plan.get("suites", {}).get(s) or {}).get("reference") for s in suites},
        "plan_requests": plan.get("requests") or [],
        "route_planned": routes,
        "route_note": ("the FULL-PROMPT route from C4.plan_route for each prompt, i.e. what a COLD "
                       "prefill of that prompt plans; a warm request reuses a cached prefix and its "
                       "executed rows are FEWER. Per-arm execution evidence is the step count and the "
                       "[cp4hprof] lines, not this field"),
        "order": order,
        "records": records,
        "checks": checks,
        "verdicts": verdicts,
    }
    print("[pseq] VERDICT", flush=True)
    for line in verdicts:
        print(f"[pseq]   {line}", flush=True)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=1) + "\n")
        print(f"[pseq] report -> {out_path}", flush=True)
    # ALWAYS 0: the verdict belongs in the report, never in the exit status.
    return 0
