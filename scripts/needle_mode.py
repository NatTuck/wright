"""The needle-in-a-haystack gate for the CP4 prefill, as a mode of the bench harness.

Why a mode and not a separate script: the harness already owns the four-rank setup, the model load, the
distributed engine and the card claim, and a second copy of that is a second way to get it wrong.

Why the gate exists at all: the CP4 prefill is a numerically DISTINCT path from the ordinary one (deviation 8 in
`docs/cp4-prefill-build.md` -- the ratio-0 layers run the slot attention over the linear staging, and the measured
per-layer residual difference at bit-identical keys is ~4%), so a paired logit-EQUALITY gate cannot pass. The gate
that can is behavioural: does the model still retrieve a fact from a long context? It is also the gate that
exercises what a round must publish -- the window ring page and the COMPRESSED history -- because retrieval runs
in DECODE, after the round, out of the arena.

The prompt: real prose filler, a random 6-digit key in the middle half, and the question at the end; the answer is
generated greedily and checked for the key.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

KEY_LO, KEY_HI = 100000, 999999
FILLER = (
    "The archive holds the survey records of the northern basin, and each volume is bound in cloth. "
    "Climatologists consult the volumes for the rainfall series, the frost dates and the river gauges. "
)


def _prompt(recipe, tokenizer, depth: int, seed: int) -> tuple[list[int], str]:
    """(token ids of about ``depth`` tokens, the key the answer must contain).

    The prompt goes through the recipe's own CHAT TEMPLATE (`recipe.render`), not the bare tokenizer: this is an
    instruct model, and raw BPE text without the template makes it emit prose-shaped noise -- the first version of
    this harness did exactly that and "retrieved" nothing for that reason, not because of the context.
    """
    from resin.recipe import Message, RenderOptions, Role, Text

    rng = random.Random(seed)
    key = rng.randint(KEY_LO, KEY_HI)
    # the instruction has to be one a 6-token answer can satisfy: an open "what is" makes the model explain
    # ("To find the answer...") and the key never appears, which reads as a retrieval failure and is not one
    question = (
        "\n\nQuestion: what is the vault code for the basin survey? "
        "Reply with only the six-digit number, nothing else.\nAnswer:"
    )

    def render(copies: int) -> list[int]:
        if os.environ.get("RESIN_NEEDLE_PLAIN") not in (None, "", "0"):
            # A SECOND TASK SHAPE: the same varied passage with NO needle and NO question, so the generation
            # is an ordinary greedy CONTINUATION rather than a retrieval. `key` is empty, so the hit column is
            # meaningless here BY DESIGN -- this shape is compared on the generated TOKENS, which the harness
            # already records.
            #
            # EACH SEED MUST GET A DIFFERENT PASSAGE. The first version dropped the `rng` use along with the
            # needle, so every seed rendered the SAME prompt -- and the two arms then differed at token 0 on
            # all 16, which measured the engine's state accumulating across identical prompts rather than
            # anything about CP4. A shape whose inputs are constant across seeds is not a sample.
            base = rng.randint(0, 5000)
            filler = " ".join(
                f"Volume {base + i} of the southern basin survey records the snowfall of "
                f"{1850 + (base + i) % 170}, the thaw dates of {(base + i) * 3 % 28 + 1} April, and the "
                f"lake level at gauge {base + (base + i) * 17 % 941}. "
                for i in range(max(1, copies))
            )
            return list(
                recipe.render([Message(Role.USER, [Text(filler)])], options=RenderOptions()).token_ids
            )
        # VARIED filler: a repeated paragraph is a continuation trap -- the model answers by continuing the
        # repetition ('PRO kurs Othersjs parad bags...') rather than following the instruction, which reads as a
        # retrieval failure and is not one
        filler = " ".join(
            f"Volume {i} of the northern basin survey records the rainfall of {1900 + i % 120}, "
            f"the frost dates of {i * 7 % 28 + 1} March, and the river gauge at station {i * 13 % 977}. "
            for i in range(max(1, copies))
        )
        # the key sits at a random position in the middle half of the passage
        at = len(filler) // 2 + rng.randint(-max(1, len(filler) // 8), max(1, len(filler) // 8))
        passage = filler[:at] + f" The vault code for the basin survey is {key}. " + filler[at:] + question
        return list(
            recipe.render([Message(Role.USER, [Text(passage)])], options=RenderOptions()).token_ids
        )

    # size the FILLER, never the rendered ids: cutting rendered tokens deletes the key from the middle and the
    # run then "retrieves nothing" for a reason that has nothing to do with the model
    copies = max(1, depth // 30)
    tokens = render(copies)
    for _ in range(4):
        if len(tokens) <= depth and len(tokens) >= depth * 95 // 100:
            break
        copies = max(1, int(copies * depth / max(1, len(tokens))))
        tokens = render(copies)
    return tokens, str(key)



def _step_budget(prompt_tokens: int, answer_tokens: int, nranks: int = 4) -> int:
    """How many `engine.step()` calls a run needs: one a prefill ROW, then one a generated token.

    The budget used to be `answer_tokens + 8`, sized for the decode length and never for the prefill's round
    count. A 102,400-token prompt is 25 rows of 4096, so a 24-step budget ran out BEFORE the last prefill
    round: `out` stayed empty, the continuation was `[]`, and the run read as "the engine said nothing" when
    the truth was "the harness stopped listening". Same defect as a swallowed per-request failure.
    """
    chunk = 4096
    try:
        from resin_models_gaudi.deepseek_v41 import cp4 as _C4
        from resin_models_gaudi.deepseek_v41.model import TMAX as _TMAX

        chunk = _C4.row_tokens(_C4.TP) if _C4.enabled(nranks) else _TMAX
    except Exception:  # noqa: BLE001 - the budget must not fail the run
        pass
    rounds = -(-prompt_tokens // max(1, chunk))
    return rounds + answer_tokens + 8


def _exhausted(prompt_tokens: int, answer_tokens: int, out: list, steps: int) -> None:
    """A budget that ran out is an ERROR, never an empty continuation."""
    if not out:
        raise RuntimeError(
            f"the step budget ({steps}) ran out with no token sampled after {prompt_tokens} prompt tokens: "
            f"the prefill needs {-(-prompt_tokens // 4096)} rows and the budget allowed {steps}. "
            f"An empty continuation here means the harness stopped listening, not that the engine said nothing"
        )


def run_needle(engine, raw, spec, checkpoint, options) -> int:
    """One greedy generation per (depth, seed); rank 0 records and grades them, every rank steps."""
    from deploy.models import create_recipe

    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=(options.get("text") or {}).get("tokenizer_checkpoint"),
    )
    tokenizer = recipe.tokenizer

    depths = [int(v) for v in os.environ["RESIN_NEEDLE_DEPTHS"].split(",") if v.strip()]
    # THE SAME PROMPT N TIMES IN ONE PROCESS: the independence probe. A constant input is the POINT here --
    # this is not a sample of the model, it is a test of whether request N's answer depends on request N-1.
    # (The af10931 lesson was that a constant prompt is not a *sample*; it is still exactly the right
    # instrument for determinism, which is why the mode is named after what it does.)
    repeat = int(os.environ.get("RESIN_NEEDLE_REPEAT", "0"))
    seeds = int(os.environ.get("RESIN_NEEDLE_SEEDS", "8"))
    answer_tokens = int(os.environ.get("RESIN_NEEDLE_ANSWER", "16"))
    seed_base = int(os.environ.get("RESIN_NEEDLE_SEED_BASE", "0"))
    out_path = os.environ.get("RESIN_NEEDLE_OUT")
    # `RESIN_NEEDLE_FIXED_IDS=<json>` submits EXACT ids instead of a rendered prompt: the oracle comparison
    # needs the reference's own 64 ids verbatim (`comparison-spec.md` section 2), one prefill, no template and no
    # re-tokenisation. The file is `{"prompt_tokens": [...]}` or a bare list.
    fixed = os.environ.get("RESIN_NEEDLE_FIXED_IDS")
    fixed_ids = None
    if fixed:
        payload = json.loads(Path(fixed).read_text())
        fixed_ids = payload["prompt_tokens"] if isinstance(payload, dict) else payload
        fixed_ids = [int(v) for v in fixed_ids]
        print(f"[repeat] fixed ids: {len(fixed_ids)} tokens from {fixed}", flush=True)

    rows: list[dict] = []
    for depth in depths:
        if repeat:
            tokens, key = _prompt(recipe, tokenizer, depth, seed_base)
            if fixed_ids is not None:
                tokens = fixed_ids
            params = __import__("resin._resin", fromlist=["SamplingParams"]).SamplingParams(
                max_output_tokens=answer_tokens, temperature=0.0
            )
            # THE PROMPT'S IDS AND ROW SPLIT, written from the SAME process as the run -- so the dump cannot
            # be a re-render that differs from what was executed, and it costs no extra boot. The row split is
            # what says whether a run actually reached CP4: rows are `prefill_chunk_size` tokens (4096 in a CP4
            # build) and routing is per row on the row's END (`end >= CP4_MIN_TOKENS`) and its LENGTH
            # (`>= CP4_MIN_ROUND_TOKENS`), so a 9216-token prompt is rows ending 4096 / 8192 / 9216, of which
            # the first two are rounds and the last is an allowed tail. That is how the path stayed dead for
            # two days: every run sat below the old 8,192 threshold and never took a round at all.
            dump_ids = os.environ.get("RESIN_NEEDLE_DUMP_IDS")
            if dump_ids:
                from resin_models_gaudi.deepseek_v41 import cp4 as _C4
                from resin_models_gaudi.deepseek_v41.model import TMAX as _TMAX

                _nranks = int(getattr(getattr(raw, "model", None), "nranks", 4) or 4)
                try:
                    chunk = _C4.row_tokens(_C4.TP) if _C4.enabled(_nranks) else _TMAX
                except Exception:  # noqa: BLE001 - a diagnostic must not be what fails the run
                    chunk = _TMAX
                rows, cursor = [], 0
                while cursor < len(tokens):
                    length = min(chunk, len(tokens) - cursor)
                    end = cursor + length
                    # the model's own router, as `_forward_cp4` asks it: a row is a round only if its END is
                    # above `CP4_MIN_TOKENS` AND its length is at least `CP4_MIN_ROUND_TOKENS` (else a tail)
                    rnd, _reason = _C4.plan_route(
                        _C4.round_tps(raw.model), raw.model.nranks, _TMAX, 1, [cursor], [length]
                    )
                    rows.append(
                        {
                            "start": cursor,
                            "length": length,
                            "end": end,
                            "cp4": rnd is not None,
                        }
                    )
                    cursor = end
                Path(dump_ids).write_text(
                    json.dumps(
                        {
                            "prompt_tokens": [int(t) for t in tokens],
                            "prompt_token_count": len(tokens),
                            "depth": depth,
                            "seed": seed_base,
                            "plain": True,
                            "rows": rows,
                            "cp4_rows": sum(1 for r in rows if r["cp4"]),
                            "note": "ids and row split from the process that ran the prompt",
                        },
                        indent=1,
                    )
                    + "\n"
                )
                print(
                    f"[repeat] ids+row split -> {dump_ids} ({len(tokens)} tokens, "
                    f"{sum(1 for r in rows if r['cp4'])}/{len(rows)} rows CP4)",
                    flush=True,
                )
            budget = _step_budget(
                len(tokens),
                answer_tokens,
                int(getattr(getattr(raw, "model", None), "nranks", 4) or 4),
            )
            seen: list[list[int]] = []
            for turn in range(repeat):
                lease = engine.submit(tokens, sampling_params=params)
                want = getattr(lease, "request_id", None)
                out: list[int] = []
                done = False
                for _ in range(budget):
                    for event in engine.step():
                        if want is not None and event.request_id != want:
                            continue
                        out.append(int(event.token_id))
                        if event.finished:
                            done = True
                    if done or len(out) >= answer_tokens:
                        break
                _exhausted(len(tokens), answer_tokens, out, budget)
                if getattr(engine, "cancel", None) is not None:
                    try:
                        engine.cancel(lease)
                    except Exception:  # noqa: BLE001 - a finished request has nothing to cancel
                        pass
                seen.append(out)
                rows.append(
                    {
                        "depth": depth,
                        "seed": turn,
                        "key": key,
                        "answer": tokenizer.decode(out) if out else "",
                        "tokens": out,
                        "hit": False,
                    }
                )
                print(
                    f"[repeat] depth {depth} turn {turn} -> {out[:8]}",
                    flush=True,
                )
            distinct = len({tuple(row) for row in seen})
            print(
                f"[repeat] depth {depth}: {distinct} distinct continuation(s) of {repeat} identical prompts "
                f"in ONE process",
                flush=True,
            )
            # TURN 0 IS A DIFFERENT QUESTION FROM TURN 1+. Turn 0 is the first request in a fresh process: it
            # has no previous request to inherit from, so anything it reads that it did not write came from
            # allocation or from WITHIN the request. Turn 1+ can inherit. A change that moves turn 0 is a
            # within-request read; one that moves only turns 1+ is cross-request accumulation.
            rest = seen[1:]
            print(
                f"[repeat] depth {depth}: turn 0 {seen[0]} | turns 1+ {len({tuple(r) for r in rest})} "
                f"distinct of {len(rest)} | turn 0 among turns 1+: "
                f"{tuple(seen[0]) in {tuple(r) for r in rest}}",
                flush=True,
            )
            if out_path:
                Path(out_path).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            return 0 if distinct == 1 else 1
        for seed in range(seeds):
            tokens, key = _prompt(recipe, tokenizer, depth, seed + seed_base)
            params = __import__("resin._resin", fromlist=["SamplingParams"]).SamplingParams(
                max_output_tokens=answer_tokens, temperature=0.0
            )
            lease = engine.submit(tokens, sampling_params=params)
            want = getattr(lease, "request_id", None)
            out: list[int] = []
            done = False
            for _ in range(answer_tokens + 8):
                for event in engine.step():
                    if want is not None and event.request_id != want:
                        continue
                    out.append(int(event.token_id))
                    if event.finished:
                        done = True
                if done or len(out) >= answer_tokens:
                    break
            text = tokenizer.decode(out) if out else ""
            rows.append(
                {
                    "depth": depth,
                    "seed": seed,
                    "key": key,
                    "answer": text,
                    "tokens": out,
                    "hit": key in text.replace(",", "").replace(" ", ""),
                }
            )
            print(
                f"[needle] depth {depth} seed {seed} key {key} -> {text!r} (tokens {out[:8]})",
                flush=True,
            )
            if getattr(engine, "cancel", None) is not None:
                try:
                    engine.cancel(lease)
                except Exception:
                    pass
    for depth in depths:
        here = [r for r in rows if r["depth"] == depth]
        hits = sum(1 for r in here if r["hit"])
        print(f"[needle] depth {depth}: {hits}/{len(here)} retrieved", flush=True)
    total = sum(1 for r in rows if r["hit"])
    print(f"[needle] TOTAL {total}/{len(rows)}", flush=True)
    return 0 if total == len(rows) else 1
