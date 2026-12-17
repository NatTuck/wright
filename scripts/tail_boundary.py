"""The CP4 tail boundary, as a mode of the bench harness: one prompt, one arm, one dump.

WHY A MODE. The gate (`tests/test_ds41_cp4_tail_boundary.py`) compares a prompt served as *one round plus a
short tail* against the same prompt served *wholly ordinarily*. Those are two processes -- `DEBUG_DISABLE_RESIN_DS41_CP4` is
a process-level switch (CP4 is the default on four ranks) -- and each is a four-rank boot, so the harness that already owns the ranks, the model
load and the card claim is the only sane place to run them. This is the same shape as `needle_mode.py` and for
the same reason.

WHAT IT WRITES. `<RESIN_TAIL_BOUNDARY_OUT>/<arm>.json`:

    {"prompt_tokens": int,   # the rendered prompt's length, identical in both arms
     "rounds": int,          # CP4 rounds the run took (0 for the ordinary arm)
     "tail_tokens": int,     # the tail row's real tokens (0 for the ordinary arm)
     "tokens": [int],        # the greedy generated ids
     "last_logprobs": [float]}  # the logprobs of the last generated position, top-k

THE ARM IS THE SWITCH, NOT AN ARGUMENT. `cp4` means CP4 is on (the default on four ranks, i.e.
`DEBUG_DISABLE_RESIN_DS41_CP4` is unset or `0`); `ordinary` means it is set to `1`. The mode asserts that, so a
run whose environment disagrees with its arm name fails instead of
writing a dump that compares the same path to itself -- which is the mistake the needle gate made and recorded
in `af10931`.

WHY THE PROMPT IS EXACTLY ONE ROUND PLUS A TAIL. The tail row is the only prefill CP4 deliberately does not
serve, and it reads the KV and Engram Context the round wrote. A prompt that fills whole rounds never
exercises that read. `RESIN_TAIL_BOUNDARY_TAIL` sets the tail (default 64, well under the 176-token window
ring, so the tail is genuinely a tail and not a small round).
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _tokens_to_length(recipe, tokens: list[int], target: int) -> list[int]:
    """Extend or trim `tokens` to exactly `target`, keeping it a well-formed chat render where it can.

    The prompt is prose filler sized to the target, rendered through the recipe's own chat template (this is
    an instruct model; raw BPE makes it emit prose-shaped noise, which is what the first needle harness did).
    The render adds template tokens, so the size is iterated rather than assumed.
    """
    from resin.recipe import Message, RenderOptions, Role, Text

    def render(copies: int) -> list[int]:
        filler = " ".join(
            f"Volume {i} of the southern basin survey records the snowfall of {1850 + i % 170}, "
            f"the thaw dates of {i * 3 % 28 + 1} April, and the lake level at gauge {i * 17 % 941}. "
            for i in range(max(1, copies))
        )
        return list(recipe.render([Message(Role.USER, [Text(filler)])], options=RenderOptions()).token_ids)

    copies = max(1, target // 30)
    rendered = render(copies)
    for _ in range(6):
        if len(rendered) >= target:
            break
        copies = max(1, int(copies * target / max(1, len(rendered))))
        rendered = render(copies)
    # trim from the FRONT, so the tail of the prompt (the part the tail row reads) is the render's own end
    return rendered[-target:] if len(rendered) > target else rendered


def run_tail_boundary(engine, raw, spec, checkpoint, options, arm: str) -> int:
    """One greedy generation on one arm; writes the dump the gate compares."""
    from deploy.models import create_recipe
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    switch = os.environ.get(C4.DISABLE_ENV)
    cp4_on = not C4.debug_disabled(switch)
    if (arm == "cp4") != cp4_on:
        raise SystemExit(
            f"arm {arm!r} but {C4.DISABLE_ENV}={switch!r}: the arm is the switch, and a dump from the wrong "
            f"switch compares a path to itself"
        )

    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    round_tokens = C4.RANKS * C4.TP  # one round: the shipped 4 * 1,024, never an environment value
    tail = int(os.environ.get("RESIN_TAIL_BOUNDARY_TAIL", "64"))
    target = round_tokens + tail
    answer = int(os.environ.get("RESIN_TAIL_BOUNDARY_ANSWER", "16"))

    recipe = create_recipe(
        spec,
        checkpoint,
        runner=raw,
        tokenizer_checkpoint=(options.get("text") or {}).get("tokenizer_checkpoint"),
    )
    tokens = _tokens_to_length(recipe, [], target)
    if len(tokens) != target:
        raise SystemExit(f"the prompt rendered to {len(tokens)} tokens, not the requested {target}")

    params = __import__("resin._resin", fromlist=["SamplingParams"]).SamplingParams(
        max_output_tokens=answer, temperature=0.0, prompt_logprobs=True
    )
    lease = engine.submit(tokens, sampling_params=params)
    want = getattr(lease, "request_id", None)
    out: list[int] = []
    last: list[float] = []
    for _ in range(answer + 8):
        for event in engine.step():
            if want is not None and event.request_id != want:
                continue
            out.append(int(event.token_id))
            # the logprobs of the newest generated position; the gate compares the last one
            last = [float(v) for v in (getattr(event, "logprobs", None) or [])]
        if len(out) >= answer:
            break
    if getattr(engine, "cancel", None) is not None:
        try:
            engine.cancel(lease)
        except Exception:  # noqa: BLE001 - a finished request has nothing to cancel
            pass

    out_dir = Path(os.environ.get("RESIN_TAIL_BOUNDARY_OUT", "/tmp/ds41-tail-boundary"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{arm}.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "prompt_tokens": len(tokens),
                # one round, then the tail as its own ordinary row; the ordinary arm runs no round at all
                "rounds": 1 if cp4_on else 0,
                "tail_tokens": tail if cp4_on else 0,
                "tokens": out,
                "last_logprobs": last,
            }
        )
    )
    print(f"[tail-boundary] arm {arm} prompt {len(tokens)} -> {out_dir / (arm + '.json')}", flush=True)
    return 0
