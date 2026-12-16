"""The CP4 tail boundary: a round plus a short tail must equal the same prompt served wholly ordinarily.

WHY THIS IS ITS OWN GATE. The tail row is the one prefill the CP4 path deliberately does not serve (it is
shorter than the round's window ring, cannot be padded, and would be ~95% padding inside a round). The
ordinary path serves it -- and it reads the KV and the Engram `Context` that the ROUND before it wrote. That
is a real boundary between two implementations, and the round publishes its 176 real rows into every rank's
per-layer window ring for exactly this reason. If the boundary is wrong, this test fails, and then the whole
tail mechanism is unsound -- which is a bigger finding than the fallback this change removed.

WHAT IT COMPARES. One prompt of ``one round + tail`` tokens, served two ways:

  arm CP4     CP4 on (the default on four ranks; `DEBUG_DISABLE_RESIN_DS41_CP4` unset): the round, then the tail as an ordinary row.
  arm ordinary `DEBUG_DISABLE_RESIN_DS41_CP4=1`: the whole prompt, one ordinary row at a time.

The oracle is the second arm. It is the *older, more exercised* implementation, so a disagreement is
evidence about the round's published state, not about the ordinary path. Greedy, temperature 0, so the
comparison is on token ids; the prompt logprobs of the final position are compared too, because a tail that
reads the wrong KV can still produce the same argmax.

WHY IT SKIPS. The two arms are two processes (the switch is a process-level environment variable), and each
is a full four-rank boot. This file therefore does not boot anything: it compares two dumps that
``scripts/tail_boundary.py`` writes, one per arm, and skips with the exact command when they are absent. A
gate that cannot run in the iteration loop must still be written down, or the boundary is unverified and
nobody notices -- which is how the odd-round delegation survived as long as it did.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

DUMP = Path(os.environ.get("RESIN_TAIL_BOUNDARY_OUT", "/tmp/ds41-tail-boundary"))
TAIL = int(os.environ.get("RESIN_TAIL_BOUNDARY_TAIL", "64"))
from resin_models_gaudi.deepseek_v41 import cp4 as C4  # noqa: E402

ROUND = C4.RANKS * C4.TP  # one round, the shipped 4,096: the width is a constant, not an environment value


def _load(arm: str):
    path = DUMP / f"{arm}.json"
    if not path.exists():
        pytest.skip(
            f"{path} is missing: run the two arms, one process each, through the bench harness "
            f"(scripts/bench.py) -- it owns the ranks and the model load. Set "
            f"RESIN_TAIL_BOUNDARY_ARM={arm} and RESIN_TAIL_BOUNDARY_OUT={DUMP}, and for the cp4 arm also "
            f"DEBUG_DISABLE_RESIN_DS41_CP4=1. The mode refuses an arm whose switch disagrees with "
            f"its name, so a mis-set environment fails instead of comparing a path to itself."
        )
    return json.loads(path.read_text())


def test_a_prompt_of_one_round_plus_a_tail_matches_the_ordinary_path():
    """The boundary: the tail row must see exactly the KV and Engram history the round wrote."""
    cp4 = _load("cp4")
    ordinary = _load("ordinary")
    assert cp4["prompt_tokens"] == ordinary["prompt_tokens"], (
        "the two arms were run on different prompts, so nothing here is a comparison"
    )
    assert cp4["prompt_tokens"] == ROUND + TAIL, (
        f"the prompt is {cp4['prompt_tokens']} tokens, not one round ({ROUND}) plus a tail ({TAIL}): this "
        f"gate is about the boundary, and off it it measures something else"
    )
    assert cp4["rounds"] == 1, f"the CP4 arm ran {cp4['rounds']} rounds, not one"
    assert cp4["tail_tokens"] == TAIL, (
        f"the CP4 arm served a {cp4['tail_tokens']}-token tail, not {TAIL}: the split changed and this gate "
        f"no longer covers the boundary"
    )
    assert ordinary["rounds"] == 0, "the ordinary arm ran a CP4 round"

    want = np.asarray(ordinary["tokens"], np.int64)
    got = np.asarray(cp4["tokens"], np.int64)
    if not np.array_equal(want, got):
        first = int(np.flatnonzero(want != got)[0]) if want.shape == got.shape else 0
        raise AssertionError(
            f"the round+tail arm diverged from the ordinary arm at generated token {first}:\n"
            f"  cp4      {got[:16].tolist()}\n"
            f"  ordinary {want[:16].tolist()}\n"
            f"The tail row reads the KV and Engram history the round published; a disagreement here is a "
            f"publication defect, not a tail defect."
        )


def test_the_tail_position_s_logprobs_match():
    """A tail that reads the wrong KV can still produce the same argmax, so the distribution is compared too.
    Tolerance is fp32 near-tie noise, not a correctness allowance: a real boundary defect moves a head
    probability by whole nats."""
    cp4 = _load("cp4")
    ordinary = _load("ordinary")
    got = np.asarray(cp4["last_logprobs"], np.float64)
    want = np.asarray(ordinary["last_logprobs"], np.float64)
    assert got.shape == want.shape, (got.shape, want.shape)
    worst = float(np.max(np.abs(got - want)))
    assert worst < 1e-3, (
        f"the last prefill position's logprobs differ by {worst:.4g} between the round+tail arm and the "
        f"ordinary arm; the tail row is reading state the round did not publish correctly"
    )
