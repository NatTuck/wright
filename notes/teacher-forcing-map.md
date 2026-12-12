# Teacher-forcing: which divergences are path-independent (defects) and which are indifference

The reference's continuation walked as a **growing prefill**: for each case, submit `prompt + want[:k]` as the
PROMPT, read ONE generated token (`max_output_tokens=1`, no `stop_token_ids`), compare with `want[k]`. Every
step is prefill, so no decode chain is involved beyond one token.

The reading, stated before the numbers: **a divergence that SURVIVES teacher-forcing is path-independent — the
wrong logit is wrong from any conditioning, so it is a defect, and it is prefill-visible, so a tensor dump can
name the layer. One that DISAPPEARS is path-dependent — the model continues happily on the reference's path
once pushed onto it, which is the indifference band, whatever a one-sided margin says.**

| prompt | generation divergence | forced first divergence | reading |
|---|---|---|---|
| `capital` | none | none (3/3) | control ✅ |
| `fib` | none | none (1/1) | control ✅ |
| `count` | none | none (32/32) | control ✅ |
| `ngram` | none | none (32/32) | control ✅ |
| `code2` | 27 | **none (32/32)** | **path-dependent ⇒ indifference band** |
| `copy` | 0 | 0 (0/1) | path-independent; the EOS/continue coin flip |
| `story` | 19 | **21** | path-independent, and **later** than in generation |
| `math` | 2 | **2** | **path-independent ⇒ a defect** |

## The controls all pass, and that is what licenses the rest

All four matching prompts follow the reference for **all 32 positions** under forcing. So matching by
generation and following under forcing agree for every control — the two instruments are measuring the same
thing. Without this column the table would be a list of verdicts, and a control that is silently fine looks
exactly like one that is silently broken.

## `math` is a defect after all — on independent evidence, not the margin

It leaves at position **2 under forcing**, the same position as in generation. Conditioned on the reference's
own path, the wrong logit is still wrong. That is the definition of a path-independent defect, and it does not
use the reference's margin at all — so `math` is upgraded from "not explained by indifference, pending the
reference's margin" to **a defect**, by a different mechanism. The margin from `gguf-oracle` now becomes
corroboration rather than the decision.

**It is prefill-visible**, which is the practical payoff: `result_output` at the diverging position, then
`result_norm`, then `l_out` per layer, brackets the layer. That is naming the defect rather than
characterising the symptom.

## `code2` is explained: path dependence

It diverges at 27 in generation and follows the reference for **all 32** positions under forcing. Push the
model onto the reference's path and it stays there, so the 0.376-nat margin in the generation run was the whole
story — the two candidates were close and Wright's own earlier tokens tipped it. **Allowed by GOAL.md's
allowance.** This is the case the one-sided margin could only call "near tie"; forcing classifies it.

## `story` leaves LATER under forcing (21 vs 19) — and that is the most informative outcome

The early part of the path is reproducible; the defect sits further in. So the first divergent *forced*
position (21) is the right starting point for a dump, and collapsing the two numbers into one would have hidden
it. Do not report `story` as "a defect at 19".

## `copy` leaves at 0 under forcing too

Path-independent, but its reference continuation is a single EOS, so forcing tests exactly one position: the
model prefers to continue the string at every conditioning. Consistent with the 0.47-nat reference margin —
Wright is copying `XKCD-7734-QQZX` and failing to stop. The weakest case in the table, as recorded.

## Harness defect found by this run

The mode's non-zero return propagated as a worker failure (`ProcessError: worker rank 0 exited with code 1`,
then `FileNotFoundError: results.json`), so the run's *data* printed in full but the results file was never
written. **A diagnostic mode must exit 0 and write its report on every path** — its verdict belongs in the
report, not in its exit status. Fix before the next run.
