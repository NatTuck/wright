# The ordinary path against the llama.cpp oracle: 4/8 ids, one real defect

Measured 2026-12-12 on the 4-card box, `deepseek_v41-gaudi2-tp4-text`, greedy, `stop_token_ids=[1]`, cap 32,
reference ids fed verbatim (`/data/nat/Models/GGUF/reference/reference-greedy.json`). **Every prompt is under
8192 tokens, so every one took the ORDINARY full-layer path.** The CP4 path has no oracle yet.

## The reproducibility column, and it is the one that changes the reading

**All eight prompts ran TWICE in the same process and reproduced exactly** (zero `UNSTABLE`). So the
contamination is **not present in this gate** at these prompt lengths (5–383 tokens). The four divergences
below are therefore model/numeric differences, not contamination. The 16-identical-prompt contamination was
measured at 4096 tokens; this is consistent with it being a long-context phenomenon, and it means the two
findings must not be conflated.

## The table

| prompt | ids | first divergence | margin (Wright's side) | verdict |
|---|---|---|---|---|
| `capital` | **match** `[11111, 16, 1]` | — | — | EOS predicted and honoured at index 2 |
| `fib` | **match** `[1]` | — | — | EOS honoured at index 0 |
| `count` | **match** 32 ids, zero drift | — | — | 383-token prompt, numeric progression |
| `ngram` | **match** 32 ids, zero drift | — | — | exact sentence repetition ×3 |
| `code2` | diverge | 27 | **0.376 nats** | near tie; three candidates within 0.38 |
| `copy` | diverge | 0 | EOS not in Wright's top-5 | reference stops at 0.47 nats (gguf-oracle) |
| `story` | diverge | 19 | **0.606 nats** | two plausible continuations |
| `math` | diverge | 2 | **2.19 nats** (Wright's *internal* margin) | the one divergence not explained by indifference — **pending the reference's margin** |

## `math`: the one divergence that indifference does not explain — and it is NOT yet a confirmed defect

Wright: ` 391\n391 + 17 = 408\n408 / 24 = 17\n` — reference: ` 391. 391 + 17 = 408. 391 / 23 = 17.`
(`16` = `.`, `201` = `\n`, `223` = space.)

**2.19 nats is Wright's INTERNAL margin between `\n` (−0.737) and `.` (−2.925). It is not the size of the
disagreement with the reference**, and the difference matters:

* if the reference's `.` sits at ≈ −0.2 with its own `\n` far below, the two implementations put `.` about
  2.7 nats apart — a **real numerical defect**, and `math` is the best lead in the table;
* if the reference's `.` sits at ≈ −0.7 with its `\n` at ≈ −0.75, then `.` and `\n` are a near tie on *both*
  sides, the two distributions agree, and the flip is exactly GOAL.md's allowance.

**One number decides it and it is on the reference side** (`gguf-oracle`'s step-2 top-5). Until it lands,
`math` is "the one divergence not explained by indifference", not a defect. Upgrade it, with the number, if
the reference's margin is comfortable.

The later `23`→`24` is downstream of that divergence (Wright re-derives the divisor) and is not a separate
defect.

## The other three are at or near the indifference band

`code2`@27: `1747` @ -1.217 vs `961` @ -1.592, and the trajectory shows the candidates converging (`260` was
the leader at step 26). `copy`@0: Wright *is* copying `XKCD-7734-QQZX` — three times — and failing to stop,
against a reference that stops at a 0.47-nat margin; both are defensible and this is the weakest case in the
table. `story`@19 at 0.606 is borderline.

## Both halves, because either alone misleads

`count` and `ngram` — 32 tokens each, a 383-token prompt, the full 40-layer computation, zero drift — are the
counterweight. The eight prompts are not "the engine is wrong in places"; they are **"the engine differs by
small amounts and that flips an argmax where the model itself is indifferent"**, with one exception: `math`,
where the margin is 2.19 nats and the model is not indifferent at all.

## A structural blind spot in the margin function

**The margin is undefined whenever either side's chosen token is EOS, because `before_eos` truncates both lists
before the comparison runs.** That is why `copy` reads `None`: the reference chose EOS, truncation removed it,
and the lookup for "the reference's token in Wright's top-5" found nothing. This is not a one-line bug to patch
in passing — it is a blind spot in a function that assumes both sides chose a non-EOS token, and the next time
it matters it will matter **silently**. The number must come from the raw per-step capture, not from the margin
field.

## What this gate cannot say

* It measured the **ordinary path only**. Every prompt is below `CP4_MIN_TOKENS`.
* The margin is **one-sided** until `gguf-oracle`'s per-step table lands. One side saying "it was close" is
  weaker than both sides agreeing the top two were within noise of each other.
* Wright runs fp8 weights on four Gaudi cards; the reference runs bf16 MXFP4 on CPU. A margin comparison is
  meaningful as "were the top two close on both sides", never as "the logits agree".
