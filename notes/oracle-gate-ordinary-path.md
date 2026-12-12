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
| `math` | diverge | 2 | **2.19 nats** | **NOT a near tie — a real defect** |

## `math` is the finding

Wright: ` 391\n391 + 17 = 408\n408 / 24 = 17\n` — reference: ` 391. 391 + 17 = 408. 408 / 23 = 17.`
(`16` = `.`, `201` = `\n`, `223` = space.)

At index 2 Wright puts `\n` at **-0.737** and the reference's `.` at **-2.925: a 2.19-nat margin.** The same
preference recurs at indices 9 and 20. A stable 2.19-nat preference is far outside "floating point precision
causing near tie flips" (GOAL.md's allowance) — it is a systematic format bias, and a bias is far easier to
find than a perturbation: the thing to look for is a small stable logit difference on the `.`/`\n` pair.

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

## What this gate cannot say

* It measured the **ordinary path only**. Every prompt is below `CP4_MIN_TOKENS`.
* The margin is **one-sided** until `gguf-oracle`'s per-step table lands. One side saying "it was close" is
  weaker than both sides agreeing the top two were within noise of each other.
* Wright runs fp8 weights on four Gaudi cards; the reference runs bf16 MXFP4 on CPU. A margin comparison is
  meaningful as "were the top two close on both sides", never as "the logits agree".
