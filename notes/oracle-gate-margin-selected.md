# The margin-selected gate: 292 of 292 gated decisions agree

The first correctness gate on this project that can fail, and it passed.

**The criterion, stated before the data** (`/data/nat/Models/GGUF/reference/gate-selection.json`, written before
the Wright side was run): *any id divergence on a prompt whose reference per-step margin never fell below 2.0
nats is a defect.* Forty candidate prompts were run against llama.cpp; **ten cleared 2.0 nats** and form the
gate, covering **292 token decisions**. The worst passing margin is **2.3294 nats** (`repeat_decl`, step 6).

## Result

**10 of 10 prompts match on ids. 292 of 292 gated decisions agree. Zero divergences.**

| prompt | prompt tok | generated | verdict |
|---|---|---|---|
| `seq_even` | 29 | 32 | match |
| `seq_odd` | 23 | 32 | match |
| `seq_pow2` | 20 | 32 | match |
| `seq_fib` | 29 | 32 | match |
| `seq_countdown` | 29 | 32 | match |
| `seq_lower` | 16 | 32 | match |
| `seq_doubleletter` | 10 | 32 | match |
| `code_sql` | 7 | 4 (EOS at index 3, honoured) | match |
| `repeat_decl` | 24 | 32 | match |
| `repeat_pattern` | 13 | 32 | match |

Every prompt was run **twice in the same process** and reproduced exactly, so no contamination artefact can be
mistaken for a gate failure. Reference `prompt_tokens` were fed **verbatim** (no chat template, no
re-tokenisation), greedy, `stop_token_ids=[1]`, cap 32. All ten are under `CP4_MIN_TOKENS`, so **this measured
the ordinary path only**; CP4 still has no oracle.

## The second claim, which is the one to quote later

Because no gated decision ever had the reference within 2.33 nats of indifference, a clean pass also says:

> **Wright's arithmetic differs from llama.cpp by less than 2.33 nats on every one of 292 decisions the
> reference held by at least 2.33 nats.**

That is an empirical bound on the implementation difference, measured rather than assumed — and it is what
makes `math`'s ~2.4-nat `.`/`\n` split readable as an implementation difference at an indifferent position
rather than a defect. Two claims from one run.

## What the prompt selection taught us, and it inverts the intuition

**Short arithmetic and short factual prompts are the worst gate material in the set:** `2 + 2 =` bottoms out at
**0.2658** nats, `3 ** 3 =` at **0.0097**, `seq_pow10` at **0.0086**, `seq_alpha` at **0.0504**. The prompts one
would naturally reach for as "obviously deterministic" are exactly where the reference is nearly indifferent.

**Long forced sequences and declarative repetition are the instrument:** `seq_even` 4.44, `seq_countdown` 4.44,
`seq_lower` 4.39, `seq_fib` 3.34. So retrieval-by-repetition is better gate material than arithmetic — the
opposite of what the `copy` result suggested, because `copy` failed as a gate due to indifference at its first
step, not because repetition is a weak shape.

## Limits, stated

* **The ordinary path only.** Every prompt is below `CP4_MIN_TOKENS`.
* **One oracle.** A pass is agreement with llama.cpp on this checkpoint at these margins, not a proof of
  correctness; the 30 diagnostic prompts (below 2.0 nats) are not evidence either way.
* **A pass at ≥ 2.33 nats does not bound the difference below that.** It is an upper bound on the *decisions*,
  not a per-logit bound.
