# The 20k prefill gate: CP4 agrees with the oracle on 48/48 robust decisions — and the checkpoints are NOT the same weights

**Result: 48 of 48 reference decisions were held by >= 2.0 nats and all 48 matched, id for id, on both prompts,
in both arms, in a 24-token continuation — not only at token 0.** The same boot reproduced it, and a
teacher-forced boot added 16/16 prefill positions.

**But this is a CROSS-ARTIFACT comparison, not a same-weights one, and that must be read before the numbers.**
The boots loaded `DeepSeek-V4.1-Flash/snapshots/dba1be0a…`; the llama.cpp oracle was built from
`DeepSeek-V4.1-Flash-1017/snapshots/1bae0e10…`. Measured directly on the two snapshots:

| | 1017 `@1bae0e10…` (the oracle's source) | `DeepSeek-V4.1-Flash@dba1be0a…` (what these boots loaded) |
|---|---|---|
| `config.json` | blob `09917a9139b2…` | **same blob** — identical config |
| `model.safetensors.index.json` | md5 `d6c52eae…` | **identical** — same tensor names, shards, offsets |
| shard 1 size | 970,533,624 B | identical size |
| shard 1 values | — | **different**: `aligner.w1.weight` bf16 differs on **98.07 %** of elements (max abs diff 0.0099 against a mean magnitude of 0.0132); expert weights are `int8` in both and differ on **40-47 %** of elements (mean 8 code steps, max 170) |

So they are one architecture in two **different numeric artifacts**, not one weight set in two containers. The
expert-code differences are far too large to be a rounding of the same values. **A same-weights verification
requires Wright to load the 1017 snapshot, and that boot has not been run** — it is the next action, pending a
confirmation of the target. Until then the honest statement of this result is: *two different quantizations of
DSv4.1-Flash agree on every one of 48 robust decisions at 20,480 tokens, solo and batch-2.* That is worth
having — the robust-margin criterion is exactly what makes a cross-artifact comparison meaningful, since a
4.36-nat decision cannot be flipped by quantization noise — but it is not the same claim as "Wright reproduces
the reference on the same weights".

The shape that ships had never been gated. Every earlier gate ran at 64 tokens (the alignment check) or on
prompts under 8192 (the whole oracle set), i.e. on the ordinary full-layer path only. Above 8192 the last rows
of a prompt are CP4 rounds, and the last row is the one whose output the first generated token comes from.

## Configuration (the production one, no debug flags)

| | |
|---|---|
| prompts | `p20k_up` (ascending run), `p20k_down` (descending run), 20,480 ids each |
| shared prefix | 20,434 ids, identical by construction; distinct tails 46 ids each |
| rows | 5 of 4,096; ends 4,096 / 8,192 / 12,288 / 16,384 / 20,480 |
| CP4 rows | **3** per request (ends 12,288, 16,384, **20,480**) — the first two rows are ordinary |
| CP4 rounds the profiler counted | **60** = 5 requests x 3 rounds x 4 ranks |
| arms | `A_solo`, `B_solo`, `A_solo2` (contamination control), `A+B_batch`, 24 generated tokens each |
| engine | CP4 on, TP 1024, prefix caching on, capacity 24,576, `prefill_rows_per_step=1` |
| off | `CP4_DEBUG`, `SECTION_DEBUG(_DUMP)`, `ARENA_ZERO`, `SCRATCH_POISON`, `BOUNDARY_PROBE`, `IXCAP`, `DUMP_STEP` |

Artifacts: `/tmp/cp4-design/pgate/report2.json` (raw boot), `report-final.json` (offline comparison against the
completed reference), **`report-tf.json`** (the teacher-forced boot, raw and separate), `boot2.log`,
`boot-tf.log`, and the boot that failed first, `boot.log`.

## The result

| prompt | first token (the prefill's own output) | reference margin at step 0 | solo vs reference | batch-2 vs reference | solo vs batch-2 |
|---|---|---|---|---|---|
| `p20k_up` | 223 | **4.3649 nats** | **24/24 ids match** | **24/24 ids match** | **24/24 identical** |
| `p20k_down` | 223 | **4.7325 nats** | **24/24 ids match** | **24/24 ids match** | **24/24 identical** |

- **Every** one of the 48 reference decisions was held by >= 2.0 nats (both prompts' minimum is their own step
  0: 4.3649 and 4.7325, so the first-token decision is also each prompt's *least* robust one and still clears
  the threshold by more than 2x). There were therefore **no low-margin divergences to classify** — the
  classification machinery had nothing to excuse.
- **`solo` vs `solo2`: identical** (24/24). The known cross-request contamination did not appear in this gate:
  three submissions of the same 20,480-token prompt in one process gave one answer. That is one data point on
  one prompt shape, not a fix and not a general claim.
- Steps per arm: **29 solo** (5 prefill rows + 24 decode) and **34 batch** (10 interleaved prefill rows + 24
  decode). The 34 is the measurement that says what the batch arm actually did: the scheduler served **one row
  per step** (`prefill_rows_per_step=1`), so batch-2 at 20k is two interleaved single-row prefill streams, not
  a fused 2-row prefill. See the limits below.
- `cached_tokens = 0` on all five arms. Prefix caching was **enabled** but never **hit**: every arm started
  from a cleared cache and both requests in the batch were admitted before the first step, so the shared
  20,434-token prefix was recomputed every time.

## What is directly evidence about the PREFILL, and what is not

Token 0 is the argmax over the prefill's last column, so it is the prefill's own output — that is the direct
prefill gate, and it passes on a robust decision for both prompts. Tokens 1-23 are a decode chain: they match
the reference exactly, which is strong evidence that the whole continuation is right, but it is **not**
evidence about the prefill on its own.

### The teacher-forced confirmation: positions 0-3, all prefill, all correct

A second boot walked the reference's own first four tokens as a **growing prefill** (`prompt + reference[:j]`,
one token out) for both prompts, solo and batch-2 — 4 positions x 2 prompts x (1 solo + 1 batch of 2) = **16
requests**, and **16 of 16 matched**:

| prompt | pos | prompt tokens | steps solo/batch | reference | Wright solo | Wright batch | margin (nats) |
|---|---|---|---|---|---|---|---|
| `p20k_up` | 0 | 20,480 | 5 / 10 | 223 | 223 | 223 | **4.3649** |
| `p20k_up` | 1 | 20,481 | 6 / 12 | 3712 | 3712 | 3712 | **8.0953** |
| `p20k_up` | 2 | 20,482 | 6 / 12 | 553 | 553 | 553 | **7.6322** |
| `p20k_up` | 3 | 20,483 | 6 / 12 | 14 | 14 | 14 | **5.3535** |
| `p20k_down` | 0 | 20,480 | 5 / 10 | 223 | 223 | 223 | **4.7325** |
| `p20k_down` | 1 | 20,481 | 6 / 12 | 21772 | 21772 | 21772 | **5.7870** |
| `p20k_down` | 2 | 20,482 | 6 / 12 | 2225 | 2225 | 2225 | **7.5911** |
| `p20k_down` | 3 | 20,483 | 6 / 12 | 14 | 14 | 14 | **6.1774** |

Each position is compared against **its own** reference margin, not a prompt-level minimum. Every one of the 16
decisions was held by the reference by at least 4.36 nats — more than twice the 2.0-nat threshold — and every
one matched, in both arms. `cached_tokens` was 0 in all 16.

**What each position actually exercises, which is not the same thing at 0 as at 1-3.** Forcing a token makes
the prompt 20,481 / 20,482 / 20,483 tokens, and `MIN_ROUND_TOKENS` is 176, so `plan_route` returns an **allowed
tail** for a row shorter than that (verified directly: row lengths 1-4 give `round=None, refusal=False`). So:

- **position 0** (20,480 tokens, five rows) is decided by the last **CP4 round** — a recheck of the primary
  result on the pure CP4 path;
- **positions 1-3** (20,481-20,483 tokens, **six** rows: 5 x 4,096 plus a 1-3 token tail) are decided by an
  **ordinary tail row reading the KV the CP4 rounds wrote** — the round-to-tail boundary, not a CP4 round.

The step counts in the table are the measurement that says so: 5 steps at position 0 and **6** at positions 1-3,
the extra step being the tail row. So a match at positions 1-3 is evidence about the tail reading the rounds'
published state; it is **not** evidence about a CP4 round at 20,481 tokens. Both are prefill decisions, which is
what makes positions 1-3 prefill-visible at all.

The same boot re-ran the five primary arms and reproduced them exactly (both prompts 24/24 against the
reference, solo and batch, verdict list again empty), so the primary result has now been observed in two
independent processes.


## Two limits, stated with the result

1. **The batch arm is not a fused 2-row prefill.** A CP4 round is one row, the runner declares
   `prefill_rows_per_step=1`, and the scheduler truncates a prefill cohort to a single row. So the batch arm
   proves that *queueing* a second request changes nothing; it does not prove that a 2-row fused prefill would
   be correct, because none ran.
2. **Token 0 is the same id (223) for both prompts**, so it does not by itself distinguish the ascending from
   the descending continuation; token 1 does (3,712 vs 21,772) and matches. The first-token gate is still a
   robust decision (223 beat 4,588 by 4.36 nats in the reference) — it is simply not the *discriminating* one.

## A product finding this gate produced, which is not about prefill

**On the CP4 path, `top_logprobs > 0` fails the request.** The first boot died on its first sampled token with
`RuntimeError: runner did not return requested top logprobs`. The cause is a capability gap, not a bug in the
gate:

- `crates/resin-py/src/lib.rs:2193-2235` (`validate_requested_logprobs`) requires, for each scored token, 1..=k
  entries in `ForwardOutput.top_indptr` / `top_token_ids` / `top_logprobs`.
- `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:404-416` (the CP4 sample path) returns
  `ForwardOutput(token_ids, token_indptr, logprobs, logprob_indptr)` and fills **none** of the `top_*` arrays.
  `deepseek_v41` never calls `common/scoring.py:score_columns`, which is the helper that would.
- The **ordinary** path computes top-k host-side in `resin/backend/sampling.py:format_output` from full logits,
  which is why every earlier gate at <= 8192 tokens could read `event.logprobs.top_logprobs`.

So a standard serving feature works below 8192 tokens and hard-fails above it. The gate now runs **ID-only** and
records `wright_top5_requested: 0` plus the reason, because the acceptance criterion is the *reference's*
margins — the correct side of the comparison — and Wright-side top-5 is a diagnostic, not the criterion. The
gap is left as a separate finding; nothing in the model was changed to make the gate pass.

## Instrument traps this gate walked into, all now closed

1. **`model.cp4_round()` is dead code.** The gate asked it for its per-row path claim. Nothing in the serving
   path calls it, so the split would have described a function that never runs. It now calls `C4.plan_route`
   (what `runner.py:290` calls), one row per plan, exactly as the runner does, and records a refusal as a
   refusal rather than as `cp4: False`.
2. **`CP4_WRITE` depends on the environment.** It is `row_tokens(CP4_TP)` = 4096 in a CP4 process and `TMAX` =
   2048 without `RESIN_DS41_CP4`, evaluated at import. A CPU check read 2048 and nearly sized both the row
   split and the step budget from it.
3. **A reference that exists is not a reference that is readable.** `gguf-oracle` writes results incrementally
   and closes the JSON only at the end, so `Path.exists()` is true for the whole run while the file is invalid.
   The gate treats an unparseable reference as absent, says so, and the report records the reference's sha256,
   byte count and **which prompts it actually covers** — the first boot compared against a file covering
   `p20k_up` only and labelled it `partial: true`.
4. **A `finally` that raises buries the real error.** Ten sites in `scripts/bench.py` wrote the follower ranks'
   empty result file into a temp directory the harness had already removed, so every rank printed a second
   traceback (`FileNotFoundError: .../results.json`) after the real one. All ten now go through
   `_empty_report()`, which recreates the directory and swallows only that `OSError`.

## Reproducing

```
/tmp/cp4-design/pgate.sh                       # the boot (production config, ID-only)
                                               # NOTE: it loads DS41_CHECKPOINT=dba1be0a, i.e. the CROSS-ARTIFACT
                                               # comparison. For a same-weights gate set DS41_CHECKPOINT to
                                               # /data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
python scripts/prefill_gate_compare.py \
  --report /tmp/cp4-design/pgate/report2.json \
  --reference /data/nat/Models/GGUF/reference/reference-20k.json \
  --out /tmp/cp4-design/pgate/report-final.json     # the offline comparison, no device

RESIN_PREFILL_GATE_TF=4 /tmp/cp4-design/pgate-tf.sh   # the teacher-forced confirmation (16 requests)
```

`tests/test_ds41_prefill_gate.py` (20 tests) pins every judgement the gate makes, including that the detector
can return the other answer: blinding `_verdicts` fails five tests and restoring it passes all twenty.
