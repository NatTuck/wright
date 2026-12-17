# The 20k prefill gate: CP4's prefill is correct at 20,480 tokens on the SAME WEIGHTS, solo and batch-2

**Result: PASS on every acceptance criterion, against an independent llama.cpp oracle built from the same
snapshot Wright loaded.** 48 of 48 reference decisions were held by >= 2.0 nats and all 48 matched, id for id,
on both prompts, in both arms, over a 24-token continuation — not only at token 0. A teacher-forced boot added
16/16 prefill positions. Both boots' verdict lists are **empty**: no defect, no unclassified, no invalid arm.

## Provenance, which had to be fixed before this number meant anything

The first two boots loaded `DeepSeek-V4.1-Flash/snapshots/dba1be0a…` while the oracle's GGUF was converted from
`DeepSeek-V4.1-Flash-1017/snapshots/1bae0e10…`. Those are **not the same weights**, measured directly:

| | 1017 `@1bae0e10…` (the oracle's source) | `DeepSeek-V4.1-Flash@dba1be0a…` |
|---|---|---|
| `config.json` | blob `09917a9139b2…` | **same blob** — identical config |
| `model.safetensors.index.json` | md5 `d6c52eae…` | **identical** — same tensor names, shards, offsets |
| shard 1 size | 970,533,624 B | identical size |
| values | — | `aligner.w1.weight` bf16 differs on **98.07 %** of elements; expert `w1.weight` is int8 in both and differs on **40-47 %** of codes (mean 8 steps, max 170 on a ±128 range) |

So the earlier 48/48 was a **cross-artifact** result: two different numeric artifacts of one architecture. It is
kept on disk and labelled as such (`report2.json`, `report-final.json`, `report-tf.json`), because "two
quantizations of DSv4.1-Flash agree on 48/48 robust decisions" is a real observation — but it is not the same
claim as a same-weights pass.

**The final boot closes that.** `DS41_CHECKPOINT` was set to the 1017 snapshot, recorded in the report with its
own identity:

```
checkpoint.path          …/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
checkpoint.config_sha256 8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879
checkpoint.index_sha256  74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8
reference.sha256         ba101838a8573c93576ce28d78e3e5b1791089722428f6ede92f8d0188296fe6  (242,455 B, both prompts)
```

The oracle's provenance is independently established, not assumed: the GGUF's `general.name` **is** the snapshot
hash `1bae0e10…`, and 75,224,320 bytes of routed-expert data from the GGUF matched the 1017 shards **bit for
bit** — a check that could not have passed against the Flash snapshot, whose codes differ on 40-47 % of elements.

**A correction to the earlier note, which said the GGUF's experts were dequantized.** They are not. `-bf16` in
the filename describes the dense weights and the Engram PLE table only; the routed experts are stored as
**MXFP4 with `raw_dtype`** straight from `repack_mxfp4_blocks` and never pass through a float. The GGUF census is
F32 571 · BF16 352 · **MXFP4 120** (= 40 layers x 3 projections). So the cross-artifact comparison was 1017's
exact fp4 codes against Wright's quantization of the Flash snapshot, and the expert-code term dominated it.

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

**Same-weights artifacts (the result above):** `/tmp/cp4-design/pgate/report-1017.json` (raw boot, primary arms
+ teacher forcing in one process) and `report-1017-final.json` (the offline comparison, carrying the reference
sha256 and the robust-step counts), with `boot-1017.log`.

**Cross-artifact artifacts, kept and labelled as such:** `report2.json`, `report-final.json`, `report-tf.json`,
`boot2.log`, `boot-tf.log`, and `boot.log` (the boot that died on the CP4 top-logprob gap).

## The result

| prompt | first token (the prefill's own output) | reference margin at step 0 | solo vs reference | batch-2 vs reference | solo vs batch-2 |
|---|---|---|---|---|---|
| `p20k_up` | 223 | **4.3649 nats** | **24/24 ids match** | **24/24 ids match** | **24/24 identical** |
| `p20k_down` | 223 | **4.7325 nats** | **24/24 ids match** | **24/24 ids match** | **24/24 identical** |

Both prompts were also run twice solo (`solo2`), and the repeat control is per prompt: **both repeats matched
24/24**. Every one of the six primary arms reported `terminal: true`, `n 24/24`, `eos_at: null`, `failure: null`
and `cached_tokens: 0` — recorded per arm, because a cut-off or failed arm sharing a prefix with another used to
compare equal and read as agreement.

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

The gate now records this **per position, from the model's own router**, so the report cannot be read as
claiming otherwise:

```
pos 0  prompt 20480  rows 5  cp4_rows 3  last_row length 4096  cp4 true   -> decided by a CP4 round
pos 1  prompt 20481  rows 6  cp4_rows 3  last_row length    1  cp4 false  -> decided by an ORDINARY TAIL row
pos 2  prompt 20482  rows 6  cp4_rows 3  last_row length    2  cp4 false  -> decided by an ORDINARY TAIL row
pos 3  prompt 20483  rows 6  cp4_rows 3  last_row length    3  cp4 false  -> decided by an ORDINARY TAIL row
```

So a match at positions 1-3 is evidence about the tail reading the rounds' published state; it is **not**
evidence about a CP4 round at 20,481 tokens. Both are prefill decisions, which is what makes positions 1-3
prefill-visible at all. The 5-vs-6 step count is the same fact measured a second way.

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
2. **`CP4_WRITE` depends on the environment.** It is `row_tokens(cp4.TP)` = 4,096 in a CP4 process and `TMAX`
   = 2,048 without `RESIN_DS41_CP4`, evaluated at import. A CPU check read 2,048 and nearly sized both the row
   split and the step budget from it. (`cp4.TP` itself is a shipped constant, 1,024 tokens a rank, and is no
   longer an environment variable: an override on a geometry this load-bearing is a way to boot a
   configuration nothing was measured on.)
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

RESIN_PREFILL_GATE_TF=4 /tmp/cp4-design/pgate-tf.sh   # the CROSS-ARTIFACT teacher-forced boot (superseded)

/tmp/cp4-design/pgate-1017.sh                 # THE same-weights boot: 1017 checkpoint, primary + TF together
python scripts/prefill_gate_compare.py \
  --report /tmp/cp4-design/pgate/report-1017.json \
  --reference /data/nat/Models/GGUF/reference/reference-20k.json \
  --out /tmp/cp4-design/pgate/report-1017-final.json
```

`tests/test_ds41_prefill_gate.py` (20 tests) pins every judgement the gate makes, including that the detector
can return the other answer: blinding `_verdicts` fails five tests and restoring it passes all twenty.
