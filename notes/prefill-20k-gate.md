# The 20k prefill gate: CP4's prefill is correct at 20,480 tokens, solo and batch-2

**Result: PASS on every acceptance criterion, against an independent llama.cpp oracle, on both prompts, in both
arms.** 48 of 48 reference decisions were held by >= 2.0 nats and all 48 matched, id for id, in a 24-token
continuation — not only at token 0.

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
completed reference), `boot2.log`, and the boot that failed first, `boot.log`.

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
evidence about the prefill on its own. Teacher forcing (forcing the reference's first K tokens as prefill, in
solo and batch-2) is what would make positions 1..K-1 prefill-visible; it is the next targeted boot and this
note does not claim it was done.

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
python scripts/prefill_gate_compare.py \
  --report /tmp/cp4-design/pgate/report2.json \
  --reference /data/nat/Models/GGUF/reference/reference-20k.json \
  --out /tmp/cp4-design/pgate/report-final.json     # the offline comparison, no device
```

`tests/test_ds41_prefill_gate.py` (20 tests) pins every judgement the gate makes, including that the detector
can return the other answer: blinding `_verdicts` fails five tests and restoring it passes all twenty.
