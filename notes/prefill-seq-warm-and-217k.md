# Warm prefixes and 217k: what the two boots measured

Two boots, one engine each. Boot 1 is the multi-suite sequence (3k ordinary path, 20k CP4, two broad 20k
shapes) with cold/warm/shared/mixed/batch arms. Boot 2 is the 217k integration gate plus the warm-prefix arms
boot 1 could not answer.

**Headline, stated before the caveats:**

1. **Warm prefix reuse works, exactly at the block floor.** `A_warm` immediately after `A_cold` with no clear
   reported **2,816** cached tokens at 3k and **20,224** at 20k — precisely the declared floors — with
   **identical ids** in both cases. The 20k shared-prefix arm hit the same 20,224.
2. **217k prefill executes.** 217,000 tokens, **53 rows, 51 CP4 rounds, last row 4,008 tokens and a round**, 85
   engine steps, no error. The route is the router's own answer, and the 240 `[cp4hprof]` lines across boot 2 are
   the independent execution evidence.
3. **217k retrieval FAILED, and the 217k warm repeat CRASHED the engine.** The cold answer was not the expected
   access code; the warm repeat died at `sequence 9 starts at position 216832 after a block with no recorded
   tokens`. Both are reported below with their labels, neither is called a Wright implementation defect.

## Boot 1 — oracle-gated arms pass, cache arms were inconclusive for a harness reason

| suite | route (from the run) | arms | result |
|---|---|---|---|
| 3k (`p3k_up`/`p3k_down`, ref margins 3.63001 / 4.69172) | **1 row, 0 CP4 rows** | cold, warm, shared, after-mixed, after-mixed-cleared, B cold | **24/24 ids match the reference in every arm** |
| 20k (`p20k_up`/`p20k_down`, 4.3649 / 4.7325) | 5 rows, **3 CP4** | cold, warm, shared, after-mixed, after-mixed-cleared, warm batch-2 (both members), B cold | **24/24 ids match in every arm** |
| broad (`p20k_code`, `p20k_needle`) | 5 rows, 3 CP4 | code cold/warm, needle cold/warm | **UNCLASSIFIED** — reference margins 0.083 / 0.091 |

168 `[cp4hprof]` lines = **14 twenty-thousand-token requests x 3 rounds x 4 ranks**, exactly.

**`cached_tokens` was 0 on all 24 requests of boot 1, and that is a HARNESS fault, not an engine one.** I never
passed `--prefix-cache`, and its default is off unless a case declares a shared prefix (`scripts/bench.py:1074`,
`:531`). So the Engine was built with no cache and the warm/shared/mixed arms measured a disabled cache. Every
one of them reported **INCONCLUSIVE, never PASS** — the guard fired on my own mistake, which is what it is for.
**Nothing in boot 1 is evidence about the engine's prefix cache.**

## Boot 2 — warm prefixes, and 217k

| request | prompt tokens | cached | steps | ids (first 6) |
|---|---|---|---|---|
| `ctl3k_needle_cold` | 3,000 | 0 | 5 | `[23760, 26655, 1]` |
| `3k_A_cold` | 3,072 | **0** | 35 | `[223, 23600, 18, 14, 223, 23600]` |
| `3k_A_warm` | 3,072 | **2816** | 33 | identical to cold |
| `20k_A_cold` | 20,480 | 2816 | 38 | `[223, 3712, 553, 14, 223, 3712]` |
| `20k_A_warm` | 20,480 | **20224** | 33 | identical to cold |
| `20k_B_shared` | 20,480 | **20224** | 33 | `[223, 21772, 2225, 14, 223, 21772]` |
| `20k_B_cold` | 20,480 | 20224 | 33 | identical to `B_shared` |
| `217k_cold` | **217,000** | 6912 | **85** | `[16259, 6207, 15, 23888, 4157, 15]` |
| `217k_warm` | 217,000 | — | — | **engine error, see below** |

**Warm prefix reuse: PASS at both lengths.** The hit is exactly the declared floor in both cases — 2,816 =
`floor((3072-1)/256)*256`, 20,224 = `floor((20480-1)/256)*256` — which is what a full block-aligned prefix match
looks like, and the ids are byte-identical to the cold run. This is the first measurement in this project of a
warm prefix producing the same answer, as opposed to a cache miss being reported as one.

**Two findings about the clear, recorded because they affect how the cold baselines are read.** Three arms that
asked for `cleared: true` still reported a hit: `20k_A_cold` 2,816, `20k_B_cold` 20,224, `217k_cold` 6,912
(`3k_A_cold` reported 0). So `clear_prefix_cache()` does not empty the cache in this build. The judge marks those
arms INVALID ("the clear did not take"), which is the correct guard, and it means **a `cleared` arm is not a
guaranteed cold baseline** — the only trustworthy cold baseline in boot 2 is `3k_A_cold`. This is a harness/engine
contract mismatch worth its own investigation; it does not affect the warm arms, which never ask for a clear.

**The 217k warm repeat crashed the engine:**

```
resin.backend.distributed.DistributedExecutionError: rank 0: sequence 9 starts at position 216832 after a
block with no recorded tokens
```

216,832 is `floor((217000-1)/256)*256` — the full block-aligned prefix of the 217k prompt. So the planner
matched the prefix, handed the continuation a start position inside it, and the engine refused because the block
at that position carries no recorded tokens. **This is a real, localized defect in warm-prefix continuation at
long context**, and it is the single most actionable result of the two boots: prefix reuse works at 3k and 20k
and fails at 217k, at the boundary between a cached prefix and the row that continues it. It is not a retrieval
result and not a prefill result — the cold 217k prefill completed.

**The 217k retrieval answer: `CONSTRUCTION/SEMANTIC RETRIEVAL FAIL`, not an implementation defect.** The expected
answer ids are `[123318, 6420, 22765, 54, 5929]` (`"QW93-ZT81"`, primary) or `[1646, 57, 6420, 22765, 54, 5929]`
(leading-space alternate); the cold run produced `[16259, 6207, 15, 23888, 4157, 15, …]`. Two things keep this
from being a Wright defect:

- **there is no independent oracle at 217,000 tokens** — a llama.cpp reference is ~80 minutes of prefill against
  a 30-minute cap, so the answer is a *construction* oracle, correct because the needle is in the prompt;
- **llama.cpp failed the same far-needle design at 20,480 tokens** (it produced `7Q2M-8841.` for a `ZQ7X-4412`
  needle, min margin 0.091 nats), so a miss at ten times that distance is not attributable to Wright alone.

The same-construction short control (`ctl3k_needle_cold`, a needle prompt rendered through the recipe template)
stopped after **3 tokens with an EOS** and produced `[23760, 26655, 1]` — it did not answer either. **That
control failed, so by the predeclared rule the 217k retrieval result is INCONCLUSIVE rather than a 217k finding**:
if the construction does not retrieve at 3,000 tokens, a miss at 217,000 says nothing about the compressed path.

## What is NOT claimed

- **No broad-20k coverage.** `p20k_code` and `p20k_needle` are id-stability arms with sub-threshold reference
  margins (0.083, 0.091). The two candidate replacements (`p20k_seq`, `p20k_rep`) have **no reference at all** —
  gguf-oracle's run was killed during its first prefill — and prompts Wright has never been submitted cannot be
  judged by any comparator. Broad coverage remains open.
- **No claim from boot 1 about the cache.** It ran with the cache off.
- **No fused 2-row prefill.** `prefill_rows_per_step=1`: batch-2 is two interleaved single-row streams.
- **No performance claim.** These boots measured ids, hits and routes.

## Boot 2 produced no report file

The crash at `217k_warm` happened inside the request loop, so `report-217k.json` was never written. Everything
above is from `/tmp/cp4-design/pseq/boot-217k.log` (the per-request lines and the traceback) plus
`report.json` from boot 1. The full 217k answer ids beyond the first six are lost with the process; the first six
are enough to establish that the answer is not the expected one.

## Investigation: the 217k warm-resume failure (source only, no device)

**v41-mechanisms' first hypothesis is refuted and must not be cherry-picked.** The tree contains `d15f243`
(and `b83315b`), and `runner.py:386-400` calls `self._context.seen(int(plan.sequence_ids[r]), int(starts[r]),
row_tokens)` with `plan.token_indptr`. The CP4 record loop is present and runs; the missing-record commit is not
the cause.

**What the boot log says, measured rather than inferred.** The 217k cold request had `cached_tokens = 6912`
(the clear bug), so its executed rows start at 6912: the `[cp4hprof]` start list for it is
`6912, 11008, ..., 215808` — 52 CP4 rounds, 4,096 apart. Its last round is `215808..217000` (1,192 tokens). The
**warm** request resumes at 216,832, and `217000 - 216832 = 168`, which is **below `MIN_ROUND_TOKENS` (176)** —
so the warm row is served by the ORDINARY path, not by a round.

**The failing invariant, in `Context` (`crates/resin-gaudi/src/ds41/context.rs`, mirrored in
`tests/ds41_reference.py:700-745`):**

> `before(sequence, pos0, first, ids)` may only fall back to `restore` when the tail of the window block named by
> `ids[pos0/PAGE_TOKENS - 1 - first]` has been fully recorded. `seen()` writes those tails ONLY for page
> boundaries `e` with `e <= end` **and** `e - n >= start` **and** `0 <= block < ids.len()`, and only when
> `self.windows.get(&sequence)` exists — which is populated by `before()`.

So a resume is only safe if, for every logical block before the resume position, some earlier `seen()` ran with a
`before()`-registered window mapping whose `first`/`ids` name that block. The 217k warm request breaks exactly
that: the block ending at 216,832 (block 1693) is `-1` in `tails`, so `restore` refuses.

**Two candidates remain, and they are distinguishable only at run time:**

1. **`first`/`ids` differ between the writer and the reader.** The tail is keyed by the *window block id*
   (`ids[block]`), not by the logical block. The cold request wrote block 1693's tail using its row at 215,808
   (`first` = that row's window start); the warm 168-token row computes `block = 1693 - first_warm` and reads
   `ids_warm[block]`. If the ring assignment for a cached prefix is rebuilt from the resumed row's own start, the
   two ids differ and the lookup lands on a block that was never written.
2. **The writer had no `windows` entry** (intermediate-fowl's observation): if the CP4 path ever calls `seen`
   without a preceding `before` for that sequence, no per-block tails are written at all. This is *weakened* by
   the 20k warm arm, which resumed at 20,224 (a 256-token row, `>= 176`, so a ROUND) and **succeeded** — a
   structural difference between the two cases is the warm row's path, not the writer.

**Which is it — and why no patch yet.** The two candidates need one number from a run: the `first`, `ids[block]`
and `tails[id]` of the failing resume. That is one diagnostic line in `Context::restore` (or its Python mirror),
and it is the next action; a patch written without it would be a guess, and this project has already paid for
guesses of exactly that shape.

**The invariant to enforce regardless of which candidate wins:** *every row, whichever path serves it, records its
full real span before any later request can resume from it.* The natural place is the plan, not the path: record
`(sequence, start, length)` spans unconditionally before path dispatch, so a fallback that forgets `seen` cannot
exist. The RED test that would pin it is a host test over all 53 rows of the 217k plan comparing the recorded
spans to the row spans — it fails today for whichever row is unrecorded, and it names that row.

## Investigation: `clear_prefix_cache()` did not clear

`Engine::clear_prefix_cache` (`crates/resin-core/src/engine.rs:941-947`) forwards to
`kv_resources.clear_prefix_cache()`. The boot-2 hits are all exact multiples of 256 (2,816 = 11x256,
20,224 = 79x256, 6,912 = 27x256), so the *reporting* is block-aligned and consistent; the fault is that the clear
does not invalidate what the planner matches against. v41-mechanisms' lead is unverified: there is a **replica
slab table** separate from the primary (`tests/test_slab_table.py` asserts `again.n > 0, "the replica kept its
prefix"`), and a clear that walks one and not the other leaves the other matching. That needs a source read of
`PagedKvResources::clear_prefix_cache` plus its replica path before any patch.

**What this means for cold baselines, stated so it cannot be misread:** only the **first request after attach** is
a guaranteed cold baseline. Every later arm labelled "cold" is *nominally* cold and must be reported as
INCONCLUSIVE when it shows a hit — which is what the gate does (it marks them INVALID, "the clear did not take").
The warm arms are unaffected, because they never ask for a clear: `A_cold` = request #1, `A_warm` = request #2 is
the one ordering that survives a broken clear, and it is exactly the ordering that produced the 2,816 / 20,224
results above.

## ROOT CAUSE of the 217k warm-resume crash (confirmed by source, fix not yet applied)

`_forward_cp4` calls `self._context.seen(sequence, start, tokens)` per row and **never calls `before`**
(`runner.py:386-400`). `Context::seen` writes its per-window-block tails only when
`self.windows.get(&sequence)` exists, and `windows` is populated **only by `Context::before`**
(`crates/resin-gaudi/src/ds41/context.rs:199-237`, mirrored at `tests/ds41_reference.py:745+`). Every other path
calls `before` first — the ordinary forward, the decode fill and the verify fill all go through
`gaudi_ds41.rs:1846/2184/2252`.

**So every CP4 round records its tokens and writes NO tails.** Nothing fails at the time: a CP4 round never reads
a tail. The failure needs a later request that resumes from the prefix and lands on the ORDINARY path, whose
first action is `before` -> `restore`, which reads the tail of the block before `pos0`:

- **20,000-token warm repeat**: resumed at 20,224, a 256-token row, `>= MIN_ROUND_TOKENS` (176), so it stayed on
  CP4 and never read a tail — it passed, and that is why the bug looked 217k-specific.
- **217,000-token warm repeat**: resumed at 216,832, a **168-token row, below 176**, so it fell back to the
  ordinary path; `restore` read block 1693's tail, which no CP4 round had ever written, and raised
  `sequence 9 starts at position 216832 after a block with no recorded tokens`.

**The invariant, and the real fix.** Recording a row is ONE operation: install the window mapping, then write the
tokens. The fix is a shared `record_row` on the executor that does `blocks(plan, r)` ->
`before(sequence, start, &blocks)` -> `seen(sequence, start, tokens)`, called by `_forward_cp4` instead of a bare
`seen`, so no path can record without installing and the order cannot be got wrong. That is a real fix, not a
fallback: it restores the producer contract that `Context::seen` documents.

**Why it is NOT in the tree yet.** I wrote it (`record_rows` on the ds41 executor, plus the call site) and then
could not verify it: `cargo check -p resin-py` reports "Finished" in 0.1 s even with a deliberate
`compile_error!` appended to `gaudi_ds41.rs`, because that module is behind the `gaudi` feature and the default
feature set does not compile it. **The correct verification is `cargo check -p resin-py --features gaudi`** (and
`maturin develop --release --features gaudi` for the extension). Rather than commit an unverified change to the
model's hot path, I reverted both edits; the tree is exactly as it was at `36637bb`, and this note carries the
diagnosis and the patch shape.

## ROOT CAUSE of the incomplete clear (confirmed by the crate's own test)

`Engine::clear_prefix_cache` -> `PagedKvResources::clear_prefix_cache` (`paged_kv.rs:1150-1154`) evicts every
cached prefix of this tenant from the shared pool. **But a prefix still leased by the previous request is PINNED
and cannot be evicted** — the crate's own test asserts exactly that shape: after `clear_prefix_cache()` it checks
`cached_blocks == 0` while `pinned_blocks == 4` (`paged_kv.rs`, the eviction test). So a harness that clears and
then immediately submits can find the previous request's prefix still pinned and matching, which is what the
boot-2 hits (2,816 / 20,224 / 6,912, all exact multiples of 256) look like.

**Consequence, and the only guaranteed cold baseline:** the FIRST request after attach. Every later "cold" arm is
nominally cold and must be reported INCONCLUSIVE when it shows a hit — which the gate does, marking them INVALID
with "the clear did not take". The warm arms are unaffected because they never clear, and `A_cold` = request #1 /
`A_warm` = request #2 is the ordering that produced the 2,816 / 20,224 results.

## The fix, verified at 217,000 tokens (`job-15570`, exit 0)

```
route 217k/p217k_needle: 217000 tokens | rows 53, CP4 rows 51, refusals [], last row 4008 tok cp4 True
217k_cold  217000 tok | cached      0 | steps 64 | ids [16208, 2642, 15, 26393, 856, 15] | eos 9
217k_warm  217000 tok | cached 216832 | steps 12 | ids [16208, 2642, 15, 26393, 856, 15] | eos 9
```

- **The crash is gone.** The warm request resumed at 216,832, its 168-token row fell back to the ORDINARY path,
  and `before` -> `restore` found the tail the CP4 rounds had written. Before the fix that call raised
  `sequence 9 starts at position 216832 after a block with no recorded tokens`.
- **The hit is exactly the floor: 216,832** -> `PASS: reused 216832 cached prefix tokens (floor 216832)`, ids
  identical to the cold run.
- **The execution evidence is the strongest part**: the cold request ran **64 steps** and the warm request **12**,
  and the profiler counted **204 CP4 round lines = 51 rounds x 4 ranks for the COLD request only**. The warm
  request took **zero CP4 rounds** — its single prefill row was the 168-token ordinary tail, which is exactly the
  path that crashed.

The 217k retrieval classification is unchanged: `CONSTRUCTION/SEMANTIC RETRIEVAL FAIL` on both arms (10 tokens
then EOS), because there is no oracle at that length, llama.cpp failed the same far-needle design at 20,480, and
the same-construction 3k control failed. It is not evidence of an implementation defect.

## The final broad-20k gate (`job-15578`, exit 0) — a real margin-gated 20k arm

| arm | cached | steps | verdict |
|---|---|---|---|
| `seq_cold` (`p20k_seq`, ref min margin **4.98951**) | 0 | 30 | **PASS: matches the reference on all 24 ids** |
| `seq_warm` | **20,224** (98.75 % of the prompt) | 25 | **PASS: matched cold on all 24 ids with 20,224 cached; PASS against the reference** |
| `rep_cold` (`p20k_rep`, ID-only, 0.77556) | 20,224 | 25 | **INVALID**: the clear did not take, so it is not a cold baseline |
| `rep_warm` | **20,224** | 25 | **PASS: identity** and **PASS: reused 20,224 (floor 20,224)** and **PASS: produced `KX40-P7`** |

**`p20k_seq` is the first margin-gated 20k arm that is not a numeric-run shape** — a numbered-assignment pattern,
reference minimum **4.98951 nats at step 19**, and Wright matches all 24 ids both cold and warm. The broad-20k
coverage item is closed with a real gate rather than an id-stability arm.

`p20k_rep` did what it was predicted to do: it **retrieved `KX40-P7` correctly** while its reference margin
(**0.77556**) cannot adjudicate a divergence, so it is ID-stability only and is reported as such. Together with
`p20k_needle` (instruction form, reference missed) it makes the pair worth quoting: at the same 20,480 tokens,
**declarative repetition retrieved and the instruction form did not** — evidence that the form, not the distance,
is what broke the needle prompt.

`rep_cold` is INVALID for the known reason: a prefix still leased by the previous request is pinned and cannot be
evicted, so `clear_prefix_cache()` left it matching. That is the pinned-prefix semantics, not a cache bug, and the
gate correctly refused to call that arm cold.

## What is now gate-tested at 20k

| prompt | reference margin | class | Wright |
|---|---|---|---|
| `p3k_up` / `p3k_down` (3,072) | 3.63001 / 4.69172 | GATE | 24/24, every arm |
| `p20k_up` / `p20k_down` (20,480) | 4.3649 / 4.7325 | GATE | 24/24, every arm incl. batch-2 |
| **`p20k_seq` (20,480)** | **4.98951** | **GATE** | **24/24 cold and warm** |
| `p20k_rep` (20,480) | 0.77556 | ID-only | retrieved `KX40-P7`, ids stable warm |
| `p20k_code` / `p20k_needle` (20,480) | 0.083 / 0.091 | ID-only | UNCLASSIFIED; the needle is a reference miss |
| 217,000 | none | construction/semantic | prefill runs, warm resume fixed, retrieval inconclusive |

## Mixed-history / warm 20k (`job-15632`, exit 0) — every verdict PASS, and the first clear that actually ran

| # | arm | prompt | cached | steps | ids | verdicts |
|---|---|---|---|---|---|---|
| 1 | `A_cold` (clear) | `p20k_up` | **0** | 30 | `[223, 3712, 553, 14, 223, 3712]` | **PASS** vs reference (24/24) |
| 2 | `B_shared` | `p20k_down` (shares 20,434) | **20,224** | 25 | `[223, 21772, 2225, 14, …]` | **PASS** cache (floor 20,224), **PASS** vs reference |
| 3 | `A_after_B` | `p20k_up` (no clear) | **20,224** | 25 | identical to `A_cold` | **PASS** identity, **PASS** vs reference |
| 4 | `C_diff` | `p20k_seq` (different task) | **20,224** | 25 | `[223, 907, 201, 6813, …]` | **PASS** vs reference (24/24) |
| 5 | `A_after_C` | `p20k_up` (no clear) | **20,224** | 25 | identical to `A_cold` | **PASS** identity, **PASS** vs reference |

**`prefix cache stats (local engine): (8, 4, 1, 0)`** — 8 entries, **4 hits**, **1 miss**, **0 evictions**. The
miss is `A_cold`; the four hits are the four warm arms. That is the engine's own telemetry agreeing with the
per-request `cached_tokens`, and it only exists because the stats now read the LOCAL engine.

### The retraction this forces

**My earlier "pinned-prefix semantics" explanation for the persistent hits was wrong.** `DistributedEngine` does
not forward `clear_prefix_cache` or `prefix_cache_stats`, so the harness was calling a method on a wrapper that
never reached the engine: **every `clear: true` in this campaign before this boot was a no-op.** The crate's
pinned-blocks property is real — its own eviction test asserts `cached_blocks == 0` with `pinned_blocks == 4`
after a clear — but it was not what happened here. `A_cold` is the first cleared arm in this campaign whose clear
actually executed, and its `cached_tokens` is **0**.

The correct statement is therefore: **a clear reaches the engine only through `engine.local`; a cleared arm is a
cold baseline only when the clear actually runs, and the way to know is that its `cached_tokens` is 0.**

### What this boot establishes, and what it does not

Established: the cold baseline is genuinely cold; a **20,434-token shared prefix** is reused at its block floor
with the reference ids; A's ids are **stable across two intervening requests** with the prefix resident (20,224
tokens, 98.75 % of the prompt); and a different task (`p20k_seq`, reference minimum 4.9895 nats at step 19, step 0
at 11.8489) is served correctly on an already-warm cache.

**Not established: prefix eviction.** `p20k_seq` first diverges from `p20k_up` at index **20,370**, so C shares
99.5 % of A's prefix and cannot evict it. `A_after_C` is therefore "A again after a different task on a warm
cache", not a mixed-history-in-the-strong-sense arm. A disjoint C would need its own boot, and this note does not
claim it ran.

## CP4 top-k logprobs: design confirmed, NOT shipped — one fact cannot be settled from source

**Why it is not in the tree.** The patch is pure Python (`ForwardOutput` already accepts
`top_indptr`/`top_token_ids`/`top_logprobs`, all three optional together, so no rebuild is needed), but the top-k
must be computed from `m.logits_all` and **its layout is ambiguous in source**. Two candidates appear in the
tree's own debug code (`model.py:4558-4570`):

- **rank-slowest**, `g = r*V_r + v`, each rank's block `(V_r, C)` column-major;
- **rank-fastest**, `g = v*R + r`, the buffer as `(C, V*R)` with the rank permuted inside each token id.

The all-gather that writes it (`native.allgather((self.logits, _R_COLUMN, 4*vocab), self.logits_all, vocab)`,
`model.py:5764`) gathers one column of `vocab` floats per rank, which is consistent with either reading depending
on the destination offset, and the tree's own comment says **"whichever order reproduces the token the sampler
actually emitted is the buffer's real layout"** — i.e. it is decided by a run, not by reading.

**A wrong top-k is worse than the current failure.** Today a `top_logprobs > 0` request above 8,192 tokens raises
`runner did not return requested top logprobs`: a hard, visible, unmistakable failure. A top-k computed from the
wrong layout would return *plausible ids with plausible logprobs*, which is a number that cannot be distinguished
from data — the exact failure mode this campaign has spent the night removing. So it is not shipped on a guess.

**What is settled, for whoever picks it up:**

- the API contract: `ForwardOutput` carries the three arrays, optional **together**, `top_indptr` partitioning
  them per scored token, validated by `validate_requested_logprobs` (`crates/resin-py/src/lib.rs:2193-2235`);
- the patch point: the single `ForwardOutput(...)` in `_forward_cp4` (`runner.py:394-399`), adding the three
  fields **only when `top_logprobs > 0`**, so the default path is byte-identical and cannot regress these gates;
- the cost, which is real and must be documented as a requested cost rather than a default: one column of the
  compact logits is `V = 129,280` f32 ≈ 517 KB, plus a sync, per sampled row, **paid only when asked for**;
- the test plan: `top_logprobs=0` leaves all three `None`; a >8,192-token request no longer raises; the returned
  top ids **include the sampled id** and its logprob matches the sampler's to f32; `np.diff(top_indptr) == top_n`;
  logprobs non-increasing within a row; and the same request with and without top-k produces the **same sampled
  id** (a top-k request must not perturb the sample);
- **the one experiment that settles the layout**, and it costs one request: run a single 20k prefill with
  `RESIN_DS41_HEAD_DEBUG=1`, which already prints both orders for the sampled columns and the token the sampler
  emitted. Whichever order's argmax reproduces that token is the layout, and the patch becomes mechanical.

## The layout experiment: ran it, and the answer is NO-GO — the evidence is ambiguous and one leg fails

`job-15646`: one 20k CP4 prefill, `RESIN_DS41_DUMP_STEP=0` + `RESIN_DS41_HEAD_DEBUG=1`, no other job. The
predeclared rule was *"whichever order's argmax reproduces the token the sampler actually emitted is the buffer's
real layout"*. Raw result, five steps:

| step | sampler's emitted token | rank-slowest (`r*V_r+v`) col-0 argmax | rank-fastest (`v*R+r`) col-0 argmax |
|---|---|---|---|
| 1 | **1088** | **1088** ✅ | 4353 ❌ |
| 2 | **201** | **201** ✅ | 804 ❌ |
| 3 | 91153 | 22552 ❌ | 106054 ❌ |
| 4 | 57265 | 2808 ❌ | 99781 ❌ |
| 5 | 58898 | 4489 ❌ | 106313 ❌ |

**So the predeclared test does not settle it: rank-fastest never matches (0 of 5), rank-slowest matches twice and
fails three times, and at steps 3-5 NEITHER candidate reproduces the emitted token.** Per the instruction I am
reporting NO-GO with the raw evidence rather than shipping a top-k on it.

**Two things the run does establish, which are worth having:**

1. **`rank-slowest` reproduces the per-rank `logits` buffer's own top-5 exactly, at every step.** Step 5:
   `logits` top5 `[4489, 8290, 2468, 8901, 95]`; `logits_all` rank-slowest col 0 top5
   `[4489, 8290, 2468, 8901, 95]`. That is the all-gather agreeing with the buffer it gathered from, which is a
   stronger structural check than the sampler leg and points at `r*V_r + v`.
2. **A NEW defect, and it is bigger than the layout question.** At steps 3-5 the sampler's emitted token
   (**91153, 57265, 58898**) is the argmax of **neither** order of the column the dump reads. The emitted ids are
   far outside the top of any column dumped, so either the dump reads a different column/step than the sampler
   sampled from, or **the sampler is not returning the argmax of these logits at all**. The block's own comment
   calls this "the corruption question": *"whether these three agree: the head's own column, the gathered copy,
   and the sampled token."* At 3 of 5 steps they do not. That has to be understood before a top-k is built on top
   of the same buffer, because a top-k computed from a buffer the sampler disagrees with would be a number that
   looks like data and is not.

**Consequence for the CP4 top-k task: not shipped, and it should not be attempted until the step 3-5
disagreement is explained.** The design, the patch point, the cost and the five-part test plan are recorded above
and are unchanged; the missing input is a trustworthy mapping from the buffer to the sampler's decision, not a
guess about an ordering.

### What would settle it next, cheaply

`dump_step` already prints the sampler's selector (`sampler last 0`) and the emitted token. The next step is to
print, for the **same** step, the argmax of the column that selector names in **both** orders and the row's
last-real-column index — i.e. close the loop between `last`, the column, and the token — rather than comparing
against column 0 on the assumption that they coincide. That is a diagnostic change in `dump_step` (not in the
serving path), and it costs one more single-request boot.

## Follow-up at the sampler's OWN column: the disagreement is real, and top-k stops

`job-15654`, same one-request diagnostic with the selector printed (`_SAMPLE_LAST`), so the comparison is against
the column the sampler actually read rather than column 0:

| step | sampler `last` | emitted | rank-slowest argmax at `last` | rank-fastest argmax at `last` |
|---|---|---|---|---|
| 1 | 0 | 1088 | **1088** ✅ | 4353 ❌ |
| 2 | 0 | 201 | **201** ✅ | 804 ❌ |
| 3 | 0 | 91153 | 22552 ❌ | 106054 ❌ |
| 4 | 0 | 57265 | 2808 ❌ | 99781 ❌ |
| 5 | 0 | 58898 | 4489 ❌ | 106313 ❌ |

The selector is a live column (`sampler last 0 is live True`), so this is not a dead-column artefact. **At steps
3-5 the sampler's emitted token is the argmax of neither order of the column it read.** By the predeclared rule,
**the CP4 top-k stops here** and this becomes a serving-correctness finding rather than a feature task.

### What the evidence does and does not support

- **It points at `rank-slowest` (`g = r*V_r + v`)** on two independent legs: it reproduces the per-rank `logits`
  buffer's own top-5 **exactly at every step** (step 5: `[4489, 8290, 2468, 8901, 95]` both sides), and it
  reproduces the emitted token at steps 1-2. `rank-fastest` never reproduces either. But "points at" is not the
  predeclared test, and the test does not hold consistently, so nothing is shipped on it.
- **The steps 3-5 disagreement is systematic, not random** — steps 1-2 agree, 3-5 do not, and the emitted ids
  (91153, 57265, 58898) are far from any dumped top-5. That pattern is what a *timing or cohort* difference looks
  like, not what a wrong layout looks like: a wrong layout would disagree at every step.

### The two explanations, and the one-line test for each

1. **`sampled_buf` holds a different step's sample than the logits do.** `dump_step` runs after the step; if the
   sampler's output buffer is overwritten by a later step (or the dump reads a cohort boundary), the token and the
   logits belong to different rows. Test: print the sampler's own step index / sequence id alongside the token.
2. **The sampling parameters differ between cohorts** — a temperature > 0 in one cohort makes a non-argmax token
   legitimate, and `dump_step` cannot tell the two apart because it does not print the params. Test: print
   `params[0, :]` (the sampler's parameter row) in the same line.

Both are one-line diagnostic additions to `dump_step` and one more single-request boot. **Until one of them is
ruled out, the sampler's agreement with its own logits is unestablished above ~8k tokens, and a top-k built on
that buffer would be a number that cannot be distinguished from data.**

## The sampler's own top-k: found, and it settles the implementation — while confirming a defect

`job-15663` printed, per step, the sampler's **own** top-k staging fields and its parameter row. Consistent across
all five steps:

```
sampler top_idx [-1, -1, -1, -1, -1, -1, -1, -1]   top_lp [0.0, ...]   top1_is_emitted False
params [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

**Three conclusions, in order of usefulness:**

1. **The CP4 sampler ALREADY computes top-k — it just does not fill it unless asked.** `_SAMPLED` carries
   `top_idx` (TOP_MAX x MAX_T int32) and `top_lp` (f32), `native.py:222-228` hands both to the executor, and with
   `top_logprobs = 0` they stay `-1`/`0.0`. So **the top-k implementation is a forward of what the sampler already
   produced**, not a host computation from `logits_all`:
   `top_indptr = arange(rows+1) * top_n`, `top_token_ids = sampled["top_idx"]`, `top_logprobs = sampled["top_lp"]`,
   passed **only when `top_logprobs > 0`**. That retires the entire layout question: no `logits_all` ordering, no
   517 KB host transfer, no argpartition, and no rebuild (the three `ForwardOutput` fields are already optional
   Python-side arguments). The cost collapses to a few hundred ints and floats per row.
2. **`params` shows lane 0 = 0.0**, i.e. the sampling temperature is 0 (greedy) on these steps.
3. **And that makes the steps 3-5 disagreement a serving-correctness finding, by the predeclared rule** ("same
   step + argmax params and still disagree"): with temperature 0, the emitted token should be the argmax of the
   buffer the sampler gathers from, and at steps 3-5 it is not —
   emitted 91153 / 57265 / 58898 against argmax 22552 / 2808 / 4489. At steps 1-2 it *is* the argmax, so this is
   not a uniform layout error.

**The one ambiguity I must state with it:** the new line prints `params` but **not** a step or sequence id, so
"same step" rests on `dump_step`'s tag alone. If `sampled_buf` belongs to a different row than the logits — which
is what a non-uniform pattern suggests — then this is an instrument-timing finding rather than a sampler defect.
Distinguishing the two needs one more line: the sampler's step index or sequence id beside the token.

**Top-k stops here** until that is resolved, per the predeclared rule. What changed is the *implementation*: it is
now known to be a forward of `sampled["top_idx"]`/`["top_lp"]`, which is small, layout-free and needs no rebuild —
so once the sampler's self-agreement is established, the five tests are the only remaining work.

## CP4 top-k: the audit's exact code facts, and the corrections they force on the note above

Independent audit (source-cited, no device). **The CP4 API does not return top-k, and the reason is a discarded
binding, not a missing computation:**

| where | fact |
|---|---|
| `samp_select.c:183-210`, `samp_full.c:47-49,140-149` | the sampler **writes** `top_idx` / `top_lp` |
| `model.py:232-238` | `_SAMPLED` allocates `top_idx` and `top_lp` (offsets + `_SAMPLED_BYTES`) |
| `native.py:219-229` | the four offsets are staged into `Ds41Executor` |
| `gaudi_ds41.rs:1596-1604` | `staged()` **reads** `top_ids`/`top_lp` out of the staging buffer |
| **`gaudi_ds41.rs:2369-2399`** | **`cp4_sample` returns only `(out.tokens, out.lp)` — the top arrays are read and then dropped** |
| `runner.py:362-364,438-443` | `ForwardOutput` is built without any top field |
| `lib.rs:2221-2233` | so `top_logprobs > 0` fails validation above 8,192 tokens |

**Three corrections to what this note says above, which the audit is right about:**

1. **`top_indptr = arange(rows+1) * top_n` is only valid for one scored row with a uniform `top_n`.** The real
   `top_indptr` is synthesized by `score_columns` (`gaudi_exec.rs:335-365`) from each row's `params[row][5]` and
   its scored-token count; `plan_params` sets `ntop` only when the row is scored and asks for logprobs
   (`common/sampling.py:118,128`), and `check_cache` caps it at `TOP = 64` (`gaudi_ds41.rs:1690-1698`).
2. **"No rebuild" is conditional.** A Python-only forward from `m.sampled` into `ForwardOutput` needs no rebuild
   (`output.rs:124-135` accepts all three optional together). Using the already-staged `Outputs.top_ids/top_lp`
   means changing `cp4_sample` — **that needs a rebuild**.
3. **No `top_logprobs > 0` observation exists.** The `-1`/`0.0` top arrays in `job-15663` were with
   `top_logprobs = 0`, which is the conditional path working, not evidence about the >0 path. Likewise
   `prefill_seq_mixed20k` leaves `RESIN_PREFILL_SEQ_TOP5=0`, so none of the sequence boots exercised top-k.

**What is still unresolved and needs a device observation, not a source read:** the steps 3-5
sampler-vs-emitted-token disagreement. `sampled_buf`'s row/step identity is not settled by source, and a real
`top_logprobs > 0` run is the one thing that would show `top_idx[0]` equal to the emitted token — which is both
the plumbing proof and the sampler self-agreement check.

**Tests that prove plumbing without a boot** (the audit's list, all CPU): synthetic `ForwardOutput`/Engine
top-array tests; Rust `score_columns` per-row `ntop`/scored-token tests; a Python adapter test from a synthetic
`m.sampled` asserting `top_idx[0] == sampled token`, `indptr`, non-increasing logprobs, and `top_logprobs = 0 ->
all three None`; ABI/offset tests. They prove the wiring and cannot prove the sampler's agreement.

**Status: frozen.** No implementation, no boot. The next action is an explicit GO after the audit, and the first
run it should spend is a `top_logprobs > 0` request that shows whether `top_idx[0]` is the emitted token.

## The row identity, and the top_logprobs>0 diagnostic design (frozen, nothing wired)

`job-15669` printed the row identity beside the token, which was the missing fact:

```
[head step5] sampled tok_out [58898, ...] sampler last 0 rows 1 seqs [1] starts [16384]
[head step5] at sampler last 0 (rank-slowest): argmax 4489 ... emitted 58898 match False
[head step5] sampler top_idx [-1, ...] top_lp [0.0, ...] params [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

So the dump's logits and the sampled token belong to **the same row** (`rows 1`, `seqs [1]`, `starts [16384]`),
the params say **temperature 0**, and the emitted token is still not the argmax of either order at the sampler's
own column. By the predeclared rule that is a **serving-correctness** classification, with the caveat that no
`top_logprobs > 0` observation exists yet (the `-1`/`0.0` top arrays are the `top_logprobs = 0` path working).

### The diagnostic that would settle it, designed and NOT run

**It must request `top_logprobs > 0`**, because that is the only request that makes the sampler fill `top_idx`.
And it must print **from the runner, before the Engine validates**, because the Engine raises
(`lib.rs:2221-2233`) *after* `_forward_cp4` returns — so the sampler has already run and its output is available.

The lowest-level path that can do that, with **no rebuild and no serving-path change**:

1. `RESIN_PREFILL_SEQ_TOP5=5` on a one-request 20k plan (the seq gate already forwards `logprobs`/`top_logprobs`
   into `SamplingParams`; `_params` in `scripts/prefill_seq.py`);
2. one guarded print in `_forward_cp4` immediately after `self.executor.cp4_sample(...)`, under the same
   `RESIN_DS41_HEAD_DEBUG` guard as the existing diagnostic, showing `sampled["top_idx"][:8]`,
   `sampled["top_lp"][:8]`, `toks[0]`, the params row, `plan.sequence_ids`, `starts`, and
   **`top_idx[0] == toks[0]`**;
3. the Engine will then raise `runner did not return requested top logprobs` — **that raise is the expected
   outcome of the current tree** and the print above it is the evidence.

**Pass condition, stated before running:** `top_idx[0]` equals the emitted token, the five values are
non-increasing, and the ids are inside the vocabulary. That single observation proves the sampler's self-agreement
*and* the plumbing source, and only then is the forwarding wired in.

### What is committed now: the pure plumbing and its tests, no wiring

`models/gaudi/resin_models_gaudi/deepseek_v41/topk.py` — `row_counts` and `top_fields`: per-row counts from lane 5
of the parameter row (clamped to `TOP = 64`, zero for an unscored row), `top_indptr` as the running sum (**not**
`arange(rows+1) * top_n`, which is only right for a uniform request), and `{}` when `top_logprobs == 0` so the
default path stays byte-identical. `tests/test_ds41_cp4_topk.py` — 8 tests: zero → `{}`; uniform indptr; a
**non-uniform** request `[5, 2]` → `[0, 5, 7]`; an unscored row contributing nothing; the `TOP` cap; no requested
rows → `{}`; the sampled id passing through as the first entry; logprobs non-increasing per row.

**Nothing is wired into `_forward_cp4`.** These tests prove the wiring, not the sampler; the device observation
above is what would close that gap, and it waits for an explicit GO.

## The top_logprobs>0 diagnostic: PASS — the sampler's own top-1 is the emitted token

`job-15764`, one 20k request with `RESIN_PREFILL_SEQ_TOP5=5` + `RESIN_DS41_HEAD_DEBUG=1`. The request then raised
`runner did not return requested top logprobs`, as expected — that raise is what proves top-5 was genuinely
requested, and the print sits before it.

**Two distinct parameter rows appeared, and the distinction is the finding:**

| rounds | params row | `ntop` | top list |
|---|---|---|---|
| 12 | `[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` | 0 | `-1` — the row's sample is **not used**, so the Engine's `sampling_mask` is false and `plan_params` writes `ntop = 0` (`common/sampling.py:118,128`) |
| **4** | `[0.0, 1.0, 0.0, 0.0, 0.0, **5.0**, **1.0**, 0.0]` | **5** | **a real list** — the round whose sample IS used |

The four lines that matter, at `starts [20224]`:

```
emitted [223]
top_idx0 [223, 1, 8060, 305, 539, -1, -1, -1]
top_lp0  [-0.0804, -5.0376, -5.2221, -5.3227, -5.6042, 0.0, 0.0, 0.0]
top1_is_emitted True
```

**Every element of the predeclared pass condition holds:** `top_idx[0] == 223 == emitted[0]`; the five ids are in
`[0, vocab)`; and the five logprobs are non-increasing (`non_inc False` is the boolean looking at eight entries
including the three zeros — the raw values are correct, which is exactly why the reviewer said to judge the raw
line).

**So: the sampler's own top-k is well formed and its top-1 is the token it emitted.** The plumbing source is
proven, and the sampler is not defective on this path. It also means the earlier `dump_step` disagreement was
about comparing the *logits buffer* against the sampled token, not about the sampler's decision — the sampler's
own list is authoritative and agrees with itself.

**And it explains the `-1`s without any defect:** a CP4 round whose sample is unused is never asked for a top list.
Only the last round of a prefill is, which is why 12 of 16 lines show `ntop = 0`.

Wiring the forward is now unblocked *on evidence*, and still needs its own GO. What it must do: forward
`sampled["top_idx"]`/`["top_lp"]` in `(TOP, rows)` order, cast to uint32, only when the row's `ntop > 0` — and a
row with `ntop == 0` contributes nothing to `top_indptr`, which the running-sum construction already handles.

## CP4 top_logprobs>0 VERIFIED at 20k: it no longer raises, and the top list agrees with the sample

`job-15794`, the same one-request 20k plan with `RESIN_PREFILL_SEQ_TOP5=5`, now that the forward is wired.
**Exit 0, no `runner did not return requested top logprobs`, no `[cp4top-fail]`, report written.** The API works
above 8,192 tokens for the first time in this campaign.

**The Engine-returned top-5, step 0** (`event.logprobs.top_logprobs`, i.e. the arrays the forward supplied):

```
[[223, -0.08043289184570312], [1, -5.037572860717773], [8060, -5.222063064575195],
 [305, -5.322729110717773], [539, -5.604192733764648]]
```

| check | result |
|---|---|
| five entries, ids uint32 / values f32 | **yes** (5 per step, 8 steps recorded) |
| `top_token_ids[0] == sampled token` | **yes** — 223 |
| **all 8 steps: top-1 == the emitted token** | **8 of 8** |
| no `-1` / 4294967295, all ids in `[0, 129280)` | **yes** |
| logprobs non-increasing | **yes** |
| raw `[cp4top]` line agrees with the Engine-returned arrays | **yes** — `[223, 1, 8060, 305, 539]` both sides |
| top5 does not perturb sampling | **yes** — ids `[223, 3712, 553, 14, 223, 3712]`, identical to `A_cold` |
| `top_logprobs = 0` path unchanged | **yes** — the control `A_cold` has `top5_steps: 0`, no top arrays |

**Control used, and its limitation stated:** the recorded `A_cold` from `report-mixed20k.json` (`p20k_up`, cold,
clear, first id **223**, `top5_steps: 0`). It is a **different process**, not a same-boot arm, because
`RESIN_PREFILL_SEQ_TOP5` is global to the plan and a per-request top setting would be needed for a same-process
control. Both the "same sampled id" and "no top arrays at 0" checks therefore compare across processes — which is
weaker than a same-boot control and is why the sampled-id comparison is stated as a cross-process one.

The `non_increasing False` in the raw line is the boolean reading eight entries including three zeros; the five
real values are strictly decreasing, as the Engine-returned arrays show.

## One-transfer verification: the top-5 request adds NO transfer and still agrees with the sample

`job-15837`, the same one-request 20k plan with `top_logprobs = 5` and `HEAD_DEBUG` on, now that `cp4_sample`
returns the **already-staged** top arrays. **Exit 0, no raise, report written, no `[cp4top-fail]`.**

```
[cp4top] rows 1 seqs [1] starts [20224] emitted [223]
         top_idx0 [223, 1, 8060, 305, 539, -1, -1, -1]
         top_lp0  [-0.0804, -5.0376, -5.2221, -5.3227, -5.6042, 0.0, 0.0, 0.0]
         top1_is_emitted True counts [5] top_n 5
```

| step | top-1 | emitted | ids | logprob[0] |
|---|---|---|---|---|
| 0 | 223 | 223 | `[223, 1, 8060, 305, 539]` | -0.08043 |
| 1 | 3712 | 3712 | `[3712, 19097, 19037, 6391, 23]` | -0.00043 |
| 2 | 553 | 553 | `[553, 504, 3130, 11676, 779]` | -0.00152 |
| 3 | 14 | 14 | `[14, 16, 3108, 7835, 201]` | -0.03011 |
| 4 | 223 | 223 | `[223, 8060, 4588, 15090, 305]` | -0.00904 |
| 5 | 3712 | 3712 | `[3712, 19097, 6391, 19037, 23]` | -0.00017 |
| 6 | 779 | 779 | `[779, 736, 553, 397, 907]` | -0.00109 |
| 7 | 14 | 14 | `[14, 16, 3108, 271, 343]` | -0.00501 |

**`top-1 == emitted` at 8 of 8**, five entries every step, no `-1`/4294967295, all ids in `[0, 129280)`, logprobs
non-increasing, step 0's chosen-token logprob `-0.08043` equal to `top_lp0[0]`, and the raw `[cp4top]` line
agreeing with the Engine-returned arrays on ids and order.

**Transfer count: 0 explicit D2H/H2D** beyond the existing completed-token sample transfer (it was 3 with
`HEAD_DEBUG` on, 2 with it off). The diagnostic's own reads are gone too, so the diagnostic run adds none.

**Sampling unperturbed:** the generated ids `[223, 3712, 553, 14, 223, 3712, 779, 14]` are exactly the `A_cold`
control's, and `A_cold` remains `top5_steps: 0` — the `top_logprobs = 0` path is unchanged.
