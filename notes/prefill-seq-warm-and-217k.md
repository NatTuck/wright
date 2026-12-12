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
