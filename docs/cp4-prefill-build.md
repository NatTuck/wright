# The CP4 prefill build: what is built, what is not, and the gate sequence

**Branch** `cp4/prefill` in the worktree `/home/nat/DeepseekFlash/wright-cp4`, based at `235074b`.
**Nothing has run on a card.** No boot, no profile, no device test. This note is the host-green state.

The design is `notes/correct-fast-dsv41-fix.md` §2.1/§4.2 (in the workspace root, outside this tree) and the
reference's control flow (`refs/Gaudi2-dsv41/csrc/engine/dsv41_cp4_prefill.cpp`). The plan of it — every
number the four ranks exchange, every table entry the host writes, every byte of the replicated arena — is
`models/gaudi/resin_models_gaudi/deepseek_v41/cp4.py`, and it is device-free, so all of it is exercised by
`tests/test_deepseek_v41_cp4.py`.

## 1. The memory ledger, in bytes

`cp4.arena_slots` is the reference's own gather list at Wright's shard sizes (each shard IS Wright's TP4
shard, so the gather is a bitwise move):

| per layer, per rank | bytes | x4 shards |
|---|---:|---:|
| `wq_b` (16 heads x 512 rows x q_lora 1280) | 10,485,760 | 41,943,040 |
| `wq_b.s` | 32,768 | 131,072 |
| `wo_a.0`, `wo_a.1` (a group: 1024 x 4096) | 4,194,304 each | 33,554,432 |
| `wo_a.0.s`, `wo_a.1.s` | 4,096 each | 32,768 |
| `wo_b` (5120 x 2048 columns) | 10,485,760 | 41,943,040 |
| `wo_b.s` | 20,480 | 81,920 |
| `sh_w13.w1`, `.w3` (576 x 5120 each) | 2,949,120 each | 23,592,960 |
| `sh_w13.s1`, `.s3` | 2,304 each | 18,432 |
| `sh_w2` (5120 x 576 columns) | 2,949,120 | 11,796,480 |
| `sh_w2.s` | 20,480 | 81,920 |
| `attn_sink` (16 f32) | 64 | 256 |

**153,178,368 bytes a layer, 5.70634 GiB for 40 layers.** The reference's own total is 5.7064 GiB; the
difference is the bytes 256-alignment of the scale tables saves. The three components also match the
report's split: qb_main 1.5674 GiB, attention 2.8169 GiB, shared expert 1.3221 GiB.

`cp4.activations_bytes(cfg, 1024)` is 0.771 GiB (the reference budgets 700 MiB; Wright's residual is f32
rather than bf16, which the design starts on) and `cp4.slice_state_bytes` is 0.078 GiB.

**The admission check refuses by name.** `cp4.Admission.refusal()` is the message; it names CP4, every
ledger term, and states that the KV pool, the context and the batch are not reduced. It is called from
`DeepSeekV41Gaudi._cp4_attach` against `memory_info` bytes, never rounded log lines.

**Both reclaims are implemented**, and production passes `reclaimed=0` on purpose: `left_after_arena` is
read from `memory_info()` *after* the KV pool, the bounded index slab (`ix_slab_cols_for`, 3.6914 GiB) and
the compact selected head (`HEAD_COLS`, 0.9555 GiB) are allocated, so the headroom already reflects them.
Passing `C4.reclaimed(...)` on top double-counted 4.6469 GiB. The planning table that credited them against
the pre-reclaim 3.7000 GiB baseline (`available 8.3469 GiB`, `needed 6.8052 GiB` at `Tp=1024`) is kept in
this file's git history; it also predates two ledger fixes in `cp4.py`:

- `slice_state_bytes` no longer double-counts `X` (already the first term of `activations_bytes`), which
  overstated `needed` by 0.3125 GiB at `Tp=4096`;
- `comp_pool_bytes(kmax, owners)` — the replicated compressed/index owner pools, 0.7480 GiB at the serving
  geometry (`kmax = 516,096` = `ceil((512,000 + 2,048) / 4,096) * 4,096`, 4 owners) — is counted on the
  `needed` side.

**Measured production admission (512k capacity, media ON, `Tp=1024`, `cp4.py` at `5666d88`):** every rank
prints `CP4 admission: available 10.29 GiB, needed 9.99 GiB -> fits`, with ~0.30 GiB to spare:

| term | GiB |
|---|---:|
| replicated weights (40 layers) | 5.7063 |
| round activations at Tp=1024 | 0.7586 |
| slice state | 0.0002 |
| compressed/index owner pools (`kmax = 516,096`, 4 owners) | 0.7480 |
| vision grid beyond the shared recipe-workspace slot | ~2.53 |
| margin | 0.2500 |
| **needed** | **9.99** |
| **available** (`memory_info` free after arena + reclaims, `reclaimed=0`) | **10.29** |

(The text-only terms sum to 7.4632 GiB; `9.99 - 7.4632` puts `vision_over` at ~2.527 GiB. Subtracting the
rounded `recipes: workspace 4.16 GiB` log line from `vision_grid_reserve()`'s 6.69 GiB gives 2.53 GiB — the
0.003 GiB difference is the rounding in the log line.)

**Media-on ADMITS.** An earlier version of this section claimed media-on was 1.0483 GiB short and refused
CP4 by name; the production boot disproved that (see `deploy/models.py`'s `deepseek_v41-gaudi2-tp4-text`
comment, which retracts the same claim). The tower and the largest recipe share one workspace slot, so only
the excess over that slot is additional, and it fits inside the slack. Without the two reclaims the text-only
planning deficit would have been 3.1052 GiB.

## 2. What is built (A-F)

**A. Startup weight replication — built, host-green.** `cp4.arena_slots` / `cp4.gather_calls` /
`cp4.layer_layout` / `cp4.Bindings`; `DeepSeekV41Gaudi._cp4_replicate` issues one `hcclAllGather` per slot
into `arena + layer * layer_bytes + slot.dst`, so rank `r`'s shard lands at `dst + r * shard_bytes` — the
natural all-gather placement, no repack. The graph-level bindings are derived, not guessed:

- `wq_b`, `wo_b`, `sh_w13`, `sh_w2`, `attn_sink`: the four rank-major blocks ARE the unsharded tensor,
  because each rank's shard is the next slice of rows (or columns) of it;
- `wo_a`: a rank holds whole *groups*, so the arena's four blocks per slot are groups `g, g+4, ...` — all
  valid — and global group `g` binds at `wo_a(g % groups_here) + (g // groups_here) * group_bytes`;
- the shared expert: Wright's shard is `[w1 rows | w3 rows]` and the unsharded layout is
  `[w1 all | w3 all]`, so each half is its own gather and the canonical layout falls out with no copy in
  between.

The gate is `RESIN_DS41_CP4_VERIFY` (default on): every shard is read back out of the arena and compared
byte for byte with the TP4 weight it came from, and a mismatch names the layer, the tensor and the first
differing byte. It costs about 2.8 GiB of device reads a rank at startup.

**B. Rank-owned slices, layer-outer / slice-inner — built as the plan and the program.** `cp4.Round` owns
the geometry (Tp in {1024, 2048, 4096}, `R = 512` slices, `4 * Tp` global tokens, the owner of the last
real token, the padded tail, the cross-slice tail). `cp4.round_sections` is the order: `embed` once; per
layer one `seam`, then per slice `win_copy` / `attn` / `route`; then `moe_ag` / `moe` / `moe_rs`; then per
slice `combine`; then `head`. `native.cp4_program` walks exactly that list and `Ds41Executor.cp4_pass`
submits it as one program. All collective shapes are fixed at `tp` or `R`.

**C. Window seam — the plan and the program are built.** `cp4.window_prior` (rank 0 slice 0 out of the
previous round's ring), `cp4.window_prev` (rank r>0's slice 0 from its predecessor's last page),
`cp4.window_shift` (a later slice from the previous local slice's last page), `cp4.window_ring_store` (the
round's suffix into every rank's window page), `cp4.window_mask` (the reference's own arithmetic), and
`cp4.window_linear_slots`. The staging is a 5-page linear window (640 positions, page-addressed) so the
seam moves whole pages and the staging stays contiguous. `cp4.stage_rows` is the store's own lane table per
slice (page `1 + r//128`, row `r%128`, the page's scale row and its byte, `-1` for padding) and the round
program binds each slice's own; `cp4.publish_rows` is the same store into the arena's window page for the
round's last page, whose first row the engine decides at run time. Both ride `cp4.Cp4.slots` with the round's
other tables.

**D. Compressed / index seams — built.** `cp4.comp_seam` gives the entries and whole 128-entry pages a rank
produces, the pool page the gather starts at and the state root. `cp4_compress_graph` is
`_compress_store`'s own node sequence (the same `cmp_wkv`/`cmp_wgate` pooling, the same pending-state read
and write, the same norm, index-key projection, rotation and `rg_ds_store_f4_f32`) with the arena replaced by
a send staging that has the arena's page layout (`PAIR_ROWS` = 80 latent rows + 17 index rows per 128-entry
page), so what the store writes is what one all-gather moves into the replicated owner pool -- no repack, and
the latent pages and their index pages travel together because Wright's history block interleaves them. The
reference keeps two pools and two gathers; the rows are the same rows. `cp4.comp_store_rows` is the store's
own lane table per slice.

**The ratio-2 compressor-state broadcast is dropped, with a proof.** A CP4 round starts on an even position
and `tp` is a multiple of the ratio, so every rank's token range begins on a group boundary and holds whole
groups: no pending state ever crosses a rank, and an odd tail is terminal (the next round would need an odd
position, which `Round` refuses). `cp4.groups_span_ranks` states it and a test checks every admitted
geometry. `native.cp4_program` therefore builds for every layer and no longer refuses.

**E. Local 64-head attention, shared expert, global routed MoE — the graph builders are written.**
`attention_pre_graph` / `attention_out_tile_graph` / `attention_out_wo_graph` at `T = R` with `heads = 64`
and `groups = 8` (a full-width `Dims`), so attention makes no collective; `cp4_route_graph` is the router
plus the shared expert at its full width (no collective); `cp4_routed_graph` is the routed MoE over the
round's whole `4 * Tp` tokens, and it uses the device-side fixed-capacity pager the paged prefill path
already builds (`rg_moe_cnt` / `rg_moe_pages` / `rg_moe_asg`), which is the same structure the reference's
host-side tier bucketing produces and is what Wright's kernels support; `cp4_moe_add_graph` is the
combine — the reduce-scattered product plus the shared expert through the `rg_ds_xsum_b16_f32` the model
already uses for exactly this sum, with its route table bound to an identity and its row factor and
activation scale to ones. `cp4.moe_tiles` states the tiling independently, for the plan and the tests.
These three are **written but device-gated**: a graph needs an acquired card to construct
(`rg_graph_new` returns -1 without one), so nothing about them is host-verified beyond the module
importing.

**F. The oracle path and the selection — built.** CP4 is the default on 4 ranks (debug-off: `DEBUG_DISABLE_RESIN_DS41_CP4=1`; the round's width is the
shipped constant `cp4.TP` = 1,024 tokens a rank, with no environment override), and
`cp4.selected` / `cp4.plan_round`: CP4 serves a prompt of at least `4 * Tp` tokens, a continuation shorter
than a round is padded, and a tail shorter than the window ring goes back to the ordinary path. The
existing full-layer TP4 path is untouched and remains the oracle.

**Rust.** `reduce_scatter` and `broadcast` are now first-class step-program ops — including
`Op::is_collective`, so a `take` may not contain one (a fill decides a take's length, so a rank could skip a
collective another rank makes) and `collective_free` sees them: `step.rs` (Op, Call,
Stream, Recorder, CardStream, Walk, `check`, `is_collective`, `collectives`), `glue.rs`, `gaudi.rs`
(`GaudiProgram.reduce_scatter` / `.broadcast`, `step_call`, the gate names), `runtime.cpp`
(`rg_ccl_reduce_scatter` = `hcclReduceScatter`, `rg_ccl_broadcast` = `hcclBroadcast`), `runtime.py`
signatures and `Device` methods, `dry.py`. Every one is gated like the two existing collectives, so a lost
completion is named at the collective. `Ds41Executor.cp4_pass` queues a round as one submission: the table
upload, then the round program's sections.


### What is still not built, precisely

1. **Nothing in A-F is now unbuilt**, but three things are device-gated rather than host-verified: the CP4
   graph family (a graph needs an acquired card to construct — `rg_graph_new` returns -1 without one), the two
   kernel changes the slab bound needs (`ix_tile_place` reading lane 5, `ix_list` taking the chunk's
   first-column record), and the whole round on a card. Geometry, tables, byte arithmetic, the collective
   order and the reclaims are all pinned host-side.
2. **Media-on does not admit** at 512k/8: 1.0483 GiB short, stated by the check by name.
3. No device run, no profile, no boot.

## 3. Host test counts

- `tests/test_deepseek_v41_cp4.py` — **62 tests**: the plan and its geometry, the seams and the masks, the
  staging and publication tables, the tiling, the arena layout and its byte-for-byte gather, the round
  program's section and collective order, and the ledger at the serving config (both reclaims, text-only and
  media-on verdicts).
- `tests/test_ds41_ix_slab_bounded.py` — **6 tests**: the slab is one query block (0.24609375 GiB, reclaiming
  3.69140625 GiB), the chunks tile every column once, every chunk's record binding is 256-aligned at every
  stride, the stride is stated once and the window/`cslots`/`ix_lslots` records were not over-matched.
- One RED-on-base test in `tests/test_gaudi_step_program.py`
  (`test_the_two_new_collectives_obey_the_same_take_rule`: on the base commit neither method exists, so it
  fails with an AttributeError; here a `take` containing either is refused and both are gated).
- The selected-head port brings the branch's own tests along
  (`test_compact_logits_buffer_reclaims_the_tmax_allocation`,
  `test_prefill_uses_the_compact_head_and_a_scoring_chunk_gathers_only_its_last_column`,
  `test_decode_gathers_its_full_short_step_into_the_compact_buffer`). They cover: the round's geometry and owner;
the window seam's four copies at the 127/128/129 boundary, the 512-slice edge, the rank edge and the
2048/4096 macro edges; the window mask checked in *position space* (a row's visible set is exactly
`[max(0, p-127), p]`) and the compressed masks at ratios 1 and 2; the padded tail and a tail that splits a
ratio-2 group; the ring and state publication; the MoE tiling's coverage, capacities, same-expert pairs and
launch slots, plus the pack agreeing with the tiles row for row; the replicated arena's shard sizes against
the reference's constants, the 5.7064 GiB total, alignment and disjointness, the byte-for-byte gather
simulated against an independently built oracle, the group binding and the shared expert's canonical
layout; the ledger and the admission (including that the refusal names CP4 and the switch); the section
order and the collective sequence against `cp4.round_sections`; and the round program built with stub
recipes, its collectives compared in order with the plan's and every one of them gated.

The whole suite: **1731 passed, 32 skipped, 6 failed.** The base tree at `235074b` fails the SAME six in a
full-suite run (**1665 passed, 32 skipped, 6 failed**), and 1665 + 66 is exactly 1731 -- so this branch adds
66 passing tests and no failure. The six are full-suite interference: each passes alone, and the
three `test_wright_cli.py` layout tests pass 62/62 when that file runs by itself.

## 4. The device gate sequence proposed

Nothing below runs until the three named gaps are closed (the compressor seam graph, the staging tables and
the ring publication, and the memory funding). Then, in this order, each step gated on the previous:

1. **Replication, alone.** Boot with CP4 on (default on 4 ranks; `DEBUG_DISABLE_RESIN_DS41_CP4` unset) and `RESIN_DS41_CP4_VERIFY=1` with a prompt below `4 * Tp`
   so no round runs: the only CP4 work is the arena and its 600 gathers. Gate: the byte-for-byte gate
   passes on all four ranks, the four ledger readings are printed, and the ordinary path's output for the
   same prompt is unchanged (it must be, byte for byte).
2. **One round vs the oracle.** A prompt of exactly `4 * Tp` (4096 tokens at Tp=1024) with CP4, and the
   same prompt with CP4 off (`DEBUG_DISABLE_RESIN_DS41_CP4=1`, and `ENABLE_DEBUG_ONLY_CONFIGS=1` if the gate needs it). Gate: the final logit column and the sampled token agree; then
   every layer's residual at the owner's last column within a paired-differential band, then the whole
   residual stream. Any divergence localizes to the first layer that differs.
3. **The seam matrix.** Prompts of `4*Tp - 1`, `4*Tp`, `4*Tp + 1`, `8*Tp`, `8*Tp + 1`, and a tail that
   splits a ratio-2 group (an odd real length), each against the oracle. Gate: identical tokens and a
   bounded residual difference; the padded rounds must match the ordinary path's padded chunk.
4. **Lengths.** 8192 and 16384 tokens, CP4 vs oracle, then a 100K continuation (many rounds) vs the oracle
   at 100K. Gate: identical outputs and the needle retrieved.
5. **Perf.** 2K / 14K / 100K prefills, CP4 vs the ordinary path, three reps each, same model, prompt,
   context, batch, drafts, media and cache warmth. Report prefill tok/s, TTFT, decode tok/s at batch 1-8,
   and the merged device union per rank with the recipe split. The gate is 8,000 tok/s at 100K (7,000
   acceptable) against the reference's 11,556 at 131K.
6. **The correctness matrix in situ.** Prefix hits (aligned and unaligned), decode immediately after each
   tail shape then another prefill continuation, media spans crossing a rank boundary, DSpark targets at
   37/38/39 with the owner-rank capture, logprobs, and the largest image after CP4 warmup followed by text
   prefill and decode (the shared-workspace-slot hazard).
7. **Static shapes.** Warm every admitted `Tp`, tail, ratio, DSpark and media shape and require zero
   `compileGraph` events in steady state.

No step above is a substitute for the one before it, and no speed number is quoted before step 4 is green.

## 5. The deviation ledger

Every place this build differs from the reference (`refs/Gaudi2-dsv41/csrc/engine/dsv41_cp4_prefill.cpp`,
`dsv41_prefill.cpp`, `dsv41_sram_layout.hpp`), with the reference's own line, the reason, and the
traffic/data-flow impact. **A row without a concrete reason is a build defect, not a style choice.** The
reference's file:line citations are from `refs/Gaudi2-dsv41`.

| # | deviation | reference | reason | impact |
|---|---|---|---|---|
| 1 | the MoE's reduce-scatter is **f32** | `dsv41_cp4_prefill.cpp:3965` `reduce_scatter_bf16(moe_send_bf16_all, comm_recv, tp_per_rank*H)` | Wright's `rg_ds_xcomb_b16_f32` accumulates in f32 and the combine sums f32; a bf16 RS needs a cast kernel a layer | **2x the RS bytes** (`tp*H*4` vs `tp*H*2`). The only open traffic deviation; a bf16 cast + RS is the fix if the perf gate needs it |
| 2 | the residual stream is **f32** | `dsv41_prefill.cpp:378` `x_res_hbm = alloc(M*HC_MULT*H*2)`, `:564` `pf_t3(x_res, BF16, H, HC_MULT, R)` | Wright's `mhc_pre.c`/`mhc_post.c` read `v_f32_ld_tnsr_b`; a bf16 residual is a kernel variant, not a binding | **2x the residual's bytes** a layer. On the goal path (the user's ruling) with a paired-differential numeric gate |
| 3 | `Tp = 1024` | `dsv41_cp4_prefill.cpp:6` `Tp in {1024, 2048, 4096}`; the reference's own Tp for its 12.5k tok/s figure is unstated | memory admits only Tp=1024 text-only (the ledger: 1.54 GiB spare at 1024; Tp=2048 would double the round's activations) | the seam is 176 rows a layer a round **regardless of Tp**, so at Tp=1024 the per-token seam cost is **4x** the reference's at Tp=4096. A caveat on every perf comparison by construction |
| 4 | the ratio-2 compressor-state broadcast is **omitted** | `dsv41_cp4_prefill.cpp:13` `hcclBroadcast(root=3)` of 64-row ratio-2 state on L2/L8/L14 | `cp4.groups_span_ranks` proves no ratio-2 group straddles a rank boundary (a round starts on an even position, Tp is a multiple of the ratio, so every rank's range holds whole groups) | 3 broadcasts a round removed; no bytes moved that the reference moves for a reason |
| 5 | window state as **fp8 latent + scale pages** | the reference's BF16 ring rows (`dsv41_prefill.cpp:564`'s `x_res` ring) | Wright's arena format is one 512-byte fp8 latent row plus a 129th scale row (`cache.py`), and every kernel reads fp8 pages directly | the same 176 rows a layer a slice; a different row encoding, no extra traffic |
| 6 | a **linear 640-key staging** (5 pages of 129) instead of a 176-row ring | `dsv41_cp4_prefill.cpp:9` (rank r-1's last 128 rows into a persistent sliding-window ring) | page-addressed gathers: the seam moves whole pages and the gather is one contiguous read; the ring needs a per-position modulo the gather cannot express | 645 rows of 512 B a slice (330 KiB); the same 176-row gather a layer a slice |
| 7 | the head **also broadcasts the ffn partial** (`p`, H floats) | `dsv41_cp4_prefill.cpp:4058-4060` broadcasts `x_res` (HC_MULT*H) and `pre_mix` (HC_MULT) only | Wright's `head_graph` takes `(X, c, p)`; the reference's lm_head applies the mhc post itself | tens of KB a round. The owner-column broadcast + all-compute IS the reference's structure |
| 8 | attention as **one fused graph a slice**, and the ratio-0 layers as the SLOT graph over the linear staging | the reference's hand-written `pfQ64`/K6 MLA TPC chain (`dsv41_cp4_prefill.cpp:16`) | Wright's fused graph is the same math on the same fp8 window pages; the tiled stream cannot be used because it gathers its window block from the arena's positional page table, and a CP4 round's window is the linear staging (`model.py::_cp4_graphs`) | one launch a slice instead of 3 a tile; the same bytes. **Measured (5.1): at layer 0 -- the one layer whose inputs are the same quantity on both sides -- the attention's output residual and the stored window keys agree with the ordinary path to the printed precision and byte for byte respectively, and the round's published window page is byte-identical to the ordinary path's. A whole-round logit-EQUALITY gate still cannot pass by construction, because from layer 1 on the two paths' residual buffers hold different quantities (the CP4 round defers the routed MoE's addition into the next layer's partial)** |
| 9 | the MoE's page bucketing is **on the device** | `dsv41_cp4_prefill.cpp:2487-2495` host tiers (64/128/256/384/512) | Wright's paged prefill path already builds `rg_moe_cnt`/`rg_moe_pages`/`rg_moe_asg` with a fixed capacity, so the round holds no per-layer host table | no host round-trip a layer; the capacity is the largest tier, so a lightly routed layer launches the same work |
| 10 | the combine's primitive | `plan_add_se_post_ffn` = `direct_bf16_add(se_out, comm_recv)` then `hc_post_res(ffn)` | Wright has no such pair; `rg_ds_xsum_b16_f32` with an identity route table sums the same two terms, and the mhc post is the next graph's `residual()` -- exactly the ordinary path's chain | the same arithmetic, one launch |
| 11 | the compressed seam is **one** gather | `dsv41_cp4_prefill.cpp:11-13` two pools (`global_comp_kv_hbm_`, `global_idx_k_hbm_`) and two gathers | Wright's history block interleaves the latent page and its index page (`cache.py`), so the same gather moves both | one gather a KV source instead of two; the same bytes |
| 12 | the index chain is **reused** from the ordinary rows arm | the reference's own topk chain | the same math (the coordinator's ruling): the rows arm's score launches and its one selection, at the round's columns | none: the same launches the ordinary prefill makes |
| 13 | one round is **one Engine row** (`layout.max_write = 4*Tp`) | n/a (no Engine) | the Engine caps a prefill row at the cache layout's `max_write_tokens`; a shorter span split every round into rows the round cannot carry | none on the device: the same 4*Tp-token round |
| 14 | the window seam gathers **the whole staging** (516 rows a rank a layer) | `dsv41_cp4_prefill.cpp:9` gathers the 176-row window ring | the round's window publication copies the tail's page out of the gathered block, so the block must hold every column of the tail slice. With the reference's 176 rows it holds only the last 256 columns, and every round whose tail starts before column 256 (half the padded rounds -- including the 3840-token first row the prefix-cache planner makes of a 4096-token prompt) would have no source | **3x the seam bytes** (516 rows vs 176): 1.06 MB a rank a layer instead of 0.36 MB, ~28 MB a round, ~16 us of DMA at the measured rate. A tail page built explicitly (the reference's `win_pad_tail`) would gather 129 rows and is the fix if the seam ever shows in a profile |
| 15 | the aligner's GELU is the **tanh approximation** (`rg_gelu_tanh_b16_f32`) | the checkpoint's `F.gelu` (exact erf) | no erf intrinsic on a TPC; the approximation is one sigmoid | measured: max 4.7e-4 absolute at x = 2.7 (relative 1.8e-4, 22x below one bf16 step of the stored value); the aligner writes bf16, so the stored activation moves by at most one ulp. Held by `test_the_aligner_gelu_tanh_approximation_is_below_bf16_resolution` |
| 16 | the window page is **published by a copy from the gathered block**, not by the store's rows table | the reference stores the tail page with `win_ring_store`/`publish_rows` | the round's store already wrote the staging, and the keys every rank needs are the OWNER's, which only the gather replicates | one 129-row copy a layer a rank (66 KB); no extra traffic a round |

### 5.1 The ratio-0 attention against the ordinary path, measured

A CP4 round's ratio-0 layers (L0, L1) run `attention_window_graph` — the slot graph over the linear staging —
because the fused/tiled path gathers its window block from the arena's positional page table and a round's
window is the staging. Its ratio>0 layers run the same builders as the ordinary path.

**The table that used to be here is WITHDRAWN.** It reported a 4.2% divergence at L0 "at bit-identical keys"
and a per-layer ratio series, and every number in it was wrong in one of two ways: the capture it read had a
byte/word stride bug (`[cap]`'s counts were bytes and `native.py` still multiplied by 4, so each probe wrote
4x its slot and layer 39's tail landed in layers 0-2), and from layer 1 on the two arms' residual buffers are
NOT the same quantity — the CP4 round defers the routed MoE's addition into the next layer's `p` partial, so
its `x0` is the post-attention residual plus the shared expert, while the ordinary path's `x_ffn` is the
layer's complete output. Comparing them measures the deferral, not a divergence.

What can be compared, and is (4096-token prompt, batch 1, gloo, the owner's column 1023, the fixed capture):

| quantity | CP4 | ordinary |
|---|---|---|
| L0 the attention's output residual (`x1` against `x_attn`) | 7.0914 | 7.0914 — the same to the printed precision |
| the window key at the round's last position (4095), layer 0 | `91 61 192 75 177 67 204 84 198 215 73 88 155 208 165 219` | the same 16 bytes, every round of both arms |
| the page's scale at that position | `0.015625` (a pow2 scale) | the same |

So the store kernel, the `stage_rows` lane table, the per-token pow2 scale, the position→page mapping, the fp8
codes, the window seam's gather and the round-ending publication all agree with the ordinary path at layer 0,
where the inputs are the same quantity on both sides. The published page is also identical across all four
rounds of a run and across all four ranks — the property a decode after the round depends on.

**Consequences, stated so that no later reader has to rediscover them:**

- The round's **window publication is byte-exact against the ordinary path's own page** for the round's last
  position. That is the gate for the store + seam + publication chain, and it is green.
- A paired **logit-equality** gate between the whole CP4 round and the whole ordinary path still cannot pass by
  construction: from layer 1 on the two paths' residual buffers hold different quantities (see above), and the
  reference's own CP4 prefill is likewise a different numerical path from its non-CP4 prefill.
- The gates that can pass or fail this implementation are the **behavioural** ones: needle retrieval at 40K,
  60K, 80K and 100K (N >= 8 a depth, key at the end, fresh seeds, cold), and generation equality under
  sampling.

Hypotheses that measurement has since cleared, listed because each was real: the Engram gather (CP4
`|eg column|` 66.79 / 72.39 against the ordinary's 66.88 / 74.22 at token 3071 — the same embedding), the
rotary (`cs_inv` negates lanes 64..127, byte-for-byte the fill's rule at `ds41/mod.rs:545-548`), the window
slot geometry (the owner's column sees exactly `[p-127, p]`, the set the reference's `win_mask` admits), and
the replicated arena's weights (byte-verified against the TP4 shards at startup by `RESIN_DS41_CP4_VERIFY`).
