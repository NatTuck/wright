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

**The admission check refuses by name.** `cp4.Admission.refusal()` is the message; it names CP4, the four
terms, and states that the KV pool, the context and the batch are not reduced. It is called from
`DeepSeekV41Gaudi._cp4_attach` against `memory_info` bytes, never rounded log lines.

**Neither reclaim is implemented**, so the check currently refuses at the target configuration. With the
measured 3.7 GiB of headroom (`cache/wright-test.log:11591-11603`) the deficit is
`5.7063 + 0.771 + 0.078 + margin - 3.7` GiB, and the design's own arithmetic says the bounded index slab
(3.6914 GiB) and the selected-column head (up to 0.96 GiB) are what fund it. Those two are the next piece
of work and they are not built; `RESIN_DS41_CP4=1` therefore fails the admission by name today rather than
OOMing, which is the behaviour the design asked for.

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
seam moves whole pages and the staging stays contiguous. **Not built:** the per-slice staging-row table
the store binds and the ring publication copies; the plan's tables exist but the graph bindings for them
do not.

**D. Compressed / index seams — the plan, the tables and the collectives are built.** `cp4.comp_seam`
gives the rows a rank produces, the pool row, the broadcast root and whether the state is broadcast at all
(ratio 2 only); `round_sections` places the two gathers and the broadcast at layers 2/8/14/20 only. **Not
built:** the compressor graph that writes compressed latents and index keys into the linear send buffers
(Wright's compressor lives inside `attention_pre_graph` and stores through `cmp_store` into the arena's
page rows — `layers.py::_compress_store`), and the ratio-2 state publication into `cp4.comp_state`.
`native.cp4_program` raises `NotImplementedError` naming both, so nothing silently computes a wrong answer;
`RESIN_DS41_CP4` cannot run on a device until they exist.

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

**F. The oracle path and the selection — built.** `RESIN_DS41_CP4` (unset: off), `RESIN_DS41_CP4_TP`, and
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

## 3. Host test counts

`tests/test_deepseek_v41_cp4.py` — **54 tests, all passing** — plus one RED-on-base test in
`tests/test_gaudi_step_program.py` (`test_the_two_new_collectives_obey_the_same_take_rule`: on the base
commit neither method exists, so it fails with an AttributeError; on this branch a `take` containing either
is refused and both are gated). They cover: the round's geometry and owner;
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

The whole suite: **1720 passed, 32 skipped, 6 failed.** The base tree at `235074b` fails the SAME six in a
full-suite run (**1665 passed, 32 skipped, 6 failed**), and 1665 + 55 is exactly 1720 -- so this change
adds 55 passing tests and no failure. The six are full-suite interference: each passes alone, and the
three `test_wright_cli.py` layout tests pass 62/62 when that file runs by itself.

## 4. The device gate sequence proposed

Nothing below runs until the three named gaps are closed (the compressor seam graph, the staging tables and
the ring publication, and the memory funding). Then, in this order, each step gated on the previous:

1. **Replication, alone.** Boot with `RESIN_DS41_CP4=1 RESIN_DS41_CP4_VERIFY=1` and a prompt below `4 * Tp`
   so no round runs: the only CP4 work is the arena and its 600 gathers. Gate: the byte-for-byte gate
   passes on all four ranks, the four ledger readings are printed, and the ordinary path's output for the
   same prompt is unchanged (it must be, byte for byte).
2. **One round vs the oracle.** A prompt of exactly `4 * Tp` (4096 tokens at Tp=1024) with CP4, and the
   same prompt with `RESIN_DS41_CP4` unset. Gate: the final logit column and the sampled token agree; then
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
