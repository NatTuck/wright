# The host-Engram gather is 6 µs of a decode step, and the step is not weight-read bound

Measured on the box, host only, no card and no engine: the real `Ds41Fill` (`resin._resin`, the gaudi
feature), the checkpoint's real Engram shards mmapped exactly as `Model._load_host_tables` maps them, and
the production table geometry (512 000-token capacity, `engram_layer_ids = [1, 14]`).

`bench/engram_fill_cost.py` and `bench/decode_byte_floor.py` reproduce every number here.

## What was asked

The 16k bs1 decode step is 34.5 ms on the `-tp4-text` preset, and the 4-HPU production preset serves
Engram from host RAM (`engram="host"`), so every step gathers its Engram rows out of a file-backed mmap
in Rust. **Is that gather the cost?** Reviewer suspect #1 was the host-Engram gather.

## The measurement, and its one variable

`fill(..., with_tokens=True)` writes the step's tokens and then gathers + dequantizes its Engram rows;
`with_tokens=False` skips that and nothing else (`ds41/mod.rs:1108`, and the docstring at `:407-410`:
"Without `with_tokens` this is `_fill_positions` (all but the tokens and their Engram rows)"). So the
ON - OFF difference is the tokens write plus the Engram gather -- an upper bound on the gather.

A gate that can fail, run on every shape: a `with_tokens` fill must WRITE the `eg.*` tables, two fills of
different tokens must write DIFFERENT rows, and a `with_tokens=False` fill must leave them zero. All three
held on all three shapes.

| shape | `fill` with_tokens=True | `fill` with_tokens=False | gather + tokens |
|---|---|---|---|
| decode T=1 @16k | **0.059 ms** | 0.053 ms | **0.006 ms** (10.7 % of the fill) |
| decode T=8 @16k | 0.102 ms | 0.058 ms | 0.044 ms (43.4 %) |
| prefill T=2048 @14k | 11.73 ms | 5.87 ms | 5.87 ms (50.0 %) |

Reproduced twice, medians within 2 %. Residency: both tables 100.0 % resident after the mmap
(384 006 168 rows from `model-00047`, 384 016 682 from `model-00048`, 94.6 GiB each), so this is the
steady state, not a cold-fault number.

The decode gather is 48 rows: 2 layers x 1 column x `(max n-gram - 1) x heads = 24` rows, 264 B each
(256 fp8 codes + 8 e8m0 scales) = **12 KiB of scattered reads, 48 KiB of f32 written**. `gather_threads`
returns 1 for any non-prefill shape, and `prefetch_spec` returns `None` unless the plan is a prefill, so
decode neither threads nor prefetches.

**The gather is 6 µs, or 0.017 % of a 34.5 ms step. It is noise.** Even at T=8 it is 44 µs.

## The larger result: the whole host fill is 60 µs

The fill -- the entire host-side table write of a decode step, not just the Engram part -- is
**0.059 ms at T=1 and 0.102 ms at T=8**. Against a 34.5 ms step that is 0.17 %, and against the 68 ms
step that bs8 measures (117 tok/s) it is 0.15 %. Four ranks fill concurrently on this box's 128 cores, so
the production figure is a small multiple of this, still well under 1 %.

So the host-fill family is exonerated as a group: not the Engram gather (#1), not the per-step media
wrapper's share of the fill (#3), not the fill section of the reviewer's #5. What this does NOT cover is
`submit` (the launch traffic) and `output_wait`; those are what `RESIN_DS41_TIMINGS=1` reports and they
are the open question, not this.

Two caveats, stated rather than buried: the measured `host` buffer is a plain numpy array, while
production writes into a pinned host image (which cannot be slower for CPU writes); and this is the
DSpark-off single-fill path, while a DSpark verify step makes two fills plus a `fill_tokens`.

## The prefill comparison

At T=2048 the gather is 5.87 ms and the fill is 11.7 ms, i.e. the gather is half the fill. That is the
threaded path (`RESIN_DS41_GATHER_THREADS`, default 8). Production does not pay it in the fill: a
prefill step whose predicted next chunk matches the ring copies the prefetched bytes instead
(`gaudi_ds41.rs:1271-1350`), so the gather runs on a worker thread under the previous chunk's submit. At
the 8 000 tok/s prefill target a 2048-token chunk has a 256 ms budget, so 5.9 ms is 2.3 % of it, and it is
overlapped. Not a lever.

## Where the step actually goes: not bytes

`bench/decode_byte_floor.py` computes the weight-read floor from the config and the 48 safetensors
headers, per manual ch3 §3.1 ("compute the byte floor from the config and checkpoint headers -- not from a
trace -- and check the largest term").

Per bs1 decode step, ONE copy of the model, all ranks together:

| term | bytes | share |
|---|---|---|
| attention projections | 4 869.9 MiB | 39.2 % |
| routed experts (top-6 of 384) | 4 303.1 MiB | 34.6 % |
| shared expert | 1 351.3 MiB | 10.9 % |
| head / logits GEMM | 1 262.5 MiB | 10.2 % |
| engram wkv | 300.4 MiB | 2.4 % |
| norms + hc | 150.8 MiB | 1.2 % |
| moe router | 150.1 MiB | 1.2 % |
| lightning index | 43.0 MiB | 0.3 % |
| **TOTAL** | **12 431.2 MiB = 12.14 GiB** | |

The 188.8 GiB of Engram TABLES are host mmap, not device weights, and a step reads 12 KiB of them; the
embed is a one-row gather; the 7.4 GiB of DSpark stages are not read with drafting off. One expert of one
layer is 17.93 MiB (MXFP4 packed two codes per `I8` byte), and the step reads 6 of 384.

TP4: 3.03 GiB per card. At the 2 450 GB/s spec that is a **1.33 ms/step floor**; at the measured 2 025
GB/s DMA rate, 1.61 ms. The measured step is 34.5 ms, so it achieves **94 GB/s per card, 3.9 % of spec**.

That 3.9 % is not a 26x opportunity, and it is not presented as one: at bs1 every term is an M=1 GEMV,
which the manual already prices as a cliff (every expert tile is 17.93 MiB and every attention projection
4-42 MiB, near the ~16 MB floor where small-tile GEMV work loses bandwidth sharply). What it does
establish is a negative: **no single weight term, and no aggregate-HBM-bandwidth story, can be the binding
constraint at bs1 on this preset.** So reviewer suspect #2 ("TP4 vs TP8 aggregate HBM") is not the
mechanism of the gap either -- a step at 3.9 % of the bandwidth envelope cannot be paced by the bandwidth
envelope. The cost is in how the work is scheduled and executed, which is what a device trace
(per-node durations and the gaps between them) must attribute.

## Reproduce

```sh
# the gather and the fill (host only, ~2 min, no card)
env -u PYTHONPATH PYTHONPATH=<worktree>:<worktree>/models/gaudi:<worktree>/tests \
  DS41_CHECKPOINT=<checkpoint> BENCH_WIDE=1 <venv>/python bench/engram_fill_cost.py

# the byte floor (headers only, ~1 s)
env -u PYTHONPATH DS41_CHECKPOINT=<checkpoint> <venv>/python bench/decode_byte_floor.py
```
