# DeepSeek-V4.1-Flash vision: the tower in bf16, served on four cards

Status: **the tower runs in bf16 on the card, gated stage by stage against two oracles, and the
served preset answers image questions at 8k and 512k context.** This note says what is built,
what is measured, and what each number means - in that order.

The design record this implements was a planning note that is not in the tree; this file is the
measurement and the plan both.

## What landed

| file | what it is |
|---|---|
| `resin_models_gaudi/deepseek_v41/vision.py` | the tower as a torch CPU oracle, in **f32 or bf16** (`VisionTower(..., dtype)`): `PatchEmbed`, 32 blocks (RMSNorm -> attention with axial 2D rope on q and k -> `wo` -> RMSNorm -> MLP with `silu(gate) * up`), final RMSNorm, and the 3x3 aligner. Plus the numpy helpers the card path needs (`vision_cos_sin`, `aligner_windows`, `merge9_rows`, `apply_rotary_np`) and `span_embeddings` for the prompt span. |
| `resin_models_gaudi/deepseek_v41/vision_graph.py` | the tower as one Synapse graph, **bf16 throughout**, attention batched over the head axis. |
| `resin_models_gaudi/deepseek_v41/vision_device.py` | `DeviceTower`: one recipe per patch grid, one launch per image, the checkpoint uploaded once. |
| `resin_models_gaudi/deepseek_v41/media.py` | `prepare_image_prompt`: the recipe's `DeepSeekV41Media` -> the prompt span (aligner rows at the `IMAGE` positions, the checkpoint's learned delimiters elsewhere). |
| `resin_models_gaudi/deepseek_v41/weights.py` | `prepare_vision`: the tower's tensors as bf16 bits, feature-major, the attention scale on q's rows, the aligner's K axis in the gather's order. |
| `tools/dsv41_vision_reference.py` | the CPU gate: the oracle against the checkpoint's own `inference/vision.py`, 16 stages, with a RED control. |
| `tools/dsv41_vision_device.py` | the card gate: every stage against **two** oracles (bf16 and f32). |
| `tests/test_dsv41_vision.py` | 27 tests: the gates, the RED control, the span layout, the rope, the payload integration, the multi-image packing, the runner's mask on every step, the batched-row splice. |
| `tests/test_splice_multi.py` | the splice kernel on two spans, a span at the edge, one column, none. |
| `tests/test_softmax_rows_n.py` | the ragged-key softmax against numpy, and RED on the plain kernel. |
| `tools/dsv41_vision_accuracy_cases.py` | 14 images chosen to exercise every branch of the release's processor - including **1024x1024** flat red and gradient (74x74 patches), added because the served flat-red "White" had no case of its size. All 14 bit-exact (`0.000e+00`) against the checkpoint's `inference/vision.py`. |
| `crates/resin-gaudi/tests/image_mask.rs` | the Engram mask, executed: every image DEAD, the text between live, a later chunk's look-back, and one row's mask not blanking another's. An **integration** test on purpose - this crate's lib test module does not build (see below), and a mask test that never executes is not a test. |

## The CPU gate

`python models/gaudi/tools/dsv41_vision_reference.py --image IMG` builds the reference `ViT` and
`Aligner` from the checkpoint's own module in float32 and diffs 16 stages. Measured: **bit-exact
(`0.000e+00`) on every stage**, on a synthetic 28x28 grid, a real 240x180 image (34x45) and a
2048x512 image (37x147). The attention is compared twice - the reference's
`scaled_dot_product_attention` against a manual `softmax(q k^T / sqrt(d)) v` from its own q/k/v -
and they agree to `0.000e+00`, so the bidirectional formula is proved, not assumed.

The RED control (`--red`) permutes the rope's frequency layout and must fail: it turns **11 of 13**
stages red, up to `1.93` on q, while `norm1` and `v` - which never see the rope - stay green.

## The card path

Everything is bf16, the dtype the checkpoint ships and the reference computes in: half the weight
bytes of the f32 copy (1.1 GB a rank instead of 2.21 GB) and the MME's bf16 rate. Between GEMMs
every activation is rounded to bf16 exactly where the reference's own bf16 store rounds it.

Attention is **batched over the head axis**, the form the DS decoder's slot attention uses - one
GEMM per product for all 16 heads, and no per-head padding:

```
qkv = gemm(a, Wqkv, 3*hidden) + b     one GEMM, split into q | k | v
q, k = rope(q), rope(k)               every head at once: one 64-lane vector a head
S   = batch_gemm(q, k, NT)            (keys, queries, heads): the head axis is the batch
P   = softmax over the keys           per (query, head), the real key count
O   = batch_gemm(P, v, NN)            (head_dim, queries, heads)
proj = gemm(join(O), Wo, hidden)      the heads concatenated as the reference does
```

This form is what made bf16 tractable. The per-head form padded q, k and v to 128 lanes and
permuted them into the rope kernel's lane order, and under bf16 that permutation came back wrong
in a way six bisection runs could not place (the value product was a permutation of the right
values). The batched form has no padding and no permutation to get wrong: a head is one whole
64-lane vector of the fused projection, exactly where the reference puts it.

Four kernels are new, all bf16 with f32 math inside and **natural lane order throughout**
(`cvt_bf16_lin` / `convert_bfloat128_to_float128(.., SW_LINEAR)`; `pack_sigma` is the interleaved
pair order and mixing the two corrupts everything):

* `split_heads_b16` / `join_heads_b16` - the head-axis gather and its inverse. No reshape can do
  this: a row of the projection is a whole head and a column of the batched tensor is one lane of
  one head, so `(hidden, T) -> (64, T, heads)` is a real gather. The join also does the
  reference's bf16 store of the attention output, in the same pass.
* `rope_heads_b16` - the reference's `apply_rotary` on every head at once. A bfloat128 is two
  heads, so one member does a pair; the partner is a 32-lane half swap and the sin term's sign
  flips between the two dual groups of each half.
* `softmax_heads_b16` - the 2-D kernel's arithmetic over `(keys, queries, heads)`, with a
  **partial tail store**: a 36-key column of a `(36, T, H)` tensor is followed by the next
  column, and a full 128-lane store would run 92 lanes into the next three. The f32 2-D kernel
  relies on the members running in column order; this one does not.

`batch_gemm`, not the stock `gemm`: the latter wrote only the last 128-row tile of its output for
bf16 operands on this box. `batch_gemm` takes bf16 operands and writes f32 everywhere the DS
attention serves, and its output is in natural lane order - measured `1.6e-07` on a clean product
and `0.000e+00` on the exact `p (36, 128) . v (128, 36)` chain of the value product.

Three host-side traps, each costing a debugging round:

* **every weight is placed at a 4 KiB boundary.** The allocator packs at 256 bytes, so in bf16 -
  where a 256-byte bias sits between the big weights - a weight's base lands 256-aligned but not
  4 KiB-aligned, and a GEMM reading it produced garbage for one head and not the next.
* **the 1/sqrt(head_dim) scale is folded into q's rows in float, never on the bf16 bit pattern.**
  Multiplying the bits by 0.125 destroys them; that was the "one head's projection came back
  zero" bug. 1/sqrt(64) is a power of two, so the float multiply is exact.
* **the aligner's `merge9` writes patch-major** (`j*C + c`) because a 64-lane store cannot scatter
  to rows 9 apart, while `F.unfold` is channel-major (`c*9 + j`). `prepare_vision` permutes the
  aligner's `w1` K axis once at load (`merge9_rows`), and the gate's `aligner` tap is compared in
  the kernel's order - comparing it to `unfold` directly reads as 1.7 and is not a bug.

## The card gate: two oracles

`python models/gaudi/tools/dsv41_vision_device.py [--grid 6x6 | --image FILE]` diffs every stage
of the card against **two** oracles, because they answer different questions:

* **`device`** - the card against the **bf16 oracle** (`VisionTower(..., "bfloat16")`, the
  reference's own dtype: bf16 linears, f32 inside the norms and the rope, bf16 stores between).
  This measures the card's own arithmetic - its summation order, its kernels' approximations -
  and nothing else. It is the number that says whether the card is right.
* **`bf16 cost`** - the bf16 oracle against the f32 one: what rounding to bf16 costs even with a
  perfect card, because the reference rounds too. It is the floor of any card-vs-f32 comparison,
  and it is not the kernels' fault.

Two measures per stage, because they disagree on a residual stream:

* **`max`** - `max|a - b| / max|b|`, the worst element. The honest number for a stage whose
  error is uniform; a lie when a few lanes cancel.
* **`rms`** - `rms(a - b) / rms(b)`, the error over the whole tensor. **The gate is on this**,
  and it passes if `rms <= --tol` (1e-1) **or** `rms <= --ratio` (3) **times the bf16 cost** -
  because a bf16 residual cancels: `x + mlp` lands near zero on some lanes, one bf16 ulp in
  either operand flips the result's sign, and 32 blocks turn that into a large `max` on a handful
  of lanes, for the bf16 *reference* as much as for the card.

  The ratio half is what makes the gate meaningful on a big grid. At 74x74 on a gradient the bf16
  reference is **2.07e-01** from f32 and the card is **1.26e-01** from the bf16 reference - closer
  to it than bf16 is to f32 - and a flat tolerance called that a failure (10/13). On the real
  240x180 image the card's `blocks` are 4.8e-01 by `max` and 5.2e-02 by `rms` against a bf16 cost
  of 2.5e-02, twice the reference's own rounding; the f32 and bf16 oracles agree on the worst lane
  and the card differs by ~0.013 on a lane of magnitude 0.01. That is bf16 cancellation, not a
  structural error - and an earlier version of this note gated on `max` and could not say so.

The residual nodes round the GEMM's f32 accumulator to bf16 **before** the add
(`resid_bias_b16.c`, `add_b16.c`), exactly where the reference's `Linear` stores its output: the
reference's `x + attn` is a bf16 add of a bf16 `Linear` output, and feeding the accumulator in
directly skipped that rounding 64 times per image.

Measured on a 6x6 grid (13/13 stages; `max` / `rms` against the bf16 oracle):

| stage | shape | card vs bf16: max / rms | bf16 cost (rms) |
|---|---|---|---|
| embed | (1024, 36) | 8.6e-04 / 3.9e-05 | 2.3e-03 |
| norm1 | (1024, 36) | 1.3e-03 / 5.3e-05 | 2.9e-03 |
| q0 / k0 / v0 | (1024, 36) | 1.7e-03 / 9.1e-05, 3.0e-03 / 1.1e-04, 1.6e-03 / 1.5e-04 | 2.6e-03 / 2.4e-03 / 2.7e-03 |
| scores | (36, 36, 16) | 2.0e-03 / 1.6e-03 | 3.2e-03 |
| o0 | (64, 36, 16) | 1.4e-03 / 1.4e-03 | 3.4e-03 |
| attn | (1024, 36) | 4.4e-03 / 2.6e-03 | 2.9e-03 |
| block0 | (1024, 36) | 4.3e-03 / 2.1e-03 | 3.5e-03 |
| blocks (all 32) | (1024, 36) | 6.5e-03 / 4.0e-03 | 3.4e-03 |
| norm / aligner | (1024, 36) / (9216, 4) | 2.0e-02 / 1.1e-02 | 9.1e-03 |
| **full** | (5120, 4) | **1.3e-03 / 4.9e-03** | 4.3e-03 |

At **1024x1024** (74x74 patches, 5476 tokens) - the grid the served path once answered "White"
for, and which no gate had run before this one - two cases, because a flat field is a weak test of
a 5476-key attention:

| 1024x1024 case | gate | `blocks` rms | bf16 cost | `full` rms |
|---|---|---|---|---|
| flat red (all 5476 rows identical) | 13/13, projections **bit-exact** (`0.000e+00`) | 4.5e-03 | 3.6e-03 | 6.1e-03 (1.4e-03 by `max`) |
| gradient (distinct patches) | 13/13 | 1.26e-01 | 2.07e-01 | 5.6e-02 |

The flat field's projections are bit-exact because every patch is the same; the gradient is the
case that actually exercises the 5476-key attention, and there the card is **closer to the bf16
reference than bf16 is to f32**. Both are 13/13, so the tower is right at this grid: the flat
field's old "White" was a span that was never spliced (see "The 4-row image bug" and "The
1024x1024 flat field" below), and the "White" a *square on white* still gets at this grid is the
model's reading of a span whose features match the oracle's (see the same section).

On a real 240x180 image (34x45 patches, 1530 tokens, a **194-token span**: 12x15 cells, so
`12 * (15 + 1) + 2`), 13/13 at `--tol 1e-1` on `rms`: every stage 2-6e-03 except the 32-block
output at 5e-02, the bf16 reference's own drift, and **1.5e-02 at the aligner's output** by
`max` (2.4e-02 before the residual rounding), which is what feeds the language model. Per
element, block 0's error against the bf16 oracle is **one bf16 ulp** (median |err|/ulp 1.04).

**The case the output-stage rule exists for, run and recorded: a flat 640x480 solid FAILS.**

The rule that a stage feeding the language model must be within `5e-2` rms **or** at most `1x` the
bf16 cost was written because `--ratio 3` used to license 0.39 rms at the aligner on a solid
image. Both images that motivated it have now been run:

| image | grid | gate | worst stages |
|---|---|---|---|
| `solid` 640x480 (one flat colour) | 35x46 | **10/13 - FAIL** | `norm` 3.35e-01 rms (bf16 cost 2.43e-01), `aligner` 3.35e-01, `full` 1.77e-01 (cost 1.32e-01) |
| `small-upscale` 240x180 (the upscale branch) | 34x45 | **13/13** | `full` 2.8e-02 rms, cost 5.6e-02 |

So the gate does what it was written to do: on a **flat** image the card's output stage is
**1.34-1.38x** what bf16 rounding itself costs, and it says so instead of passing. The residual
taps on that image are fine (`blocks` 1.43e-01 against a cost of 1.36e-01, 1.05x), so this is the
norm and aligner amplifying a residual whose own error is at the bf16 floor - a degenerate input
where the signal is small, not a broken stage. It is recorded as a **known accuracy limitation**
rather than tuned away: a flat field is not a case the model is asked about in practice, and the
served answer on it is still right.

**What drives the bf16 cost - measured, and not what this note first said.** The bf16 oracle
against the f32 one on random n x n grids, `blocks` by `max`:

| keys | 36 | 400 | 1156 | 5476 |
|---|---|---|---|---|
| bf16 vs f32, `blocks` | 7.0e-03 | 1.0e-02 | 1.2e-02 | 9.3e-03 |

**Flat in key count.** An earlier version of this note blamed "drift over 1530 keys of
bidirectional attention"; that is not the mechanism. What moves it is the **residual stream's
magnitude and its cancelling lanes**: on a real image through the release's own processor the
stream reaches `max|blocks| = 1.5e3` by block 32, where one bf16 ulp is ~8.

How big it is **depends on the image**, so the numbers are given per image - the repo's own
accuracy cases, bf16 oracle against f32, by `rms`:

| case | vit grid | `blocks` | `aligned` (the LM's input) |
|---|---|---|---|
| `flat-red-1024` (a flat field) | 74x74 | 3.7e-03 | **5.4e-03** |
| `large-gradient-1024` | 74x74 | 2.1e-01 | **1.0e-01** |
| `sq-1280` (a red square on white) | **92x92** | 1.69e-01 | **7.4e-02** |
| `grad-1280` (a gradient) | **92x92** | 2.79e-01 | **7.9e-02** |
| `small-upscale` 240x180 gradient | 34x45 | 1.5e-01 | **5.7e-02** |
| `solid` 640x480 | 35x46 | 1.3e-01 | **7.8e-02** |

So the bf16 cost at the language model's input is **5e-03 to 1.3e-01**, a 25x spread. An earlier
version of this note quoted 1.3e-02 as if it were general; that is the smooth-gradient case, and
the flat field is the best case, not the typical one. Reproduce with
`tools/dsv41_vision_accuracy_cases.py`'s image generator, which is what the table's cases are.

## The served path

`media=True` on `deepseek_v41-gaudi2-tp4`. A prefill chunk that holds an image span runs the
tower, h2d's the span into the embed graph's `img` buffer and the `[first, count]` pair into
`img_span`, and sets the executor's media register; the step program's embed section then launches
the splicing graph instead of the plain one. The arm is **prefill-only** (an image span can only
ever be in a prefill chunk), and **each chunk splices its own slice** of a span that straddles a
chunk boundary. The Engram n-gram mask is in the same path: `fill_tokens` hashes a dead position
as the pad token and blocks the look-back window at one, which is what `inference/engram.py` does
with `DEAD`.

**Boot fix.** `detect.py` refused the official checkpoint: the qwen3_5 branch's check required
128x128 block FP8, and the DeepSeek release ships **32x32 block FP8 with MXFP4 experts** (its own
config asserts it). One block check for every family read the release as "not FP8 in 128x128
blocks" and the server refused to boot on the exact checkpoint it had served before that merge.
The check is now the family's own; `tests/test_wright_cli.py` pins both directions.

**Image questions, answered through the served preset** (4 cards, modules 4-7, 8k context):

| question | image | answer |
|---|---|---|
| colour? | flat blue / green / **red** / black / white / orange / purple, **256x256** | correct (7) |
| colour? | flat yellow | "Orange" |
| what colour is the square? | red square on white, **256x256** | "Red" |
| what colour is the circle? | green circle on white, **256x256** | "Green" |
| which colour is on the left half? | four colour pairs, **256x128** | correct in 6 of 8; every "left" answer right |
| what does the image say? | "2+2" rendered, **256x128** | "2+2" |
| colour? | flat **red, 1024x1024** (74x74 patches, 652-token span) | **"Red"**, 10 of 10 at 8k and 5 of 5 at 512k, identical logprobs and an identical feature checksum every run. The "White" this row used to record is a real defect, but of a *red square on white* at that grid - see "the 74x74 grid" below |
| 2 + 2? | no image | "Four" |

The f32 tower answered flat red as "Brown"; bf16 answers "Red". Yellow as "Orange" is a hue
confusion, not a layout error - the left/right pairs prove the span's raster order is intact.

**The text path, as an A/B against `vision-base`** (no media at all), same checkpoint, same warm
recipe cache, same 8k context, plain decode, over the served HTTP API:

| | bf16 vision arm | control | ratio |
|---|---|---|---|
| prefill @4k | 11196.8 tok/s | 11179.9 | 1.0015 |
| decode w1 | 71.7 | 72.3 | 0.992 |
| decode w2 | 100.0 | 99.5 | 1.005 |
| decode w4 | 131.9 | 132.3 | 0.997 |
| decode w8 | 142.4 | 132.2-156.4 over 5 runs | within noise |

These are HTTP streaming rates, so they sit below the resident bench's figures; the A/B is the
same harness on both arms, which is what cancels the overhead. A text **prefill** still carries the
two-arm `select` and its arm (+0.15% in the A/B - the arm is inside the prefill program, so it
cannot be removed, only made cheap); a text **decode** step pays nothing, because the arm exists
only in prefill-shaped programs. That distinction is the one the first version of this note
blurred: it said "costs nothing", which is true of decode and off by 0.15% on prefill.

**512k context with an image**, booted at `-c 512000` on the same four cards:

| case | result |
|---|---|
| the seven flat colours | **7/7** |
| a 1024x1024 flat red | **"Red", 5 of 5**, with an identical feature checksum every run (`98fd543f`, `\|.\|1 6.231005e+04`) - the single "Brown" recorded here once did not reproduce |
| 256 and 768 flat red | "Red", "Red" |
| a prefix-cache hit **over an image span**: the same prompt four times | `262 tokens computed (256 cached)` on requests 2-4, and the answer right every time, for red, blue and green |

That last row is the case this note used to call "believed unreachable but not proved". The store
needs the prompt's resident tokens at the cache's alignment, so a ~200-token prompt is never stored
(`0 cached`); at ~260 tokens the 256-token prefix - the whole 184-token image span and part of the
filler - is restored, and the answer is unchanged. A restore that begins **inside** a span is
impossible: the span is atomic (the planner keeps it in one row) and its cache keys are identical
across the whole span, so a shared prefix holds either all of it or none.

**Full-size images: it was the KV pool's memory accounting, not the grid.** A 1280x1280 image
(92x92 patches) used to fail `compile ds41_vision_H92W92_f` with
`synDeviceMalloc(&c->ws) failed: status=26` and take the serving rank down with it. Two
measurements moved the diagnosis:

* **92x92 compiles fine on an idle card** - 2.2 s, 6.51 GiB - and it still compiles with 78 GiB
  held in 105 blocks and 16.6 GiB free, so it is neither a grid ceiling nor fragmentation.
* The tower's cost is the **only** super-linear term in it: `(patches, patches, heads)` scores in
  f32 plus the softmax in bf16 = **96 bytes per (key, query) pair**. Measured as the recipe's
  workspace, which is what `synWorkspaceGetSize` reports and what `synDeviceMalloc` has to find:

  | grid | patches | scores + softmax |
  |---|---|---|
  | 34x34 | 1156 | 0.12 GiB |
  | 74x74 (1024x1024 image) | 5476 | 2.68 GiB |
  | 86x86 | 7396 | 4.89 GiB |
  | 92x92 (1280x1280 image) | 8464 | **6.41 GiB** |
  | 108x81 (1500x2000 image) | 8748 | 7.35 GiB |

The workspace is a **single per-context allocation** (`grow_workspace`), shared with the LM's step
tables - and `workspace_reserve()` counted only the LM's shapes. So the KV pool took 90% of what
was free (13.4 GiB of 20.7) and left ~3 GiB, while the tower needed 6.5 GiB the first time a
1280x1280 image arrived. 74x74 (2.7 GiB) fit in what was left, which is why 1024x1024 worked and
1280x1280 did not.

`workspace_reserve()` now adds the tower's largest possible grid when the model serves images:
`max_image_tokens` (1024) bounds a span at 31x31 aligner cells = 93x93 patches = **6.69 GiB**. The
pool gives up 6.7 GiB of its 13.4 and holds **6,973,440 tokens**, still well over the 4,194,304 an
8-sequence 512k config needs.

Served after the fix: **1280x1280 red square -> "Red"**, **1280x1280 circle -> "Circle"**,
**1500x2000 red square -> "Red"** (the exact case that was a 500), 1024x1024 -> "Red". And the
newly reachable grid is **gated**: 92x92 is **13/13** on a red square on white and **13/13** on a
gradient, with `full` at 7.35e-02 and 7.06e-02 rms against bf16 costs of 9.84e-02 and 1.46e-01 -
the card is closer to bf16 than bf16 is to f32.

The guard that used to refuse these is now a **memory bound** (`MAX_GRID_BYTES`, 8 GiB of
attention scratch), not a 74x74 ceiling, so it only catches a grid the processor should not have
produced. A **flat** field at 92x92 still answers "Black"/"Maroon" where a shape on white answers
correctly - the degenerate-input effect the gate reports on `solid` (see above), not a grid
fault.

## Several images in one prompt

Both vision towers take any number of images per prompt. The recipe already modelled it (the
payloads are `Vec<Image>` with ordered, disjoint spans); the device contract was singular at
every layer, and each is now plural:

| layer | before | now |
|---|---|---|
| `splice.c` | one `[first, count)`, `img[c, t - first]` | a **flat** `(3 * (MAX_SPANS + 1),)` i32 table: `[nspans, 0, 0]`, then `[first, count, off]` per span; `img[c, off + t - first]` |
| `img` buffer | `(H, T)`, one span's features | the spans' features **packed** in span order; `off` is a running sum of the earlier counts. Only the packed rows are uploaded |
| `img_span` | `(2,)` | `(3 * (MAX_SPANS + 1),)`, `MAX_SPANS = 64` in `common/layers.py`; the count is a runtime input, so **one compiled graph serves any number of images** |
| Engram mask (DS) | `Option<(first, last)>` | `Vec<(row, first, last)>` over **every image of every row's prompt**, absolute positions, rebuilt from the plan on **every** step |
| payload `token_spans` | `[]` for every family | one `(start, length)` per image: the engine's **atomic prefill spans** |
| Python gates | `splice_span` raised on >1; Qwen asserted one contiguous run | `splice_spans` / `slice_media` return the chunk's spans with their offsets |

The count is a runtime input on purpose: a node parameter would be baked in, and every image
count would be its own recipe.

**Atomic spans.** The engine's planner has kept `atomic_prefill_spans` whole inside one prefill
row since before this work - and every payload declared none, so the machinery was unused and the
runner's per-chunk slice was the only thing keeping a straddled image whole. The payloads now
declare their spans, so an image is **never split across a chunk boundary** (the reference's own
`assert start_pos == 0`), and a request whose image does not fit one row is refused by name. The
per-chunk intersection stays as a safety net for a prefix-cache restore, which can begin a chunk
anywhere. `test_engine_keeps_each_image_whole_in_one_prefill_row` pins both halves.

**The Engram mask is the whole prompt's, on every step, and scoped to its row.** Three faults,
one root: the mask is applied by position, and the first version only covered the images the
chunk itself spliced.

* A later chunk's n-gram look-back reaches the earlier images' tokens through the cache, and the
  reference keeps every image DEAD for the whole sequence. With only the chunk's own spans
  masked, the first of two images hashed as real tokens into the chunk that held the second, and
  the model answered the second image with the first's colour (3/12 right; the same two images in
  one chunk, 8/8).
* A step that did not splice called `clear_media()`, which **is** the mask: every later chunk and
  every decode step ran unmasked. The mask is now rebuilt from the plan's own payloads on every
  step, prefill or decode, and only a step with no media at all clears it. `enqueue` is wrapped
  too: the distributed path never calls `forward`, and its first step inherited whatever the last
  plan left.
* In a batched step the rows share the position axis, so row 1's image blanked row 0's same
  positions. The mask carries its row.

`set_media` takes `[(row, first, count)]` and is the mask **only**; `set_splice(uploaded)` is what
selects the splicing embed graph (see "Three scopes" below - deriving that register from the mask
was a blocker).
`test_the_mask_stays_on_for_a_step_that_does_not_splice`,
`test_a_chunk_past_the_image_takes_the_plain_embed_graph` and
`a_rows_mask_does_not_blank_another_rows_positions` pin it.

**A batched prefill spliced the image into the wrong row - twice, in opposite directions.** The
first attempt assumed the kernel's index space is the step's whole token axis (all rows
concatenated) and rebased the table by `token_indptr[r]`. That is true for **decode**, which
pushes `r` as the column, but **false for prefill**: `prefill_row` pushes column **0** and runs
each row as its own pass at its own bucket. So a row-relative table spliced the image into the
text request's columns, and the "fix" then shifted a `r>0` image past `t` (dropped) and applied a
row-0 image's table to **every other row's pass** (corrupting a second request's prompt) - which
is routine at batch 2-8, since the scheduler batches ready prefills with no media-specific
`batch_key`. Both directions are the same mistake: assuming a layout the executor does not use.

The table is now **per plan row, in that row's own columns**, keyed by row, with the rows'
features packed into one block and each table's `off` renumbered into it; the executor uploads a
row's table and features **inside that row's pass** (ahead of the step program in the same
`run_sequence`, because the runtime's stream is thread-local and the server submits from more
than one thread - a separate submit is unordered against the pass, which read the previous row's
features: red answered "Orange"). `test_a_batched_prefill_splices_the_image_into_its_own_row` and
`test_two_image_rows_in_one_step_splice_both` are the reproductions, and both are RED on the
step-wide version. Served: 4 distinct colours in one step 60/60, 8 concurrent 24/24.

**And the splice's `img` was as wide as the bucket, not the buffer** - see "The 4-row image bug"
below, which is what actually produced the stray-row answers.

**Two latent single-image assumptions found on the way**, both in Qwen's `prepare_image_prompt`:
`expected = prod(grids[:, 1:]).sum()` is right for one image and wrong for two (a product over the
image axis instead of a sum of `h*w`), and the features were indexed by an image's **prompt
position** rather than its offset into the packed block - harmless for one image at the start of
a prompt, wrong for the second of two. Both are fixed and pinned by `test_two_images_pack`.

**Measured through the served preset** (4 cards, 8k context, bf16):

| case | result |
|---|---|
| two images, one chunk, asked by shape (square / circle), four colour pairs, both orders | **7/8** (8/8 before the residual rounding; the miss is a yellow square as the second image, below) |
| a text request and an image request in flight together, batched into one prefill step | **10/10** after the mask row-key fix (was 4-6 of 10 wrong: the text row took row 0's mask) |
| three images, one chunk, asked in order | **3/3** |
| two images with a text gap, bisected: 0 / 50 / 150 / 300 / 600 words | both right at every length |
| the same at 900 / 1300 words | the first image degrades to the background colour |
| **text-only control**: two statements with the same gaps | right through 900 words, the first lost at 1300 |

The degradation at long gaps is the model's recall over meaningless filler, not the splice. Two
matched controls settle it, both through the same server:

| prompt | one chunk (~1.6k tokens) | two chunks (~2.6k tokens) |
|---|---|---|
| image + filler + "The secret word is X." + question | reads X | **fails** |
| the same text, no image | reads X | **fails identically** |

**And at 20k and 59k tokens, re-measured on the final build.** An image behind ~20k tokens of
filler (`wordN` filler, three colours): **3/3** right. At **~59k tokens** it is **2/3** -
`blue` and `red` right, `green` answered "black", deterministically over three runs - and the
splice is verified at that length in the same log (`1 span(s) at row columns [149]+[184]`, chunk
`58880+335`, one masked span, the per-colour feature checksum). So the image still lands correctly
at 59k; what fails is the model's reading of a colour 59k tokens behind 59k tokens of noise. That
is a long-context recall limit, not a splice limit, and it is the same shape as the 1300-word
result above.

The text arm fails the same way at two chunks, so the image is not implicated; the filler is
`alpha123456`-style random tokens, which is close to incompressible noise. And at every length the
splice is verified at the device: the kernel on two spans (3 tests), the real `embed_img` graph in
isolation with two spans (both columns get distinct features, text columns untouched), the packed
features on the host, and the upload read back from the card. The "first=, second=" format on
flat fields also fails for a **single** image with a short gap, so the shape-based questions are
the discriminator.

**And the chunk that holds no image takes the plain graph** - verified on the served path, not
argued: a ~2.6k-token prompt with its image at `[2, 186)` logs **one** splice line, for chunk 0,
and none for chunk 1, and the colour questions about that image still answer correctly at that
length (3/3). Before the `set_splice` fix the same run would have logged the mask on chunk 1 and
re-spliced chunk 0's 652 features over chunk 1's columns 2..653.

The line the current build prints, quoted whole from a 198-token run, is:

```
[media] row 0: 1 span(s) at row columns [2]+[184] (chunk 0+198): 1 masked; features 362e22d3 |.|1 2.347138e+04 max 7.6172e-01
```

**It names the plan row and the row's own columns, and no longer a step column or a `row at N`
offset** - those went with the step-wide table, because a prefill row is its own pass at column 0
(see "the splice is per row" above). So the batched-step evidence is not in this line: what this
line can say is *which row* spliced and *where in that row*, and `chunk <context>+<row tokens>`
says how much of the row this pass held.

**The one two-image miss is contrast, and the control settles it.** A **yellow square on white**
as the second image is answered with the first image's colour (`purple circle + yellow square ->
square "Purple"`); the same pair reversed is right, and every other pair is symmetric. The cause
is not the splice but the shape's visibility: yellow's luminance is ~0.93 against white's 1.0, so
after the processor's normalisation the square has almost no edge. Give it a 3 px black outline
and the same two-image prompt answers **"Yellow"**; put it on black, **"Yellow"**; a single image
of it, **"Yellow"** either way. So the model reads the other image's colour when it cannot see
the shape, which is what a low-contrast fill produces at 128x128. It was right before the
residual nodes took the reference's bf16 store - that rounding moved a case that sits on the
threshold, which is a statement about the case, not the tower (the 6x6 and 74x74 gates are one
ulp from the bf16 oracle).

**Several image rows of one batched prefill step splice, each in its own columns.** A prefill row
is **its own pass** on the card (the executor runs a row's chunks at step column 0), so the
splice is per plan row: each row's table is in the row's own columns, keyed by row, the rows'
features pack into one pinned block in step order and each table's `off` is renumbered into it,
and the executor uploads a row's table and features **inside that row's pass**, ahead of the step
program in the same `run_sequence`. That last placement is load-bearing and was measured the
hard way: the runtime's stream is **thread-local** and the server submits steps from more than
one thread, so a splice uploaded by a separate `submit` is unordered against the pass - a row of
a multi-row step ran its embed before its own upload landed and read the **previous row's
features** (red answered "Orange", orange "Red"). With the uploads in the pass, that cross-row
bleed is gone: 2 concurrent images asked by shape **12/12**, 1-3 rows **24/24**, 6 concurrent
**24/24**, **8 concurrent 24/24**. `MAX_SPANS` is per row's table. A text row beside an image row
is supported and now also correct - it used to take row 0's mask, which is the row-key fault in
"Three scopes" below.

**The 4-row image bug: `img` was declared as wide as the bucket, not as wide as the buffer.**

A batched prefill packs **every** splicing row's features into one `img` buffer, so row `r`'s
block starts at `off` = the sum of the earlier rows' span columns - `0, 184, 368, 552` for four
rows. But `embed_graph(media=True)` declared `img` as `(hidden, tokens)` where `tokens` is the
step's **bucket** (512 for a 198-token prefill row). A row whose block ended past the bucket
therefore read **outside the declared tensor**, and `rg_splice_f32` **silently wrote nothing**
for those columns: the row's embed stayed zeros, and the model answered "Blue" - the answer to an
unspliced image. One row per 4-row step, any position, ~20% of steps; 1-3 rows pack to 552 at
most, which is why they looked clean.

Proved on the card at the serving shape, in four seconds and with no server
(`tests/test_splice_real.py`): a 184-column span at `first=2` into a **512**-column graph bound to
a **2048**-column buffer - the width the model allocated then, and the width the card test still
binds, which is the conservative case - gives

| span's block | columns wrong |
|---|---|
| `off 0` (needs 0..184) | none of 512 |
| `off 184` (needs 184..368) | none of 512 |
| **`off 368`** (needs 368..552) | **the 184 span columns** |
| **`off 552`** (needs 552..736) | **the 184 span columns** |

With `img` declared at the buffer's width the same four cases are all correct. The fix is two
lines: the graph declares `img` at `max(tokens, img_tokens)` and the model passes the buffer's
real width (`img_columns`), so the declaration matches the allocation. The runner also **refuses,
by name**, a step whose packed block would exceed the buffer rather than splicing it short.

**And the declaration is pinned behaviourally, not by source text.** `tests/test_img_width.py`
builds the real `embed_graph(media=True)` on a card and asserts the graph's `img` tensor is
`(hidden, img_columns)` and is an input, then compiles it at that width - so a declaration narrower
*or* wider than the allocation fails, which the earlier source-text assertion could not do. It is
RED on the old declaration: built with `img_tokens=tokens` the graph declares `(1024, 512)` where
the test wants `(1024, 8192)`. (That file was first committed red - a `types.SimpleNamespace` where
`GlmLayerGraph` calls `dims.gathered` - which is what a test that is never run does; it is fixed
and is run.)

**The buffer is sized for the batch, not for one bucket.** `img_columns` is
`max(TMAX, max_batch_size x max_image_tokens)` - **8192 columns at the serving preset** (batch 8,
a 1024-token span each), which is 168 MB a rank for the `img` buffer alone, allocated only when
`media=True`. At `TMAX` (2048) only **three** 1024x1024 spans fit (652 columns each) and the
fourth tripped the refusal above, failing the whole step - text rows batched with it included.
That is why the buffer is a property of the batch: `max_batch_size` full-size spans is what the
batch target needs, and the allocation, `img_shape` and the graph's `img_tokens` all read the one
property so they cannot drift. **So the step limit at this preset is 8 full-size images per step**
(one per row of a batch of 8), where `TMAX` allowed **3**; a step whose packed spans still exceed
it - more images than the batch, or a row carrying several - is refused by name, and that refusal
fails the whole step, text rows included. That is a stated size, not a discovered one: the buffer is
`max_batch_size` full-size spans because that is the batch target.

Served on modules 4-7 after the fix: four distinct colours in one step **60/60** (was 5/40),
four identical images **48/48**, 6 concurrent **24/24**, **8 concurrent 24/24**, two concurrent
asked by shape 12/12, three identical 18/18, a single image 8/8.

The hunt is worth recording because every indirect measurement pointed elsewhere: the span table
and the features read back **in-stream inside the pass** were right (`nspans=1`, right span, `img`
column maxdiff 0), `R_MEDIA` was 1 at the pass, the mask, the bucket, the tower, the KV pages,
overlap, prefetch and the text path were all cleared. What broke it was the **one** thing that
only a batched step can violate: a block whose offset exceeds the tensor the kernel is told about.

**`--step-transport native` is refused for a media preset**, at argument parse time
(`deploy/serving.py`, with a test in `tests/test_wright_cli.py`). A follower's replay calls the
native executor's `forward_step` directly, so it never runs the runner's media preparation: its
Engram mask is empty and its splice register is clear, so it launches the plain embed graph while
rank 0 splices - every rank but the first drops the image, silently. The refusal is placed after
the replicated-layout check so both keep their own message. `socket` (the default on one host) is
what every measurement in this note used.

**The 1024x1024 flat field: deterministic now, and the old "White"/"Brown" was a dropped span.**

A 1024x1024 flat red used to be recorded here as answering "White", "Brown" and "Red" - and this
section used to call that a near-tie in the model. **That explanation was wrong for "White", and
the measurement says what the real behaviour is.** At **8k context**, served five times alone and
five times beside a concurrent text request on the final build (and twenty times before the last
of the fixes), the same build and greedy decoding:

```
r0..r4 alone:      'Red'  Red -0.41, Mar -1.83, Brown -2.70, Black -3.18   (every round)
r0..r4 concurrent: 'Red'  Red -0.41, Mar -1.83, Brown -2.70, Black -3.18   (every round)
```

**At 512k it is "Red" too, 5 of 5**, with the span `[2]+[652]`, one masked span and the *same*
feature checksum on every run (`98fd543f`, `|.|1 6.231005e+04` - the value an independent
`DeviceTower.span_embeddings` run gives for that image). An earlier single observation of "Brown"
at 512k did not reproduce, and is withdrawn: one sample from a grid where the top token sits at
-0.41 is not evidence of anything.

**But a red *square on white* at 74x74 is read as "White", confidently, and that is a real defect
at that one grid.** Served, same prompt, only the size changing:

| size | patch grid | answer | top logprobs |
|---|---|---|---|
| 896 | 64x64 | "Red" | `Red -0.00` |
| 1008 | 72x72 | "Red" | `Red -0.05` |
| **1024** | **74x74** | **"White"** | **`White -0.13`, `Red -2.34`** |
| 1056 | 76x76 | "Red" | `Red -0.02` |
| 1280 | 92x92 | "Red" | `Red -0.03` |

The tower is **not** the cause: the device gate on that exact image at 74x74 is **13/13**
(`full` 7.84e-02 rms against a bf16 cost of 1.00e-01). Its neighbours, and 92x92, are right, and
the answer is *confident* rather than a near-tie - so this is not the old "undecided on a
degenerate input" story either. A flat field at 74x74 still answers "Red" (weakly, `-0.41`), so
the grid is not uniformly broken.

**And the span the LM receives at that grid was measured, not inferred: it is the tower's span.**
The `[media]` line prints `|.|1` and `max` of the features the runner splices, so those two
numbers, against the same PNG through the CPU oracle at bf16 (the dtype the card computes in):

| image | grid | served `\|.\|1` / `max` | bf16 oracle | f32 oracle |
|---|---|---|---|---|
| red square on white, 1280 - the control, answers "Red" | 92x92 | `1.139846e+05` / `8.0078e-01` | `1.139919e+05` / `8.007812e-01` | `1.135144e+05` / `8.020980e-01` |
| red square on white, 1024 - the defect | 74x74 | `7.621795e+04` / `8.2422e-01` | `7.625317e+04` / `8.242188e-01` | `7.596522e+04` / `8.204405e-01` |

`max` matches the bf16 oracle to the last printed digit in both rows, and is a bf16-representable
value in both; `|.|1` is within 6e-05 (control) and 5e-04 (the defect) relative. The span is 652
columns at 74x74, one masked span, chunk `0+654` - the same shape as the flat red that answers
"Red" at that grid. **So the language model receives the reference tower's own features for this
image, through the same span, mask and layout that work at that grid for a different image: the
"White" is the model's reading of a correct span, not the splice.** That makes it a measured
accuracy limit like the `solid` 640x480 gate result and the 59k-token recall result, not a wiring
fault - and the discriminator is worth keeping in the note because the previous two wrong answers
on this grid *were* wiring, so "the tower is fine" has to be shown, not assumed.

Ten of ten at 8k, and the **logprobs are identical to the digit on every run** - so the answer is
not sensitive to per-boot numerics, and "White" (which is not even in the top four, and would need a
>2.8-nat reversal) cannot be produced by this distribution. The near-tie story was an inference from
three observations that had a different cause.

The cause of the *flat field's* old "White" and "Brown" was the `img` width bug above: **a span
that is never spliced reads exactly like a prompt with no image**, and that is what those two
answers were. With `img` declared at the buffer's width the flat field answers "Red" every time,
alone or batched. The lesson is in the section above: a wrong answer on one image is a wiring
question first and a model question last - which is why the square on white at 74x74 was chased to
the features before it was called a model result.

The rest of the gate's statement about this grid stands unchanged: the tower is 13/13 at 74x74,
the Rust preprocessing matches the release with `max|diff| 0.000e+00`, and bf16 drift at that grid
is 2.07e-03.

The production server cannot arbitrate: the one on this box (modules 0-3, 512k) **serves text
only** (`this model serves text only`), so vision is a new capability of this branch.


## Three scopes, and the one that was conflated

The image path has three things that must stay separate, and the fault that cost the most was
merging two of them:

| | scope | what selects it |
|---|---|---|
| the **mask** (Engram n-gram hash) | every image of every row's prompt, **every** step, prefill or decode | nothing: it is applied per position at fill time |
| the **splice** | the one prefill chunk that holds part of an image | `set_splice(uploaded)`, which is what the step program's embed section selects on |
| the **tower** | a chunk that splices | `prepare_image_prompt`, cached per payload digest (two entries) |

Deriving the splice register from the mask - which the first version did, because the mask was
the only image state the executor had - launches the splicing embed graph on a chunk that holds
no part of an image. It then re-splices the previous chunk's features into this chunk's columns:
a 4000-token prompt with its image at `[100, 752)` writes those 652 features into chunk 1's
columns 100..751. On the *first* such step the table is uninitialised (`synDeviceMalloc` does not
zero, which is why the arena and the state are memset), so the kernel reads a garbage span count
and scans past the 780-byte table. `test_a_chunk_past_the_image_takes_the_plain_embed_graph` is
the regression test and is RED on the merged version; the span table is zeroed at allocation as
well, so a mistaken selection is a copy rather than a garbage read.

The mask comes from the payload's own `images` (`(start, len(types))`), so it costs nothing and
never runs the tower - which matters because a decode step of an image prompt carries the mask
too, and building it from `prepare_image_prompt` would put a tower launch on every decode step of
every image request.

**And the mask's row key was wrong for prefill.** `fill_tokens` applies the mask by `(row,
position)`, where `row` is the index into the step's `Rows`. For **decode** that index *is* the
plan row (`decode_pass` pushes `r` as the column), but for **prefill** every pass holds exactly
one row, so its index is always **0** - while `set_media`'s spans are keyed by plan row. So every
prefill row used **plan row 0's** mask:

* with the image in **row 0** and a text request in row 1, the text row's positions 2..186 were
  marked DEAD and hashed as pad - measured: the text request answered `"2.0."` to "the capital of
  France", **4 of 10** rounds beside a 128x128 image row and **6 of 10** beside a 1024x1024 one;
* with the image in **row 1**, its own image tokens were never masked, so its n-grams spanned the
  image.

`set_media`'s spans are now rebased to the pass's plan row, which every fill names as an argument
(`media_row`; `None` for decode). Re-measured after the fix: text beside a 128x128 image **0/10**
wrong, beside a 1024x1024 image **0/10**, text+text 0/10. This is the case the review's blocker
pointed at from the other side - a row offset that assumed the step-wide layout - and it is why the
served "text beside an image" number in the first version of this note was luck rather than a
result.

**And the state that could be forgotten is gone: the mask row is an argument to every fill.**
`fill_tokens` keys the mask by the row of the step it is filling, so a prefill fill must rebase its
plan row's spans onto 0 and a decode or speculative fill must not - and the faults in this section
were all one fault, a fill that did not know its row. It used to be a `media_row` field set at three
call sites: `prefill_row` (`Some(r)`), `decode_pass` (`None`) and, after the review found it, the
top of `speculate` (`None` - its verify rows are concatenated, so a `Rows` index *is* the plan row;
without that it inherited the last prefill row's `Some(r)`, rebased row `r`'s spans onto row 0 and
left row `r` unmasked, while the drafting fill disagreed in the same step). **There is no field
now.** `fill` and `fill_with` take `media_row: Option<usize>`, and each of the three remaining fills names it
at its own call site: the decode fill `None`, the speculative verify fill `None`, and the prefill chunk fill
`Some(r)` (the retired replay chunk also passed its plan row explicitly rather than inheriting it; bounded
replay has since been removed). **A fill must now name its row** - the compiler will not
let one go unnamed, and there is no field left to inherit, which is the real win. It does not make
the wrong answer a compile error: `None` is type-valid at a prefill site too, and the review proved
that by passing it there and watching `cargo check` pass. What is gone is the *inheritance*; what
remains is five call sites that can be read. The review asked for a RED test here, and there is no
CPU test that can reach this decision - it lives in the pyo3 executor and needs a device - so the
state that could go stale was deleted instead of pinned.

Two things stay open and are recorded rather than fixed. `ds41::fill_draft` takes no media at all,
so the **drafting** fill never masks an image span - reachable only with `--draft-tokens > 0`, and
the vision preset has 0, so it is latent. And the drafting fill is the one fill still outside this
argument, which is why it is named here rather than assumed.

## The 8-card preset: `media=False`, and what turning it on takes

Vision is on `deepseek_v41-gaudi2-tp4` (4 cards) only. The 8-card preset is a different model
shape - DSpark drafting, `world_size=8` - and enabling images there is not a flag flip:

1. **the splicing embed graph per chunk bucket.** `embed_graph(..., media=True)` is a separate
   graph per `T`; the 4-card preset compiles 12 of them. The 8-card preset's buckets are its own,
   so it is another set of recipes compiled and cached per host.
2. **`img` / `img_span` in its `io`, and the `img` buffer scales with the batch.** It is
   `(hidden, max(TMAX, max_batch_size x max_image_tokens))` f32 - 168 MB a rank at batch 8, but the
   8-card preset's `max_batch_size` is **64**, which would be **65536 columns = 1.34 GB a rank**
   against a KV pool that is already tight at 8 cards. So a media-capable 8-card preset needs either
   a smaller media batch or a cap on `img_columns`; it is not just "the same buffers, once".
   Allocated only when `media=True` (this branch does gate it), so nothing is paid today.
3. **the runner's `_prepare_media` wired to that preset's executor.** The 4-card path is
   `DeepSeekV41GaudiRunner.forward`/`enqueue`; the 8-card preset runs the distributed path
   (`enqueue_distributed`), which this branch wraps but has **not** been exercised with an image.
4. **the tower's recipe cache and warmup.** A new grid is a new tower recipe, compiled on first
   sight; the 4-card warmup primes the common grids at startup, and the 8-card preset has no such
   warmup.
5. **a gate run on eight cards.** Nothing here has been measured on eight: not the tower, not the
   splice, not the text A/B.

The first two are work; the third is the risk (an untested distributed path); the fifth is what
would make it a claim rather than a hope.

## What this branch does not change

The DeepSeek text path's step code: `model.py`, `layers.py`, `native.py`, `runner.py`, `cache.py`,
`rope.py`, `crates/resin-py/src/gaudi_ds41.rs`. The text A/B above is the non-regression
argument, and it is a measurement rather than a code-reading claim.

## Running the gates

```bash
. cases/wright/env.sh
export PYTHONPATH=/usr/lib/habanalabs:$PWD/models/gaudi     # the venv's editable install
export RESIN_GAUDI_CACHE=cases/wright/cache/resin-gaudi-dsv41-vision
export RESIN_DS41_CKPT=~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170
cd models/gaudi

python tools/dsv41_vision_reference.py            # 16 stages, bit-exact
python tools/dsv41_vision_reference.py --red      # the control must fail
python tools/dsv41_vision_device.py --grid 6x6    # the card, 13 stages, two oracles, rms-gated
python tools/dsv41_vision_device.py --image IMG   # a real image; run a 1024x1024 (74x74) too -
                                                 # and prefer one with content to a flat field, which
                                                 # exercises the 5476-key attention far less
python tools/dsv41_vision_accuracy_cases.py       # 14 images, all bit-exact against the reference
python -m pytest tests/test_dsv41_vision.py tests/test_splice_multi.py tests/test_softmax_rows_n.py -q
                                                # 27 + 3 (the splice kernel) + 2 (the ragged softmax)
cargo test -p resin-gaudi --test image_mask     # 3, the Engram mask (an integration test)

# `cargo test -p resin-gaudi --lib` does NOT build: `step.rs` has a test for a register layout
# production no longer has (it reads `Counts.radix`, which became `pfsel` and gained two more
# selectors). That is another feature's repair, and a test rewritten without its production
# model would be worse than one that does not compile - which is why the mask tests live in
# `tests/image_mask.rs`, which builds against the library.
```

The served preset:

```bash
HABANA_VISIBLE_MODULES=4,5,6,7 wright -m "$RESIN_DS41_CKPT" -dev 4,5,6,7 --ranks 4 \
    -c 512000 -np 8 --spec-draft-n-max 0 --engram host --cache-dir "$RESIN_GAUDI_CACHE" --port 8080
```
