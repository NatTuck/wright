# DeepSeek-V4.1-Flash vision: the tower in bf16, served on four cards

Status: **the tower runs in bf16 on the card, gated stage by stage against two oracles, and the
served preset answers image questions at 8k and 512k context.** This note says what is built,
what is measured, and what each number means - in that order.

The design record this implements is `notes/dsv41+vision.md`; where the two disagree, this file is
the measurement and that one is the plan.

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
| `tests/test_dsv41_vision.py` | 22 tests: the gates, the RED control, the span layout, the rope, the payload integration, the multi-image packing and the runner's mask. |

## The CPU gate

`python models/gaudi/tools/dsv41_vision_reference.py --image IMG` builds the reference `ViT` and
`Aligner` from the checkpoint's own module in float32 and diffs 16 stages. Measured: **bit-exact
(`0.000e+00`) on every stage**, on a synthetic 28x28 grid, a real 240x180 image (34x45) and a
2048x512 image (37x147). The attention is compared twice - the reference's
`scaled_dot_product_attention` against a manual `softmax(q k^T / sqrt(d)) v` from its own q/k/v -
and they agree to `0.000e+00`, so the bidirectional formula is proved, not assumed.

The RED control (`--red`) permutes the rope's frequency layout and must fail: it turns 12 of 13
stages red, up to `1.9` on q, while `norm1` and `v` - which never see the rope - stay green.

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

Measured on a 6x6 grid (`--tol 3e-2`, 13/13 stages):

| stage | shape | card vs bf16 oracle | bf16 cost |
|---|---|---|---|
| embed | (1024, 36) | 8.6e-04 | 3.1e-03 |
| norm1 | (1024, 36) | 1.3e-03 | 4.7e-03 |
| q0 / k0 / v0 | (1024, 36) | 1.7e-03 / 3.0e-03 / 1.6e-03 | 5.3e-03 / 4.7e-03 / 2.9e-03 |
| scores | (36, 36, 16) | 2.0e-03 | 5.5e-03 |
| o0 | (64, 36, 16) | 1.4e-03 | 3.4e-03 |
| attn | (1024, 36) | 4.4e-03 | 3.6e-03 |
| block0 | (1024, 36) | 4.3e-03 | 6.3e-03 |
| blocks (all 32) | (1024, 36) | 6.5e-03 | 7.0e-03 |
| norm / aligner | (1024, 36) / (9216, 4) | 2.0e-02 | 2.5e-02 |
| **full** | (5120, 4) | **1.3e-03** | 2.4e-03 |

On a real 240x180 image (34x45 patches, 1530 tokens, 652-token span), 13/13 stages: every stage
2-6e-03 against the bf16 oracle except the 32-block output at 1.5e-01, whose own bf16 cost is
5.2e-02 - the bf16 reference drifts too, over 1530 keys of bidirectional attention - and **2.4e-02
at the aligner's output**, which is what feeds the language model. Per element, block 0's error
against the bf16 oracle is **one bf16 ulp** (median |err|/ulp 1.04, uniform across tokens and
lanes), so it is rounding and not a structural error.

The `norm` and `aligner` rows read 2e-02 only because their tensors are small (max 2.4e-2): one
bf16 ulp there is ~1e-4 absolute, which is the same rounding as everywhere else.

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
| colour? | flat blue / green / **red** / black / white / orange / purple | correct (7) |
| colour? | flat yellow | "Orange" |
| what colour is the square? | red square on white | "Red" |
| what colour is the circle? | green circle on white | "Green" |
| which colour is on the left half? | four colour pairs, 256x256 | correct in 6 of 8; every "left" answer right |
| what does the image say? | "2+2" rendered | "2+2" |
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
same harness on both arms, which is what cancels the overhead. The media arm costs **nothing** on
the text path: the splice exists only in prefill-shaped programs.

**512k context with an image.** The preset boots at `-c 512000` and answers an image question
(see `Running the gates` below for the command). Prefix-cache restore inside an image span is
believed unreachable (the reference asserts `start_pos == 0`) but is not proved.

## Several images in one prompt

Both vision towers take any number of images per prompt. The recipe already modelled it (the
payloads are `Vec<Image>` with ordered, disjoint spans); the device contract was singular at
every layer, and each is now plural:

| layer | before | now |
|---|---|---|
| `splice.c` | one `[first, count)`, `img[c, t - first]` | a **flat** `(3 * (MAX_SPANS + 1),)` i32 table: `[nspans, 0, 0]`, then `[first, count, off]` per span; `img[c, off + t - first]` |
| `img` buffer | `(H, T)`, one span's features | the spans' features **packed** in span order; `off` is a running sum of the earlier counts. Only the packed rows are uploaded |
| `img_span` | `(2,)` | `(3 * (MAX_SPANS + 1),)`, `MAX_SPANS = 64` in `common/layers.py`; the count is a runtime input, so **one compiled graph serves any number of images** |
| Engram mask (DS) | `Option<(first, last)>` | `Vec<(first, last)>` over **every image of the prompt**, absolute positions |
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

**The Engram mask is the whole prompt's, not the chunk's.** A later chunk's n-gram look-back
reaches the earlier images' tokens through the cache, and the reference keeps every image DEAD
for the whole sequence. With only the chunk's own spans masked, the first of two images hashed as
real tokens into the chunk that held the second, and the model answered the second image with the
first's colour (3/12 right; the same two images in one chunk, 8/8). `set_media` now takes every
span of the prompt; `a_later_chunk_looks_back_into_an_earlier_image_as_dead` pins it.

**Two latent single-image assumptions found on the way**, both in Qwen's `prepare_image_prompt`:
`expected = prod(grids[:, 1:]).sum()` is right for one image and wrong for two (a product over the
image axis instead of a sum of `h*w`), and the features were indexed by an image's **prompt
position** rather than its offset into the packed block - harmless for one image at the start of
a prompt, wrong for the second of two. Both are fixed and pinned by `test_two_images_pack`.

**Measured through the served preset** (4 cards, 8k context, bf16):

| case | result |
|---|---|
| two images, one chunk, asked by shape (square / circle), four colour pairs, both orders | **8/8** |
| three images, one chunk, asked in order | **3/3** |
| two images with a text gap, bisected: 0 / 50 / 150 / 300 / 600 words | both right at every length |
| the same at 900 / 1300 words | the first image degrades to the background colour |
| **text-only control**: two statements with the same gaps | right through 900 words, the first lost at 1300 |

The degradation at long gaps is the model's recall over meaningless filler, not the splice: the
text-only control shows the same cliff a few hundred tokens later (the vision prompts are ~370
tokens longer at the same word count - two 184-token images), and at every length the splice is
verified at the device: the kernel on two spans (3 tests), the real `embed_img` graph in
isolation with two spans (both columns get distinct features, text columns untouched), the
packed features on the host, and the upload read back from the card against the host array. The
"first=, second=" format on flat fields also fails for a **single** image with a short gap, so
the shape-based questions are the discriminator.

**Still refused, by name:** two rows of one batched prefill step both carrying images - the
executor's media register is the step's, not the row's (`NotImplementedError`), and more than
`MAX_SPANS` images in one chunk.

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
python tools/dsv41_vision_device.py --grid 6x6    # the card, 13 stages, two oracles
python tools/dsv41_vision_device.py --image IMG   # a real image
python -m pytest tests/test_dsv41_vision.py tests/test_splice_multi.py -q   # 22 + 3 (the splice kernel)
```

The served preset:

```bash
HABANA_VISIBLE_MODULES=4,5,6,7 wright -m "$RESIN_DS41_CKPT" -dev 4,5,6,7 --ranks 4 \
    -c 512000 -np 8 --spec-draft-n-max 0 --engram host --cache-dir "$RESIN_GAUDI_CACHE" --port 8080
```
