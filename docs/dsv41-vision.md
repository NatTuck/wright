# DeepSeek-V4.1-Flash vision: the tower, and what is still missing

Status: **the tower is ported and gated on the CPU; the serving path is not wired.** The
DeepSeek presets keep `media=False`. This note says exactly what is done, what is measured, and
what a card path still needs - in that order, because the second is the only thing a reviewer can
check without a card.

The design record this implements is `notes/dsv41+vision.md`; where the two disagree, this file is
the measurement and that one is the plan.

## What landed

| file | what it is |
|---|---|
| `resin_models_gaudi/deepseek_v41/vision.py` | the tower as a torch CPU oracle: `PatchEmbed`, 32 blocks (RMSNorm -> attention with axial 2D rope on q and k -> `wo` -> RMSNorm -> MLP with `silu(gate) * up`), final RMSNorm, and the 3x3 aligner. Plus the numpy layout helpers a card path needs (`vision_cos_sin`, `aligner_windows`, `rope_lanes`, `pad_heads`, `pad_rope_tables`, `rope_swap`) and `span_embeddings` for the prompt span. |
| `resin_models_gaudi/deepseek_v41/media.py` | `prepare_image_prompt`: the recipe's `DeepSeekV41Media` -> the prompt span (aligner rows at the `IMAGE` positions, the checkpoint's learned delimiters elsewhere), with the span/bookkeeping checks. |
| `resin_models_gaudi/deepseek_v41/weights.py` | `prepare_vision`: the tower's 391 device-ready tensors (f32, feature-major, q/k in the rope kernel's lane order, one projection per GEMM). |
| `tools/dsv41_vision_reference.py` | the gate: the checkpoint's own `inference/vision.py` loaded by path, diffed stage by stage, with a RED control. |
| `tools/dsv41_vision_accuracy_cases.py` | 12 images chosen to exercise every branch of the release's processor, each diffed stage by stage. |
| `tests/test_dsv41_vision.py` | 19 tests: the gate, the RED control, the span layout, the lane permutation and the payload integration. |

## The gate, and its numbers

`python models/gaudi/tools/dsv41_vision_reference.py --image IMG` builds the reference `ViT` and
`Aligner` from the checkpoint's own module and its weights in float32, and diffs 16 stages: patch
embed, the rope table, block 0's norm1 / q / k / v / attended / attn / norm2 / mlp, block 0 in
full, all 32 blocks, the final norm, and the aligner's output.

Measured on this branch (float32 both sides, `--tol 1e-4`):

| image | patch grid | span | worst stage |
|---|---|---|---|
| synthetic 28x28 | 28x28 | 112 | `0.000e+00` (bit-exact) |
| `small.png` 240x180 (upscaled: below `min_pixels`) | 34x45 | 652 | `0.000e+00` |
| `wide.png` 2048x512 (652 tokens, just under `max_image_tokens`) | 37x147 | 652 | `0.000e+00` |

Bit-exact, not merely inside the tolerance, because the oracle calls the same torch ops the
reference calls - including `F.linear`, which matters (see the second measurement below). The
attention stage is compared twice: the reference's `scaled_dot_product_attention` against a manual
`softmax(q k^T / sqrt(d)) v` from the reference's own q/k/v, which is the arithmetic a card path
runs. They agree to `0.000e+00` too, so the bidirectional formula is proved, not assumed.

**The RED control.** `--red` permutes the rope's frequency layout (interleaving the `h` and `w`
halves instead of concatenating them) and requires the gate to fail: it turns 12 of 13 comparable
stages red, up to `1.9` relative on q, while `norm1` and `v` - which never see the rope - stay
green. A gate that cannot fail is decoration; this one demonstrably fails.

## Two measurements that changed the design

**1. `torch.cos` is not one function.** Two tensors holding *identical* float32 angles get
different cosines depending on how they were built: `stack([hpos, wpos]).reshape(-1,2,1) * inv`
(the reference's construction) and `cat([rows[:,None]*inv, cols[:,None]*inv])` (the obvious one)
part by up to `1.5e-4` on a 34x45 grid, on a handful of the 48 960 lanes. `np.cos` agrees with the
second. That reaches `2.1e-4` on the aligner's output - twice the gate - so it is not a rounding
detail.

Consequence for the card path: **upload the rope table the reference's construction makes**; do
not rebuild it in numpy. The table is 128 x 1024 float32 per image (512 KiB), so uploading it costs
nothing and removes the question. `test_the_numpy_rope_table_is_the_same_angles_and_not_the_same_cosines`
pins the measurement so nobody re-derives it as "they should be equal".

**2. `x @ w.t() + b` is not `F.linear`.** On the 37x147 grid the two differ by about `1e-7` an
element, which through 32 residual blocks of bidirectional attention over 5 439 patches grows to
`4.3e-4` - above the gate, and reading exactly like a porting bug. The oracle therefore calls
`F.linear`, like the reference. A card path has its own summation order and must be gated against
the oracle with a tolerance that accounts for it; that tolerance has not been measured, because it
needs a card.

## The span, and the three tensors everybody misses

`inference/model.py`'s `merge_image_embeddings` fills an image's span like this:

```
[IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]
```

Every position carries `image_token_id` (129 264). Only the `IMAGE` positions take aligner rows;
the other three take the checkpoint's **learned** `image_start`, `image_end` and `image_newline`
vectors - three 5 120-wide tensors at the top level of the checkpoint, not under `vision.`. So the
image path needs **266** tensors (259 `vision.*`, 4 `aligner.*`, 3 delimiters), not 262, and a
tower that fills the whole span with aligner rows is wrong at `2 * n_h + 1` positions of every
image.

Also from `inference/model.py`, and both are constraints on a serving path rather than on this
module:

* the image span must be prefilled in **one chunk** (`assert start_pos == 0`);
* image tokens take **no part in the Engram n-gram hash** (`engram_mask = ~image_mask`).

## The card path: what is built, and its numbers

`vision_graph.py` builds the tower as one Synapse graph and `vision_device.py` runs it, with the
same `forward` contract as the oracle. `tools/dsv41_vision_device.py` diffs the card against the
oracle stage by stage; the "floor" column is what the numpy-vs-torch rope table alone costs, so
the kernels are not blamed for it.

| stage | shape | card vs oracle | table floor |
|---|---|---|---|
| embed | (1024, 36) | 5.7e-07 | 0.0 |
| norm1 | (1024, 36) | 7.3e-07 | 0.0 |
| q0 | (128, 36) | 5.1e-07 | 6.8e-08 |
| k0 | (128, 36) | 4.3e-07 | 7.2e-08 |
| scores | (36, 36) | 9.8e-07 | 1.1e-07 |
| o0 | (64, 36) | 9.4e-07 | 1.4e-07 |
| attn | (1024, 36) | 6.7e-07 | 2.0e-07 |
| full (32 blocks + aligner), 6x6 grid | (5120, 4) | **9.2e-08** | 5.6e-08 |
| full, a real 240x180 image (34x45 patches, 194-token span) | (5120, 180) | **1.8e-05** | 1.8e-06 |

Three kernels were added, all compiled by `tpc-clang` and all exercised on the card:

* `merge9.c` — the aligner's 3x3 gather. **It cannot write the reference's order**: `F.unfold`
  puts the window inside the channel (`c*9 + j`), whose destination rows are 9 apart, and a
  64-lane `st_tnsr` writes 64 consecutive elements. So it writes patch-major (`j*C + c`, rows
  contiguous and 64-aligned) and `prepare_vision` permutes the aligner's `w1` K axis once at load
  (`vision.merge9_rows`). Bit-exact against `F.unfold` on three grids, padding included.
* `silu_mul.c` — the ViT MLP's `silu(gate) * up`. `swiglu.c` is the decoder's and cannot be used:
  it packs bf16 in sigma order and its FP8 build takes a per-token scale, while this tower is f32.
* `softmax_rows_n.c` — softmax over the real key count. **`softmax_rows.c` is latent-buggy for any
  ragged key count** and it is a *shared* kernel, not a vision one: the reduction runs over the
  tensor's whole dim 0, a 64-lane load past the last key reads zeroes, and those phantom lanes join
  both the maximum and the denominator (28 of them for 36 keys, adding `28*exp(-max)`). That is
  invisible while the real logits are large and positive and wrong when they are not — the tower's
  36-key case showed it as a 6.8e-2 error in the probabilities. `softmax_rows.c` now carries a
  warning pointing at the new kernel.

Reused unchanged: `ml4_norm` (mode 0 **is** RMSNorm: `y = x * rsqrt(mean x^2 + eps) * w`),
`rope_vision` (with the host lane permutation), `gelu_tanh` (3.1e-5 through `w2`, measured),
`add`, `bias`, `resid_bias`.

Two host-side facts that cost a debugging round each and are worth not re-learning:

* **A device tensor declared `(d0, d1)` takes a `(d1, d0)` host array** — dim 0 is contiguous. The
  rope table was uploaded in logical order and read transposed, and it did not show up in the
  `embed` stage because `pix` is *naturally* transposed: `(patches, features)` is exactly the
  `(d1, d0)` order for a `(features, patches)` tensor. Only `q0` failing caught it. This is the
  case for the stage-by-stage gate: the output-only check would have shown a wrong image.
* **The attention scale 1/sqrt(head_dim) is folded into q on the host**, because the softmax kernel
  takes no scale and q feeds only the scores. 1/sqrt(64) is a power of two, so the multiply is
  exact; the gate divides the q stage's expectation by the same factor.
* The reference's MLP has **no bias** on either projection (`Linear(..., bias=False)`, and the
  checkpoint has no `mlp.w1.bias` tensor), unlike the attention and patch-embed projections.

## What a card path needs, precisely

`resin._resin.Ds41Executor` refuses `plan.media` (`"this runner has no vision tower; text prompts
only"`), and every DeepSeek step is built and run by that executor, with its per-step tables filled
by `resin._resin.Ds41Fill`. The host side is therefore not the hard part; four things are missing,
in dependency order:

1. **An embedding graph with a splice.** `deepseek_v41.layers.embed_graph` delegates to
   `glm5_3_flash`'s four-stream table lookup. The Qwen branch's `embed_graph(..., media=True)` and
   its `rg_splice_f32` are the pattern, and `qwen3_5/media.py`'s `image_block` documents the layout
   trap (device tensors are token-major, so the `(H, T)` tensor takes a `(T, H)` host array).
2. **A per-step host tensor the fill writes.** The Engram path's `eg_emb` table is the shape of the
   mechanism: an f32 table of `(tokens, features)` that the host fills and one upload carries. The
   features have to come from the tower, which runs before the step, so the runner needs a place to
   keep them keyed by the plan's media digest.
3. **The executor's refusal replaced, and the Engram hash masked** on image positions. This is Rust
   (`crates/resin-py/src/gaudi_ds41.rs`, `resin_gaudi::ds41`), and it cannot be exercised without a
   card.
4. **One kernel.** The aligner's gather is 3x3 and channel-major (`y[c*9 + j] = x[c, 9k + j]`),
   which is *not* `rg_merge4_f32` (`y[f + H*j]`, four patches per row), so that kernel is missing.
   The other two pieces are already here:

   * the gelu: the reference's aligner calls `F.gelu` (exact, erf) and `rg_gelu_tanh_f32` is the
     tanh approximation - but **measured, the approximation costs 3.1e-5 relative through `w2`**
     (4.74e-4 at the gelu stage itself), a third of a 1e-4 budget and 30x under it. So no second
     gelu kernel is needed at this tolerance. A gate tighter than ~1e-4 changes that answer, which
     is why the number is pinned by a test rather than remembered.
   * the rope: `rg_rope_vision_f32` is reusable as is. The host permutation in `rope_lanes` puts
     the head's two 32-lane halves into the kernel's two 64-lane blocks, and
     `test_the_padded_rope_preserves_the_scores` proves the scores are unchanged.

Until 1-3 exist, `media=True` on a DeepSeek preset would be a switch that turns a correct text
server into a broken image server, so it stays off, and `RESIN_GAUDI_VISION=device` raises with the
reason instead of quietly running the CPU tower.

## What this branch does not change

The DeepSeek text path: no file that runs a DeepSeek step is touched (`model.py`, `layers.py`,
`native.py`, `runner.py`, `cache.py`, `rope.py`, `crates/resin-py/src/gaudi_ds41.rs`, `deploy/`).
The four new modules are imported by nothing that serves a text request. `git diff --stat` against
`vision-base` is the check, and it is the whole non-regression argument: there is no shared code
whose behaviour changed.

## Running the gates

```bash
. cases/wright/env.sh
cd models/gaudi
python tools/dsv41_vision_reference.py            # 16 stages, synthetic grid
python tools/dsv41_vision_reference.py --red      # the control must fail
python tools/dsv41_vision_accuracy_cases.py       # 12 images, ~6 minutes
python -m pytest tests/test_dsv41_vision.py -q    # 19 tests
```
