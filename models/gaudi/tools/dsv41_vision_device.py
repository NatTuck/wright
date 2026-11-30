"""Diff the DeepSeek-V4.1 vision tower on the card against the CPU oracle, stage by stage.

`vision.py` is the oracle (itself gated against the checkpoint's `inference/vision.py` by
`tools/dsv41_vision_reference.py`), so this script compares the *card* against the *oracle* and
reports every stage, not just the output. A tower that is wrong in one stage and wrong again later
can agree at the end; the card path needs each stage right on its own.

Two numbers per stage, because they answer different questions:

* ``device`` - the card against the **bf16 oracle**, the reference's own dtype, both fed the same
  rope table. The reference computes in bf16 (f32 inside its norms and rope, bf16 stores
  between), so the bf16 oracle is the yardstick that measures the card's own arithmetic: its
  summation order, its kernels' approximations, nothing else.
* ``bf16 cost`` - the bf16 oracle against the f32 one: what rounding to bf16 costs even with a
  perfect card, because the reference rounds too. That is the floor of any card-vs-f32
  comparison, and it is not the kernels' fault.

    python models/gaudi/tools/dsv41_vision_device.py [--grid 6x6] [--ckpt DIR] [--image FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    VisionConfig,
    VisionTower,
    load_tensors,
    merge9_rows,
    vision_cos_sin,
)

DEFAULT_CKPT = Path(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)


# the stages whose value reaches the language model, gated on an absolute rms bound
OUTPUT_STAGES = ("norm", "aligner", "full")


def passes(stage: str, spread: float, base: float, args) -> bool:
    """Whether one stage's rms error passes, given the bf16 cost of the same stage.

    A residual-stream tap may pass on the ratio: a bf16 residual cancels, and on a big grid the
    card is as close to the bf16 reference as bf16 is to f32, so an absolute bound would fail a
    tower that is right. The stages that feed the language model may not - they take an absolute
    bound, or at worst **one** times the bf16 cost. (`--ratio 3` used to apply to them too, which
    licensed 0.39 rms at the aligner's output on a solid image.)
    """
    if stage in OUTPUT_STAGES:
        return spread <= args.tol_output or spread <= args.output_ratio * base
    return spread <= args.tol or spread <= args.ratio * base


def relative(a: np.ndarray, b: np.ndarray) -> float:
    """``max|a - b| / max|b|``: the worst element, relative to the tensor's largest."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("nan")
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale else 1.0))


def rms(a: np.ndarray, b: np.ndarray) -> float:
    """``rms(a - b) / rms(b)``: the error over the whole tensor, relative to its energy.

    Read next to `relative`, not instead of it. A residual stream in bf16 cancels: ``x + mlp``
    lands near zero on some lanes, one bf16 ulp in either operand flips the result's sign, and
    32 blocks turn that into a large ``max`` on a few lanes - for the bf16 *reference* as much as
    for the card. ``rms`` is the measure that stays the size of the bf16 rounding; ``relative``
    alone made a correct tower read as 50 % wrong."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("nan")
    energy = np.sqrt((b**2).mean())
    return float(np.sqrt(((a - b) ** 2).mean()) / (energy if energy else 1.0))


def oracle_taps(tower: VisionTower, patches, n_h: int, n_w: int, table=None):
    """The oracle's stages, optionally with a rope table supplied by the caller.

    ``table`` is (cos, sin) as (patches, rope_dim); passing the numpy-built one removes the
    torch/numpy difference from the comparison and leaves the kernels' own error.
    """
    import torch

    original = tower._rope_tables
    if table is not None:
        cos, sin = table
        tower._rope_tables = lambda n_h, n_w: (
            torch.from_numpy(cos.copy()),
            torch.from_numpy(sin.copy()),
        )
    try:
        return tower.stages(patches, n_h, n_w)
    finally:
        tower._rope_tables = original


def expected(
    taps: dict, config: VisionConfig, n_h: int, n_w: int, tower: VisionTower
) -> dict[str, np.ndarray]:
    """The oracle's taps in the *card's* layouts, so each stage compares like for like.

    The card is feature-major, and its attention is batched over the head axis: the score and
    value products are (keys, queries, heads) and (head_dim, queries, heads), which is what the
    kernels write. q, k and v are the whole fused projection in the reference's own
    (heads, head_dim) layout, transposed and compared as they are. The attention stage is the
    projection *before* the bias (the bias is a separate residual node).
    """
    patches = n_h * n_w
    heads, d = config.heads, config.head_dim
    out = {
        "embed": taps["patch_embed"].T,  # (hidden, patches)
        "norm1": taps["norm1"].T,
        "block0": taps["block0"].T,
        "blocks": taps["blocks"].T,
        "norm": taps["final_norm"].T,
        # the gather kernel writes patch-major (j*C + c); F.unfold is channel-major (c*9 + j),
        # and `merge9_rows` is the permutation between them (the aligner's w1 K axis is
        # permuted by it once at load, which is what makes the two the same product)
        "aligner": taps["unfold"].T[merge9_rows(config)],
        "full": taps["aligned"].T,  # (out_hidden, merged)
    }
    # q, k, v: every head, (patches, heads * head_dim) -> the card's (hidden, patches)
    q, k, v = taps["q"], taps["k"], taps["v"]  # (patches, heads, head_dim)
    qq = q.reshape(patches, heads * d)
    kk = k.reshape(patches, heads * d)
    vv = v.reshape(patches, heads * d)
    # the card folds the attention scale into q (1/sqrt(head_dim)); q0 is read back scaled
    scale = np.float32(np.sqrt(config.head_dim))
    out["q0"] = np.ascontiguousarray(qq.T) / scale
    out["k0"] = np.ascontiguousarray(kk.T)
    out["v0"] = np.ascontiguousarray(vv.T)
    # the scores and the value product, batched: (keys, queries, heads) read flat. q, k, v are
    # (patches, heads, head_dim), and the reference's softmax is over every key of one head
    scores = np.stack(
        [(q[:, h] @ k[:, h].T) / np.sqrt(d) for h in range(heads)], -1
    )  # (queries, keys, heads)
    scores -= scores.max(1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(1, keepdims=True)
    # (keys, queries, heads) and (head_dim, queries, heads): the batched kernels' own layouts.
    # o0 is the value product before the reference's bf16 store, so it is not rounded here
    out["scores"] = np.ascontiguousarray(probs.transpose(1, 0, 2))
    o = np.stack([probs[:, :, h] @ v[:, h, :] for h in range(heads)], -1)
    out["o0"] = np.ascontiguousarray(o.transpose(1, 0, 2))
    return out


def attention_without_bias(
    tower: VisionTower, taps: dict, config: VisionConfig
) -> np.ndarray:
    """The oracle's block-0 attention, projected and summed over heads, *before* the wo bias.

    `VisionTower` computes `wo(concat(heads))` with the bias; the card adds the bias in the
    residual node, so this strips it: the projection is linear, so the head-summed projection
    minus the bias is the card's stage exactly.
    """
    import torch

    wo = tower.params["vision.blocks.0.attn.wo.weight"]
    attended = torch.from_numpy(np.ascontiguousarray(taps["attended"])).to(wo.dtype)
    with torch.no_grad():
        proj = (attended @ wo.t()).float()  # no bias
    return np.ascontiguousarray(proj.numpy().T)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt", default=os.environ.get("RESIN_DS41_CKPT", str(DEFAULT_CKPT))
    )
    parser.add_argument("--grid", default="6x6", help="patch grid as HxW")
    parser.add_argument(
        "--image", default=None, help="a real image instead of a random grid"
    )
    parser.add_argument("--stages", default=None, help="comma-separated subset")
    # the gate is on the rms error against the bf16 oracle, and it passes if either holds:
    #   * the card is inside `--tol` of the bf16 oracle in absolute terms, or
    #   * the card is within `--ratio` of what bf16 itself costs (`bf16 cost`, the bf16 oracle
    #     against f32).
    # The second is the meaningful one on a big grid: at 74x74 on a gradient the bf16 reference
    # is 2.07e-01 from f32 and the card is 1.26e-01 from the bf16 reference - closer to it than
    # bf16 is to f32. A flat tolerance called that a failure.
    parser.add_argument("--tol", type=float, default=1e-1)
    parser.add_argument(
        "--ratio",
        type=float,
        default=3.0,
        help="pass a residual-stream tap if rms <= tol, or rms <= ratio * the bf16 cost",
    )
    # the stages whose error reaches the language model: the aligner's output and the norm before
    # it. Those are gated on an **absolute** bound with no ratio clause, because the ratio clause
    # is there to forgive a cancelling residual stream, not to license 0.39 rms at the LM's input.
    parser.add_argument(
        "--tol-output",
        type=float,
        default=5e-2,
        help="the absolute rms bound for `full`, `aligner` and `norm`",
    )
    parser.add_argument(
        "--output-ratio",
        type=float,
        default=1.0,
        help="...or pass an output stage if rms <= this x the bf16 cost (1: no worse than bf16)",
    )
    args = parser.parse_args(argv)

    ckpt = Path(args.ckpt).expanduser()
    config = json.loads((ckpt / "config.json").read_text())
    vision = VisionConfig.from_hugging_face(config)
    tensors = load_tensors(ckpt, vision)
    tower = VisionTower(vision, tensors)

    if args.image:
        from types import SimpleNamespace

        sys.path.insert(0, str(ckpt / "inference"))
        import image_processor

        ip = SimpleNamespace(
            vision_patch_size=vision.patch,
            vision_downsample_ratio=vision.downsample,
            vision_max_n_token=vision.max_image_tokens,
            vision_min_pixels=config["vision_config"]["min_pixels"],
            vision_max_wh_ratio=config["vision_config"].get("max_wh_ratio"),
        )
        patches, n_h, n_w, _, _ = image_processor.load_image({"url": args.image}, ip)
        patches = patches.float().numpy()
        what = args.image
    else:
        n_h, n_w = (int(v) for v in args.grid.lower().split("x"))
        rng = np.random.default_rng(7)
        patches = np.asarray(
            rng.standard_normal((n_h * n_w, 3, vision.patch, vision.patch)), np.float32
        )
        what = f"random {n_h}x{n_w}"

    # the card
    from resin_models_gaudi.deepseek_v41.vision_device import DeviceTower

    device_tower = DeviceTower(vision, ckpt)
    cos, sin = vision_cos_sin(np, n_h, n_w, vision.rope_dim, vision.rope_theta)
    print(f"checkpoint {ckpt}")
    print(f"input      {what}: {n_h}x{n_w} patches, device {device_tower.device}")

    # two oracles, because they answer two different questions:
    #  - the bf16 tower is the reference's own dtype, so card-vs-it measures the card's own
    #    arithmetic (summation order, kernel approximations) and nothing else;
    #  - the f32 tower is what bf16 itself costs, which is the `bf16` column: the error that
    #    survives even with a perfect card, because the reference rounds too.
    bf16 = VisionTower(vision, tensors, "bfloat16")
    taps_bf16 = oracle_taps(bf16, patches, n_h, n_w, table=(cos, sin))
    want = expected(taps_bf16, vision, n_h, n_w, bf16)
    want["attn"] = attention_without_bias(bf16, taps_bf16, vision)
    taps_numpy = oracle_taps(tower, patches, n_h, n_w, table=(cos, sin))
    floor = expected(taps_numpy, vision, n_h, n_w, tower)
    floor["attn"] = attention_without_bias(tower, taps_numpy, vision)

    stages = list(device_tower.shapes(n_h, n_w))
    if args.stages:
        wanted = set(args.stages.split(","))
        stages = [s for s in stages if s in wanted]
    order = [
        "embed",
        "norm1",
        "q0",
        "k0",
        "v0",
        "scores",
        "o0",
        "attn",
        "block0",
        "blocks",
        "norm",
        "aligner",
        "full",
    ]
    # keep every stage that was asked for: an unknown name used to be dropped silently, which
    # made a run look like it had tested more than it had
    stages = [s for s in order if s in stages] + [s for s in stages if s not in order]

    if os.environ.get("RESIN_DS41_VISION_DEBUG"):
        for k, arr in want.items():
            if arr is not None:
                print(f"[want] {k}: shape {arr.shape} max|.| {np.abs(arr).max():.4e}")
    print(
        f"\n{'stage':10s} {'shape':18s} {'max':>10s} {'rms':>10s} {'bf16 cost':>12s}  gate"
    )
    print(f"{'-' * 10} {'-' * 18} {'-' * 10} {'-' * 10} {'-' * 12}  ----")
    bad = 0
    for stage in stages:
        got = device_tower.run_stage(patches, n_h, n_w, stage)
        if os.environ.get("RESIN_DS41_VISION_DEBUG"):
            print(f"[got] {stage}: shape {got.shape} max|.| {np.abs(got).max():.4e}")
            np.set_printoptions(precision=5, suppress=True, linewidth=200)
            print(f"   got  lanes 0..7 tok 0: {got[0:8, 0]}")
            print(f"   want lanes 0..7 tok 0: {want[stage][0:8, 0]}")
        error = relative(got, want[stage])
        spread = rms(got, want[stage])
        base = rms(floor[stage], want[stage])
        # The gate is on rms; the max is reported beside it because a cancelling lane can make it
        # large for a tower that is right everywhere else. A residual-stream tap may pass on the
        # ratio (it is as close to the bf16 reference as bf16 is to f32); the stages that feed the
        # language model may not - those take an absolute bound, or the ratio would license 0.39
        # rms at the aligner's output on a solid image.
        ok = passes(stage, spread, base, args)
        bad += not ok
        print(
            f"{stage:10s} {str(tuple(got.shape)):18s} {error:10.3e} {spread:10.3e} {base:12.3e}  "
            f"{'ok' if ok else 'FAIL'}"
        )
    device_tower.close()
    print(
        f"\n{len(stages) - bad}/{len(stages)} stages: residual taps within {args.tol:g} rms or "
        f"{args.ratio:g}x the bf16 cost, outputs within {args.tol_output:g} or "
        f"{args.output_ratio:g}x"
    )
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
