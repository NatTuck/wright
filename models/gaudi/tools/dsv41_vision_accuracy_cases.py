"""The DeepSeek-V4.1 vision accuracy set: our tower against the reference, case by case.

The Qwen branch's set (``tools/vision_accuracy_cases.py``) asks image questions of the served
model and compares answers. This set asks the check the answers depend on: for images chosen to
exercise every branch of the release's processor, our tower's features against the checkpoint's
own ``inference/vision.py``, stage by stage, at the same tolerance. The served answers are
measured separately (``docs/dsv41-vision.md``), and this set is what says the tower is right on an
image whose *answer* looks wrong - which is how the 1024x1024 flat red was resolved.

A case is green when every stage of ``tools/dsv41_vision_reference.py`` is inside 1e-4 relative.
That is a weaker claim than "the model answers correctly" and a much stronger one than "the shapes
match": the resize branch, the padding rule, the axial rope, the bidirectional attention and the
aligner's channel-major gather all have to be right for the last stage to land.

    python models/gaudi/tools/dsv41_vision_accuracy_cases.py [--ckpt DIR] [--quick]

``--quick`` runs the three cases the pytest gate uses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    VisionConfig,
    VisionTower,
    load_tensors,
)

DEFAULT_CKPT = Path(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)
TOL = 1e-4


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    width: int
    height: int
    # what the case is for, in the report
    why: str
    kind: str = "gradient"


def _image(case: Case):
    """A deterministic image: a gradient plus a shape, at the case's size."""
    from PIL import Image, ImageDraw

    w, h = case.width, case.height
    ramp = np.linspace(0, 255, w, dtype=np.uint8)
    rise = np.linspace(0, 255, h, dtype=np.uint8)
    pixels = np.zeros((h, w, 3), np.uint8)
    if case.kind == "solid":
        pixels[...] = np.array([200, 30, 90], np.uint8)
    elif case.kind == "flat-red":
        # the served case that answered "White": a pure red field at 1024x1024, whose patch grid
        # is 74x74 - the largest the tower sees, and larger than any case here had run
        pixels[...] = np.array([255, 0, 0], np.uint8)
    else:
        pixels[..., 0] = ramp[None, :]
        pixels[..., 1] = rise[:, None]
        pixels[..., 2] = ramp[None, :] // 2 + rise[:, None] // 2
    image = Image.fromarray(pixels)
    if case.kind not in ("solid", "flat-red"):
        draw = ImageDraw.Draw(image)
        draw.ellipse((w // 6, h // 6, w // 2, h // 2), fill=(255, 255, 0))
        draw.rectangle((w // 2, h // 2, w * 5 // 6, h * 5 // 6), fill=(0, 0, 0))
    return image


def cases() -> list[Case]:
    """Every branch of ``image_processor.plan_image_grid`` and of the aligner's padding.

    ``vision_min_pixels`` is 295 936 (544x544): below it the processor *upscales*.
    ``vision_max_image_tokens`` is 1024: above it it *shrinks* along the aspect ratio, and its
    ``solve_resize_ratio`` has two collapse branches (very tall, very wide).
    """
    return [
        Case("square-544", 544, 544, "exactly min_pixels: no resize at all"),
        Case("small-upscale", 240, 180, "below min_pixels: the upscale branch"),
        Case("tiny-upscale", 32, 32, "far below min_pixels"),
        Case("wide-shrink", 2048, 512, "above max_image_tokens: the shrink branch"),
        Case("tall-shrink", 512, 2048, "above max_image_tokens, tall"),
        Case(
            "extreme-wide", 1600, 200, "the wide collapse branch of solve_resize_ratio"
        ),
        Case("extreme-tall", 200, 1600, "the tall collapse branch"),
        Case("grid-multiple-of-3", 546, 546, "patch grid 39x39: no aligner padding"),
        Case("grid-3k-plus-1", 548, 548, "patch grid 40x40: pad to 42x42"),
        Case("grid-3k-plus-2", 550, 550, "patch grid 40x40 after rounding"),
        Case("non-square", 700, 350, "a 2:1 patch grid"),
        Case(
            "solid",
            640,
            480,
            "a flat image: every patch the same, so only the rope differs",
        ),
        Case(
            "flat-red-1024",
            1024,
            1024,
            "the served case that answered \"White\": 74x74 patches, the largest grid the tower "
            "runs, and a field whose every patch is identical",
            kind="flat-red",
        ),
        Case(
            "large-gradient-1024",
            1024,
            1024,
            "74x74 patches of real content: the large square with something in it",
        ),
    ]


def run(case: Case, ckpt: Path, tower: VisionTower, reference, config: dict) -> dict:
    """One case through the release's processor, both towers, every stage."""

    from tools.dsv41_vision_reference import STAGES, compare, reference_stages

    sys.path.insert(0, str(ckpt / "inference"))
    import image_processor

    args = reference_args(config)
    image = _image(case)
    path = Path(f"/tmp/dsv41-vision-case-{case.name}.png")
    image.save(path)
    try:
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = image_processor.load_image(
            {"url": str(path)}, args
        )
    finally:
        path.unlink(missing_ok=True)
    module, vit, aligner = reference
    ref = reference_stages(module, vit, aligner, patches.float(), n_vit_h, n_vit_w)
    ours = tower.stages(patches.float().numpy(), n_vit_h, n_vit_w)
    rows = compare(ours, ref, STAGES)
    worst = max(error for _, error, _ in rows if not np.isnan(error))
    bad = [name for name, _, ok in rows if not ok]
    return {
        "case": case.name,
        "why": case.why,
        "pixels": f"{case.width}x{case.height}",
        "vit_grid": f"{n_vit_h}x{n_vit_w}",
        "llm_grid": f"{n_llm_h}x{n_llm_w}",
        "span": int(image_processor.num_image_tokens(n_llm_h, n_llm_w)),
        "worst": worst,
        "bad": bad,
        "ok": not bad,
    }


def reference_args(config: dict):
    from tools.dsv41_vision_reference import reference_args as build

    return build(config)


def build(ckpt: Path, config: dict):
    """Our tower and the reference's, sharing one set of float32 tensors."""
    from tools.dsv41_vision_reference import build_reference

    vision = VisionConfig.from_hugging_face(config)
    tensors = load_tensors(ckpt, vision)
    module, vit, aligner, _ = build_reference(ckpt, config, tensors)
    return vision, VisionTower(vision, tensors), (module, vit, aligner)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt", default=os.environ.get("RESIN_DS41_CKPT", str(DEFAULT_CKPT))
    )
    parser.add_argument(
        "--quick", action="store_true", help="the pytest gate's three cases"
    )
    parser.add_argument("--tol", type=float, default=TOL)
    args = parser.parse_args(argv)
    ckpt = Path(args.ckpt).expanduser()
    config = json.loads((ckpt / "config.json").read_text())
    vision, tower, (module, vit, aligner) = build(ckpt, config)
    reference = (module, vit, aligner)

    chosen = cases()
    if args.quick:
        wanted = {"small-upscale", "wide-shrink", "grid-3k-plus-1"}
        chosen = [c for c in chosen if c.name in wanted]

    print(f"checkpoint {ckpt}")
    print(f"tolerance  {args.tol:g} relative, every stage\n")
    header = f"{'case':22s} {'pixels':10s} {'vit':9s} {'llm':7s} {'span':>5s} {'worst':>10s}  gate"
    print(header)
    print("-" * len(header))
    green = 0
    for case in chosen:
        row = run(case, ckpt, tower, reference, config)
        green += row["ok"]
        gate = "ok" if row["ok"] else "FAIL " + ",".join(row["bad"])
        print(
            f"{row['case']:22s} {row['pixels']:10s} {row['vit_grid']:9s} "
            f"{row['llm_grid']:7s} {row['span']:5d} {row['worst']:10.3e}  {gate}"
        )
    print(f"\n{green}/{len(chosen)} cases green at {args.tol:g}")
    return 0 if green == len(chosen) else 1


if __name__ == "__main__":
    raise SystemExit(main())
