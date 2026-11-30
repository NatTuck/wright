"""Diff the DeepSeek-V4.1 vision tower on the card against the CPU oracle, stage by stage.

`vision.py` is the oracle (itself gated against the checkpoint's `inference/vision.py` by
`tools/dsv41_vision_reference.py`), so this script compares the *card* against the *oracle* and
reports every stage, not just the output. A tower that is wrong in one stage and wrong again later
can agree at the end; the card path needs each stage right on its own.

Two numbers per stage, because they answer different questions:

* ``device`` - the card against the oracle, both fed the *same* rope table. The oracle's own table
  is built by torch; the card's by numpy (the serving path must not depend on torch), and those
  two part by up to 1.5e-4 (see `docs/dsv41-vision.md`). So the oracle is re-run with the numpy
  table for this comparison, which leaves the kernels' own error.
* ``table`` - the difference the rope table alone causes: the oracle with its torch table against
  the oracle with the numpy one. That is the floor of any card comparison, and it is not the
  kernels' fault.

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
    pad_head,
    vision_cos_sin,
)

DEFAULT_CKPT = Path(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)


def relative(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("nan")
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale else 1.0))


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
    taps: dict, config: VisionConfig, n_h: int, n_w: int
) -> dict[str, np.ndarray]:
    """The oracle's taps in the *card's* layouts, so each stage compares like for like.

    The card is feature-major with q and k in the rope kernel's 128-lane layout, and its attention
    stage is the head-summed projection *before* the bias (the bias is a separate residual node).
    """
    import torch

    patches = n_h * n_w
    out = {
        "embed": taps["patch_embed"].T,  # (hidden, patches)
        "norm1": taps["norm1"].T,
        "block0": taps["block0"].T,
        "blocks": taps["blocks"].T,
        "norm": taps["final_norm"].T,
        "aligner": taps[
            "unfold"
        ].T,  # (9*hidden, merged), F.unfold's channel-major order
        "full": taps["aligned"].T,  # (out_hidden, merged)
    }
    # q and k: head 0, in the padded lane layout the rope kernel uses
    q = taps["q"][:, 0, :]  # (patches, head_dim)
    k = taps["k"][:, 0, :]
    v = taps["v"][:, 0, :]
    # the card folds the attention scale into q (1/sqrt(head_dim)); q0 is read back scaled
    scale = np.float32(np.sqrt(config.head_dim))
    out["q0"] = pad_head(np.ascontiguousarray(q.T), config) / scale
    out["k0"] = pad_head(np.ascontiguousarray(k.T), config)
    # the scores and the value product, in the card's order: (keys, queries) and (dim, queries)
    d = config.head_dim
    qq = torch.from_numpy(q)
    kk = torch.from_numpy(k)
    vv = torch.from_numpy(v)
    probs = torch.softmax(qq @ kk.T / d**0.5, dim=-1)  # (queries, keys)
    out["scores"] = np.ascontiguousarray(probs.T.numpy())  # (keys, queries)
    out["o0"] = np.ascontiguousarray((probs @ vv).T.numpy())  # (dim, queries)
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
    attended = torch.from_numpy(
        np.ascontiguousarray(taps["attended"])
    )  # (tokens, hidden)
    with torch.no_grad():
        proj = attended @ wo.t()  # no bias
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
    parser.add_argument("--tol", type=float, default=1e-4)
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

    taps_torch = oracle_taps(tower, patches, n_h, n_w)
    taps_numpy = oracle_taps(tower, patches, n_h, n_w, table=(cos, sin))
    want = expected(taps_numpy, vision, n_h, n_w)
    want["attn"] = attention_without_bias(tower, taps_numpy, vision)
    # the floor: what the rope table alone costs
    floor = expected(taps_torch, vision, n_h, n_w)
    floor["attn"] = attention_without_bias(tower, taps_torch, vision)

    stages = list(device_tower.shapes(n_h, n_w))
    if args.stages:
        wanted = set(args.stages.split(","))
        stages = [s for s in stages if s in wanted]
    order = [
        "embed",
        "norm1",
        "q0",
        "k0",
        "scores",
        "o0",
        "attn",
        "block0",
        "blocks",
        "norm",
        "aligner",
        "full",
    ]
    stages = [s for s in order if s in stages]

    print(f"\n{'stage':10s} {'shape':18s} {'device':>10s} {'table floor':>12s}  gate")
    print(f"{'-' * 10} {'-' * 18} {'-' * 10} {'-' * 12}  ----")
    bad = 0
    for stage in stages:
        got = device_tower.run_stage(patches, n_h, n_w, stage)
        error = relative(got, want[stage])
        base = relative(floor[stage], want[stage])
        ok = error <= args.tol
        bad += not ok
        print(
            f"{stage:10s} {str(tuple(got.shape)):18s} {error:10.3e} {base:12.3e}  "
            f"{'ok' if ok else 'FAIL'}"
        )
    device_tower.close()
    print(f"\n{len(stages) - bad}/{len(stages)} stages within {args.tol:g}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
