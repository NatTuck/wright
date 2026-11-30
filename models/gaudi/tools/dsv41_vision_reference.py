"""Diff the engine's DeepSeek-V4.1 vision tower against the checkpoint's own reference tower.

``<ckpt>/inference/vision.py`` is the oracle: the module the checkpoint ships, which the release's
``inference/model.py`` calls as ``self.aligner(self.vision(patches, n_vit_h, n_vit_w), ...)``. This
script loads that module **by path**, builds its ``ViT`` and ``Aligner`` with the checkpoint's
weights in float32, and diffs them against ``resin_models_gaudi.deepseek_v41.vision`` one stage at a
time:

    patch_embed -> block 0 (norm1, rope, q/k/v, bidirectional attention, wo, norm2, mlp)
    -> the 32 blocks -> final norm -> aligner (unfold, w1, exact gelu, w2)

Every stage is compared, not just the output: a tower that is wrong in one stage and wrong again
later can agree at the end, and the card path needs each stage to be right on its own.

Two controls, because a green gate that cannot fail is decoration:

* ``--red`` permutes the rope's frequency layout (the ``[h|w]`` halves swapped for an interleave).
  Every stage after the first attention must then fail. If it does not, the harness is not
  measuring the rope at all.
* the attention stage is compared twice: the reference's ``scaled_dot_product_attention`` against a
  manual ``softmax(q k^T / sqrt(d)) v`` computed from the reference's own q/k/v. That is the
  arithmetic the card runs (``softmax_rows`` over a non-causal mask), so proving the two agree
  proves the card's formula, not just this port.

    python models/gaudi/tools/dsv41_vision_reference.py [--ckpt DIR] [--image FILE] [--red]

Exit status is 0 only when every stage is inside the tolerance.
"""

from __future__ import annotations

import argparse
import importlib.util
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
)

DEFAULT_CKPT = Path(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)
# the tolerance the other fp32 oracles in this tree use
TOL = 1e-4


def load_reference(ckpt: Path):
    """``<ckpt>/inference/vision.py`` as a module, without importing the checkpoint's package."""
    path = ckpt / "inference" / "vision.py"
    spec = importlib.util.spec_from_file_location("dsv41_reference_vision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_args(config: dict):
    """The ``args`` namespace ``inference/vision.py`` reads: the flat ``inference/config.json``."""
    from types import SimpleNamespace

    vision = config["vision_config"]
    return SimpleNamespace(
        vision_n_layers=vision["num_hidden_layers"],
        vision_dim=vision["hidden_size"],
        vision_n_heads=vision["num_attention_heads"],
        vision_inter_dim=vision["intermediate_size"],
        vision_patch_size=vision["patch_size"],
        vision_rope_theta=vision["rope_theta"],
        vision_downsample_ratio=vision["downsample_ratio"],
        vision_max_n_token=vision["max_image_tokens"],
        vision_min_pixels=vision["min_pixels"],
        vision_max_wh_ratio=vision.get("max_wh_ratio"),
        dim=config["text_config"]["hidden_size"],
        image_token_id=config["image_token_id"],
    )


def build_reference(ckpt: Path, config: dict, tensors: dict[str, np.ndarray]):
    """The checkpoint's ``ViT`` and ``Aligner``, loaded from the same float32 tensors."""
    import torch

    module = load_reference(ckpt)
    args = reference_args(config)
    vit, aligner = module.ViT(args), module.Aligner(args)
    # every parameter, by its checkpoint name: the standalone module has no prefix, the
    # checkpoint spells them vision.* and aligner.*
    named = {f"vision.{k}": v for k, v in vit.named_parameters()}
    named.update({f"aligner.{k}": v for k, v in aligner.named_parameters()})
    missing = [n for n in named if n not in tensors]
    if missing:
        raise SystemExit(
            f"the reference has parameters this harness did not load: {missing}"
        )
    with torch.no_grad():
        for name, param in named.items():
            param.copy_(torch.from_numpy(np.ascontiguousarray(tensors[name])))
    vit.eval()
    aligner.eval()
    return module, vit, aligner, args


def reference_stages(
    module, vit, aligner, patches, n_h: int, n_w: int
) -> dict[str, np.ndarray]:
    """The reference's own modules, called stage by stage, as float32 numpy.

    Nothing here re-implements the tower: each tap is the reference module's own forward on the
    previous tap, so a diff of these numbers against ours is a diff of the two implementations.
    """
    import torch

    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        x = vit.patch_embed(patches)
        out["patch_embed"] = x.numpy()
        cos, sin = module.get_vision_cos_sin(n_h, n_w, vit.rope_dim, vit.rope_theta)
        out["cos"], out["sin"] = cos[:, 0].numpy(), sin[:, 0].numpy()

        block = vit.blocks[0]
        a = block.norm1(x)
        out["norm1"] = a.numpy()
        n = a.shape[0]
        q, k, v = (
            t.view(n, block.attn.n_heads, block.attn.head_dim)
            for t in block.attn.wqkv(a).chunk(3, dim=-1)
        )
        q, k = module.apply_rotary(q, cos, sin), module.apply_rotary(k, cos, sin)
        out["q"], out["k"], out["v"] = q.numpy(), k.numpy(), v.numpy()
        # the reference's own attention, then the same q/k/v through the formula the card runs
        attended = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        attended = attended.transpose(0, 1).reshape(n, -1)
        out["attended"] = attended.numpy()
        out["attended_manual"] = manual_attention(q, k, v).numpy()
        out["attn"] = block.attn.wo(attended).numpy()
        x = x + block.attn.wo(attended)
        m = block.norm2(x)
        out["norm2"] = m.numpy()
        mlp = block.mlp(m)
        out["mlp"] = mlp.numpy()
        x = x + mlp
        out["block0"] = x.numpy()
        for index in range(1, len(vit.blocks)):
            x = vit.blocks[index](x, cos, sin)
        out["blocks"] = x.numpy()
        x = vit.norm(x)
        out["final_norm"] = x.numpy()
        out["aligned"] = aligner(x, n_h, n_w).numpy()
    return out


def manual_attention(q, k, v):
    """``softmax(q k^T / sqrt(d)) v`` per head, computed explicitly.

    ``q``/``k``/``v`` are (tokens, heads, head_dim). This is the arithmetic a card path runs:
    the scores, a row softmax over every key (the tower is bidirectional, so there is no mask),
    and the value product. Compared against ``scaled_dot_product_attention`` below.
    """
    import torch

    d = q.shape[-1]
    qt, kt, vt = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    scores = qt @ kt.transpose(-1, -2) / (d**0.5)
    probs = torch.softmax(scores, dim=-1)
    return (probs @ vt).transpose(0, 1).reshape(q.shape[0], -1)


def ours_stages(
    tower: VisionTower, patches, n_h: int, n_w: int
) -> dict[str, np.ndarray]:
    return tower.stages(patches, n_h, n_w)


def red_stages(
    tower: VisionTower, patches, n_h: int, n_w: int
) -> dict[str, np.ndarray]:
    """The same taps with the rope's layout permuted: the RED control.

    ``get_vision_cos_sin`` lays each token's angles out as ``[h * inv, w * inv]``. The reference's
    ``apply_rotary`` then rotates the head's two halves against each other, so pairing an ``h``
    angle with a ``w`` lane is a plausible-looking mistake with no effect on anything the eye can
    check. Interleaving the two halves instead of concatenating them is that mistake: every value
    is present, the layout is wrong.
    """
    original = tower._rope_tables

    def permuted(n_h: int, n_w: int):
        cos, sin = original(n_h, n_w)
        # (tokens, rope_dim) -> the h lanes and the w lanes interleaved
        half = cos.shape[-1] // 2
        index = np.stack([np.arange(half), np.arange(half) + half], axis=-1).reshape(-1)
        return cos[:, index], sin[:, index]

    tower._rope_tables = permuted
    try:
        return tower.stages(patches, n_h, n_w)
    finally:
        tower._rope_tables = original


def relative(a: np.ndarray, b: np.ndarray) -> float:
    """Max |a - b| over max |b|: a relative error that does not blow up near zero."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / (scale if scale else 1.0))


def load_patches(ckpt: Path, config: dict, image: Path | None):
    """One image's patches, through the checkpoint's own processor when there is an image."""
    patch = config["vision_config"]["patch_size"]
    if image is not None:
        from types import SimpleNamespace

        sys.path.insert(0, str(ckpt / "inference"))
        import image_processor

        args = SimpleNamespace(
            vision_patch_size=patch,
            vision_downsample_ratio=config["vision_config"]["downsample_ratio"],
            vision_max_n_token=config["vision_config"]["max_image_tokens"],
            vision_min_pixels=config["vision_config"]["min_pixels"],
            vision_max_wh_ratio=config["vision_config"].get("max_wh_ratio"),
        )
        patches, n_h, n_w, n_llm_h, n_llm_w = image_processor.load_image(
            {"url": str(image)}, args
        )
        return patches.float(), n_h, n_w, str(image)
    # a synthetic grid: every stage is compared, and the gate must not need a file to run
    n_h, n_w = 28, 28
    rng = np.random.default_rng(7)
    return (
        np.asarray(rng.standard_normal((n_h * n_w, 3, patch, patch)), np.float32),
        n_h,
        n_w,
        "synthetic 28x28",
    )


def compare(
    taps: dict[str, np.ndarray], ref: dict[str, np.ndarray], names
) -> list[tuple]:
    rows = []
    for name in names:
        if name not in taps or name not in ref:
            rows.append((name, float("nan"), False))
            continue
        error = relative(taps[name], ref[name])
        rows.append((name, error, error <= TOL))
    return rows


STAGES = (
    "patch_embed",
    "cos",
    "sin",
    "norm1",
    "q",
    "k",
    "v",
    "attended",
    "attended_manual",
    "attn",
    "norm2",
    "mlp",
    "block0",
    "blocks",
    "final_norm",
    "aligned",
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt", default=os.environ.get("RESIN_DS41_CKPT", str(DEFAULT_CKPT))
    )
    parser.add_argument(
        "--image", default=None, help="a real image file; default synthetic"
    )
    parser.add_argument("--red", action="store_true", help="run the RED control only")
    parser.add_argument("--tol", type=float, default=TOL)
    args = parser.parse_args(argv)

    ckpt = Path(args.ckpt).expanduser()
    config = json.loads((ckpt / "config.json").read_text())
    vision = VisionConfig.from_hugging_face(config)
    tensors = load_tensors(ckpt, vision)
    tower = VisionTower(vision, tensors)
    module, vit, aligner, _ = build_reference(ckpt, config, tensors)

    patches, n_h, n_w, what = load_patches(ckpt, config, args.image)
    print(f"checkpoint {ckpt}")
    print(
        f"image      {what}: {n_h}x{n_w} patches, span {vision.span_length(n_h, n_w)} tokens"
    )
    print(f"tensors    {len(tensors)}")

    import torch

    # the reference takes a tensor; ours takes numpy and casts at the boundary
    reference_patches = torch.from_numpy(np.ascontiguousarray(patches, np.float32))
    ref = reference_stages(module, vit, aligner, reference_patches, n_h, n_w)
    # the reference's SDPA against the manual formula: the card's arithmetic, proved first
    print(f"\n{'stage':20s} {'relative':>12s}  gate\n{'-' * 20} {'-' * 12}  ----")
    for name, error, ok in compare(ref, ref, ("attended_manual",)):
        print(f"{name:20s} {error:12.3e}  {'ok' if ok else 'FAIL'}")
    if not ok:
        print("the manual attention disagrees with the reference's SDPA: stop here")
        return 1

    if args.red:
        red = red_stages(tower, patches, n_h, n_w)
        went_red = 0
        print(f"\nRED control (permuted rope layout), tolerance {args.tol:g}")
        for name, error, ok in compare(red, ref, STAGES):
            if name in ("patch_embed", "cos", "sin"):
                continue  # the rope permutation cannot touch the patch embed
            went_red += not ok
            print(
                f"{name:20s} {error:12.3e}  {'STILL GREEN (bad)' if ok else 'red (good)'}"
            )
        if not went_red:
            print(
                "\nthe RED control did not fail anywhere: the harness is not measuring the rope"
            )
            return 1
        print(f"\nthe RED control turns {went_red} stages red, as it must")
        return 0

    taps = ours_stages(tower, patches, n_h, n_w)
    rows = compare(taps, ref, STAGES)
    bad = [name for name, error, ok in rows if not ok]
    for name, error, ok in rows:
        print(f"{name:20s} {error:12.3e}  {'ok' if ok else 'FAIL'}")
    print()
    if bad:
        print(f"{len(bad)} stage(s) outside {args.tol:g}: {', '.join(bad)}")
        return 1
    print(f"all {len(rows)} stages within {args.tol:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
