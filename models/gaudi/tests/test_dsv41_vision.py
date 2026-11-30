"""The DeepSeek-V4.1 vision tower's gates: the port against the checkpoint's own reference.

``tools/dsv41_vision_reference.py`` is the harness; these tests are the gate. They need the
checkpoint (``RESIN_DS41_CKPT``, or the default cache path) and torch on the CPU, and nothing on
the card: the tower is compared to ``inference/vision.py``, which is what the release ships.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41.vision import (
    VisionConfig,
    VisionTower,
    aligner_windows,
    load_tensors,
    tensor_names,
    vision_cos_sin,
)

DEFAULT_CKPT = Path(
    "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/"
    "snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170"
)
CHECKPOINT = Path(os.environ.get("RESIN_DS41_CKPT", str(DEFAULT_CKPT))).expanduser()

needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT / "config.json").exists(),
    reason="requires the DeepSeek-V4.1-Flash-1017 checkpoint (RESIN_DS41_CKPT)",
)
needs_torch = pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None, reason="requires torch"
)

TOL = 1e-4


def config() -> VisionConfig:
    return VisionConfig.from_hugging_face(
        json.loads((CHECKPOINT / "config.json").read_text())
    )


def tiny() -> VisionConfig:
    """A tower small enough to run in a test, with the reference's real geometry rules."""
    return VisionConfig(
        depth=2,
        hidden=32,
        heads=4,
        intermediate=64,
        patch=4,
        downsample=3,
        max_image_tokens=64,
        out_hidden=48,
    )


# --------------------------------------------------------------------------- geometry
def test_the_token_span_matches_the_release_processor() -> None:
    """``span_length``/``span_types`` against the checkpoint's ``image_processor`` functions."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dsv41_image_processor", CHECKPOINT / "inference" / "image_processor.py"
    )
    processor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(processor)
    c = config()
    for n_vit_h, n_vit_w in ((28, 28), (27, 27), (14, 42), (1, 1), (100, 31)):
        n_h, n_w = (
            n_vit_h // 3 + (1 if n_vit_h % 3 else 0),
            n_vit_w // 3 + (1 if n_vit_w % 3 else 0),
        )
        assert c.token_grid(n_vit_h, n_vit_w) == (n_h, n_w)
        assert c.span_length(n_vit_h, n_vit_w) == processor.num_image_tokens(n_h, n_w)
        assert np.array_equal(
            c.span_types(n_vit_h, n_vit_w),
            processor.image_token_types(n_h, n_w).numpy(),
        ), (n_vit_h, n_vit_w)


def test_the_aligner_gather_is_unfolds_order() -> None:
    """The window map against torch's ``unfold``: the layout the card kernel must reproduce."""
    torch = pytest.importorskip("torch")
    for n_h, n_w in ((6, 6), (7, 5), (4, 4)):
        r = 3
        channels = 2
        source, rows = aligner_windows(n_h, n_w, r)
        # the reference's own ops on a (channels, n_h, n_w) feature grid, with a value per
        # (channel, patch) that no permutation can fake
        grid = torch.arange(channels * n_h * n_w, dtype=torch.float64).reshape(
            channels, n_h, n_w
        )
        padded = torch.nn.functional.pad(grid, (0, -n_w % r, 0, -n_h % r))
        windows = (
            torch.nn.functional.unfold(padded[None], r, stride=r)
            .squeeze(0)
            .transpose(0, 1)
        )
        assert windows.shape == (rows.size, channels * r * r)
        flat = grid.numpy().reshape(channels, -1)
        gathered = np.zeros((rows.size, channels * r * r), np.float64)
        for c in range(channels):
            gathered[:, c * r * r : (c + 1) * r * r] = np.where(
                source >= 0, flat[c][np.maximum(source, 0)], 0.0
            )
        assert np.array_equal(gathered, windows.numpy()), (n_h, n_w)


def test_the_numpy_rope_table_is_the_same_angles_and_not_the_same_cosines() -> None:
    """The numpy twin's angles equal torch's; its cosines do not, and the gap is 1.5e-4.

    Measured, not assumed: on the 34x45 grid the two tables part by 1.5e-4 on a handful of
    lanes, and that reaches 2.1e-4 on the aligner's output - twice the gate. It is why a card
    path uploads a table built the reference's way instead of rebuilding it in numpy, and why
    this test asserts the *angles* rather than the cosines.
    """
    torch = pytest.importorskip("torch")
    worst = 0.0
    for n_h, n_w in ((7, 5), (1, 1), (28, 28), (34, 45)):
        ncos, _ = vision_cos_sin(np, n_h, n_w, 32, 10_000.0)
        tcos, _ = vision_cos_sin(torch, n_h, n_w, 32, 10_000.0)
        assert ncos.dtype == np.float32
        assert ncos.shape == tuple(tcos.shape)
        # the angles are identical, so the tables are the same table
        inv = 1.0 / (10_000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
        index = np.arange(n_h * n_w)
        angles = np.concatenate(
            [
                (index // n_w).astype(np.float32)[:, None] * inv,
                (index % n_w).astype(np.float32)[:, None] * inv,
            ],
            -1,
        )
        assert np.array_equal(ncos, np.cos(angles))
        worst = max(worst, float(np.abs(ncos - tcos.numpy()).max()))
    # the divergence is real and bounded; a card path must not rebuild the table in numpy
    assert worst <= 2e-4


def test_the_rope_table_is_axial_and_half_split() -> None:
    """A token's angles are ``[h * inv | w * inv]``: the layout the card's lane permutation assumes."""
    cos, _ = vision_cos_sin(np, 3, 4, 32, 10_000.0)
    inv = 1.0 / (10_000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
    token = 1 * 4 + 2  # patch (1, 2)
    expected = np.concatenate([np.float32(1.0) * inv, np.float32(2.0) * inv])
    assert np.allclose(cos[token], np.cos(expected), atol=0, rtol=0)


# --------------------------------------------------------------------------- weights
@needs_checkpoint
def test_the_checkpoint_has_every_tensor_the_tower_needs() -> None:
    c = config()
    tensors = load_tensors(CHECKPOINT, c)
    assert len(tensors) == len(tensor_names(c)) == 8 * c.depth + 10
    for name, value in tensors.items():
        assert value.dtype == np.float32, name
    assert tensors["aligner.w1.weight"].shape == (c.out_hidden, c.aligner_input)
    assert tensors["vision.patch_embed.proj.weight"].shape == (
        c.hidden,
        c.patch_features,
    )
    assert tensors["vision.blocks.0.mlp.w1.weight"].shape == (
        2 * c.intermediate,
        c.hidden,
    )


def test_a_missing_tensor_is_reported_not_zero_filled(tmp_path) -> None:
    """A checkpoint without the tower's tensors fails loudly, and names them."""
    with pytest.raises(ValueError, match="missing"):
        load_tensors(tmp_path, tiny())


# --------------------------------------------------------------------------- the gate
@needs_checkpoint
@needs_torch
def test_the_tower_matches_the_reference_stage_by_stage() -> None:
    """Every stage inside 1e-4 relative, on a grid that is not a multiple of 3.

    ``28x28`` pads to ``30x30`` for the aligner, so the padding rule is exercised, and it is not
    a square multiple of the downsample ratio.
    """
    import torch
    from tools.dsv41_vision_reference import (  # noqa: PLC0415
        STAGES,
        build_reference,
        compare,
        load_patches,
        ours_stages,
        reference_stages,
    )

    c = config()
    tensors = load_tensors(CHECKPOINT, c)
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, tensors)
    raw = json.loads((CHECKPOINT / "config.json").read_text())
    module, vit, aligner, _ = build_reference(CHECKPOINT, raw, tensors)
    patches, n_h, n_w, _ = load_patches(CHECKPOINT, raw, None)
    ref = reference_stages(module, vit, aligner, torch.from_numpy(patches), n_h, n_w)
    rows = compare(ours_stages(tower, patches, n_h, n_w), ref, STAGES)
    bad = [(name, error) for name, error, ok in rows if not ok]
    assert not bad, f"stages outside {TOL:g}: {bad}"


@needs_checkpoint
@needs_torch
def test_the_red_control_fails() -> None:
    """A permuted rope layout must break the attention: otherwise the gate is decoration."""
    import torch
    from tools.dsv41_vision_reference import (  # noqa: PLC0415
        build_reference,
        compare,
        load_patches,
        red_stages,
        reference_stages,
    )

    c = config()
    tensors = load_tensors(CHECKPOINT, c)
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, tensors)
    raw = json.loads((CHECKPOINT / "config.json").read_text())
    module, vit, aligner, _ = build_reference(CHECKPOINT, raw, tensors)
    patches, n_h, n_w, _ = load_patches(CHECKPOINT, raw, None)
    ref = reference_stages(module, vit, aligner, torch.from_numpy(patches), n_h, n_w)
    red = red_stages(tower, patches, n_h, n_w)
    assert compare(red, ref, ("q",))[0][2] is False, (
        "the rope permutation did not move q"
    )
    assert compare(red, ref, ("norm1",))[0][2] is True, "norm1 must not move"


# --------------------------------------------------------------------------- the span
@needs_checkpoint
@needs_torch
def test_the_span_puts_the_delimiters_where_the_reference_does() -> None:
    """``span_embeddings`` against ``merge_image_embeddings``' type layout, on a real grid."""
    c = config()
    tensors = load_tensors(CHECKPOINT, c)
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, tensors)
    n_vit_h, n_vit_w = 27, 42
    n_h, n_w = c.token_grid(n_vit_h, n_vit_w)
    rows = np.arange(n_h * n_w * c.out_hidden, dtype=np.float32).reshape(n_h * n_w, -1)
    span = tower.span_embeddings(rows, n_vit_h, n_vit_w)
    assert span.shape == (c.span_length(n_vit_h, n_vit_w), c.out_hidden)
    types = c.span_types(n_vit_h, n_vit_w)
    assert np.array_equal(span[types == 0][0], tensors["image_start"])
    assert np.array_equal(span[types == 3][0], tensors["image_end"])
    assert np.array_equal(span[types == 2][0], tensors["image_newline"])
    # the aligner rows go in in reading order, so row k lands on the k-th image slot
    assert np.array_equal(span[types == 1], rows)
    # and the delimiters are a third of the span's kinds, not aligner rows
    assert int((types == 1).sum()) == n_h * n_w


@needs_checkpoint
@needs_torch
def test_the_span_rejects_the_wrong_row_count() -> None:
    c = config()
    tensors = load_tensors(CHECKPOINT, c)
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, tensors)
    with pytest.raises(ValueError, match="aligner rows"):
        tower.span_embeddings(np.zeros((3, c.out_hidden), np.float32), 27, 27)


def test_the_tower_rejects_a_grid_that_does_not_match_the_patches() -> None:
    pytest.importorskip("torch")
    c = tiny()
    tower_tensors = {
        name: np.zeros(shape(c, name), np.float32) for name in tensor_names(c)
    }
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, tower_tensors)
    with pytest.raises(ValueError, match="patch grid"):
        tower.forward(np.zeros((6, c.patch_features), np.float32), 2, 2)


def shape(c: VisionConfig, name: str) -> tuple[int, ...]:
    """The shape of one tensor, for a synthetic tower."""
    parts = name.split(".")
    if name.startswith("vision.blocks."):
        field = ".".join(parts[3:])
        return {
            "norm1.weight": (c.hidden,),
            "norm2.weight": (c.hidden,),
            "attn.wqkv.weight": (3 * c.hidden, c.hidden),
            "attn.wqkv.bias": (3 * c.hidden,),
            "attn.wo.weight": (c.hidden, c.hidden),
            "attn.wo.bias": (c.hidden,),
            "mlp.w1.weight": (2 * c.intermediate, c.hidden),
            "mlp.w2.weight": (c.hidden, c.intermediate),
        }[field]
    return {
        "vision.patch_embed.proj.weight": (c.hidden, c.patch_features),
        "vision.patch_embed.proj.bias": (c.hidden,),
        "vision.norm.weight": (c.hidden,),
        "aligner.w1.weight": (c.out_hidden, c.aligner_input),
        "aligner.w1.bias": (c.out_hidden,),
        "aligner.w2.weight": (c.out_hidden, c.out_hidden),
        "aligner.w2.bias": (c.out_hidden,),
        "image_start": (c.out_hidden,),
        "image_end": (c.out_hidden,),
        "image_newline": (c.out_hidden,),
    }[name]


# --------------------------------------------------------------------------- the card's layout
@needs_checkpoint
def test_the_head_permutation_puts_the_checkpoint_rows_in_the_kernel_lanes() -> None:
    """``prepare_vision``'s q/k layout: real lanes from the checkpoint, padding lanes zero."""
    from resin_models_gaudi.deepseek_v41.weights import prepare_vision, reader

    c = config()
    src = reader(CHECKPOINT)
    weights = prepare_vision(src, c)
    from resin_models_gaudi.loading.convert import bf16_to_f32

    wqkv = bf16_to_f32(
        src.raw("vision.blocks.0.attn.wqkv.weight")[0]
    ).T  # (hidden, 3*hidden)
    for h in range(c.heads):
        q = weights.tensors[f"l0.q{h}"]
        assert q.shape == (c.hidden, 128)
        source = wqkv[:, h * c.head_dim : (h + 1) * c.head_dim]
        assert np.array_equal(q[:, : c.rope_dim], source[:, : c.rope_dim])
        assert np.array_equal(q[:, 64 : 64 + c.rope_dim], source[:, c.rope_dim :])
        assert not q[:, c.rope_dim : 64].any()
        assert not q[:, 64 + c.rope_dim :].any()
        # v never sees the rope, so its head slice is the checkpoint's, untouched
        lo = 2 * c.hidden + h * c.head_dim
        assert np.array_equal(
            weights.tensors[f"l0.v{h}"], wqkv[:, lo : lo + c.head_dim]
        )
    # the aligner's K axis is permuted into the gather kernel's patch-major order
    from resin_models_gaudi.deepseek_v41.vision import merge9_rows

    w1 = bf16_to_f32(src.raw("aligner.w1.weight")[0]).T
    assert np.array_equal(weights.tensors["aligner.w1"], w1[merge9_rows(c)])


def test_the_padded_rope_preserves_the_scores() -> None:
    """The property the card's lane permutation has to have: ``q . k`` is unchanged.

    ``rg_rope_vision_f32`` rotates the head's two 64-lane blocks against each other; the
    reference rotates the head's two ``rope_dim``-lane halves. If the host permutation and the
    padded angle table are right, the two produce the same scores for the same q and k - which is
    the whole reason the kernel can be reused instead of written again. A wrong lane map keeps
    every value and still breaks this: the permutation is a bijection either way.
    """
    c = tiny()
    rng = np.random.default_rng(11)
    n_h, n_w = 3, 4
    tokens = n_h * n_w
    q = rng.standard_normal((tokens, c.head_dim)).astype(np.float32)
    k = rng.standard_normal((tokens, c.head_dim)).astype(np.float32)
    cos, sin = vision_cos_sin(np, n_h, n_w, c.rope_dim, c.rope_theta)
    from resin_models_gaudi.deepseek_v41.vision import (
        apply_rotary_np,
        pad_head,
        pad_rope_tables,
        rope_swap,
    )

    reference = apply_rotary_np(q, cos, sin) @ apply_rotary_np(k, cos, sin).T
    pcos, psin = pad_rope_tables(cos, sin, c)
    assert pcos.shape == (128, tokens)
    padded = (
        rope_swap(pad_head(q.T, c), pcos, psin).T
        @ rope_swap(pad_head(k.T, c), pcos, psin).T.T
    )
    scale = np.abs(reference).max()
    assert np.abs(reference - padded).max() / scale < 1e-5


def test_the_lane_map_is_a_bijection_on_the_real_lanes() -> None:
    c = tiny()
    from resin_models_gaudi.deepseek_v41.vision import PADDED_HEAD, rope_lanes

    lanes = rope_lanes(c)
    assert lanes.shape == (PADDED_HEAD,)
    real = lanes[lanes >= 0]
    assert np.array_equal(np.sort(real), np.arange(c.head_dim))
    # the halves land in the two 64-lane blocks the kernel swaps
    assert np.array_equal(lanes[: c.rope_dim], np.arange(c.rope_dim))
    assert np.array_equal(
        lanes[64 : 64 + c.rope_dim], np.arange(c.rope_dim, c.head_dim)
    )


# --------------------------------------------------------------------------- the media path
def _tiny_tower(c: VisionConfig):
    pytest.importorskip("torch")
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tensors = {name: np.zeros(shape(c, name), np.float32) for name in tensor_names(c)}
    return VisionTower(c, tensors)


def test_prepare_image_prompt_lays_out_the_span() -> None:
    """A payload's span becomes aligner rows at the IMAGE positions and delimiters elsewhere."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.media import prepare_image_prompt

    c = tiny()
    tower = _tiny_tower(c)
    n_vit_h, n_vit_w = 6, 9  # a 2x3 aligner grid: 6 rows, 6 + 3 newlines + 2 delimiters
    n_h, n_w = c.token_grid(n_vit_h, n_vit_w)
    types = c.span_types(n_vit_h, n_vit_w).tolist()
    start = 3
    tokens = [7, 8, 9] + [c.image_token_id] * len(types) + [10, 11]
    media = SimpleNamespace(
        token_ids=tokens,
        image_token_id=c.image_token_id,
        images=[
            SimpleNamespace(
                start=start,
                patches=np.zeros((n_vit_h * n_vit_w, 3, c.patch, c.patch), np.float32),
                n_vit_h=n_vit_h,
                n_vit_w=n_vit_w,
                types=types,
            )
        ],
        digest="abc",
    )
    prompt = prepare_image_prompt(media, tower)
    assert prompt.tokens == len(tokens)
    assert prompt.span_tokens == len(types) == n_h * (n_w + 1) + 2
    assert prompt.image_tokens == n_h * n_w
    assert prompt.spans[0].first == start
    assert prompt.spans[0].count == len(types)
    assert prompt.digest == "abc"
    # the delimiters are the checkpoint's vectors, not aligner rows
    kinds = np.asarray(types)
    assert np.array_equal(
        prompt.features[kinds == 0][0], tower.params["image_start"].numpy()
    )
    assert np.array_equal(
        prompt.features[kinds == 3][0], tower.params["image_end"].numpy()
    )


def test_prepare_image_prompt_rejects_types_that_are_not_the_aligner_grid() -> None:
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.media import prepare_image_prompt

    c = tiny()
    tower = _tiny_tower(c)
    n_vit_h, n_vit_w = 6, 9
    types = c.span_types(n_vit_h, n_vit_w).tolist()
    types[1] = 2  # a newline where an image row belongs
    media = SimpleNamespace(
        token_ids=[c.image_token_id] * len(types),
        image_token_id=c.image_token_id,
        images=[
            SimpleNamespace(
                start=0,
                patches=np.zeros((n_vit_h * n_vit_w, 3, c.patch, c.patch), np.float32),
                n_vit_h=n_vit_h,
                n_vit_w=n_vit_w,
                types=types,
            )
        ],
    )
    with pytest.raises(ValueError, match="aligner grid"):
        prepare_image_prompt(media, tower)


def test_prepare_image_prompt_rejects_a_placeholder_outside_the_span() -> None:
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.media import prepare_image_prompt

    c = tiny()
    tower = _tiny_tower(c)
    n_vit_h, n_vit_w = 6, 9
    types = c.span_types(n_vit_h, n_vit_w).tolist()
    tokens = [c.image_token_id] * (
        len(types) + 1
    )  # one stray placeholder past the span
    media = SimpleNamespace(
        token_ids=tokens,
        image_token_id=c.image_token_id,
        images=[
            SimpleNamespace(
                start=0,
                patches=np.zeros((n_vit_h * n_vit_w, 3, c.patch, c.patch), np.float32),
                n_vit_h=n_vit_h,
                n_vit_w=n_vit_w,
                types=types,
            )
        ],
    )
    with pytest.raises(ValueError, match="disagree"):
        prepare_image_prompt(media, tower)


@needs_checkpoint
@needs_torch
def test_a_real_payload_from_the_rust_side() -> None:
    """The recipe's own ``DeepSeekV41Media``, through the tower: the integration that matters.

    The payload class validates its own patches and types, so this runs the same path a served
    request would, minus the injection the executor cannot do yet.
    """
    from resin._resin import DeepSeekV41Image, DeepSeekV41Media
    from resin_models_gaudi.deepseek_v41.media import prepare_image_prompt

    c = config()
    n_vit_h, n_vit_w = 6, 6
    types = c.span_types(n_vit_h, n_vit_w).tolist()
    rng = np.random.default_rng(3)
    patches = rng.standard_normal((n_vit_h * n_vit_w, 3, c.patch, c.patch)).astype(
        np.float32
    )
    start = 2
    tokens = [11, 12] + [c.image_token_id] * len(types) + [13]
    image = DeepSeekV41Image(
        start=start, patches=patches, n_vit_h=n_vit_h, n_vit_w=n_vit_w, types=types
    )
    media = DeepSeekV41Media(
        token_ids=tokens, images=[image], image_token_id=c.image_token_id
    )
    from resin_models_gaudi.deepseek_v41.vision import VisionTower

    tower = VisionTower(c, load_tensors(CHECKPOINT, c))
    prompt = prepare_image_prompt(media, tower)
    assert prompt.tokens == len(tokens)
    assert prompt.spans[0].first == start
    assert prompt.span_tokens == len(types)
    assert prompt.features.shape == (len(types), c.out_hidden)
    assert prompt.features.dtype == np.float32
    # the rows really are the tower's output at the image positions
    rows = tower.forward(patches, n_vit_h, n_vit_w)
    kinds = np.asarray(types)
    assert np.array_equal(prompt.features[kinds == 1], rows)


def test_the_device_tower_is_refused_with_the_reason() -> None:
    """``RESIN_GAUDI_VISION=device`` fails loudly, and says what is missing."""
    from resin_models_gaudi.deepseek_v41 import media

    c = tiny()
    # the switch is read per call, so the test can move it
    import os

    previous = os.environ.get(media.VISION_SWITCH)
    os.environ[media.VISION_SWITCH] = "device"
    try:
        with pytest.raises(NotImplementedError, match="no card path"):
            media.tower_from_checkpoint(CHECKPOINT, c)
        with pytest.raises(ValueError, match="expected 'cpu'"):
            os.environ[media.VISION_SWITCH] = "quantum"
            media.tower_from_checkpoint(CHECKPOINT, c)
    finally:
        if previous is None:
            os.environ.pop(media.VISION_SWITCH, None)
        else:
            os.environ[media.VISION_SWITCH] = previous


@needs_checkpoint
@needs_torch
def test_the_tanh_gelu_is_close_enough_for_the_aligner() -> None:
    """Measured: the tanh-approximation gelu costs 3.1e-5 through ``w2``, so the kernel we have is enough.

    The reference's aligner calls ``F.gelu`` (exact, erf) and ``rg_gelu_tanh_f32`` is the tanh
    approximation, which is a fixed function's error and does not depend on the input's
    distribution: at the aligner's own scale the gelu stage differs by 4.74e-4 and the features by
    3.1e-5 relative - a third of a 1e-4 budget, and 30x under it. So the card path does **not**
    need a second gelu kernel; the 3x3 channel-major gather is the only new kernel it needs. A
    stricter tolerance than ~1e-4 would change that answer, which is why the number is pinned here
    rather than remembered.
    """
    import torch
    import torch.nn.functional as F

    c = config()
    tower = VisionTower(c, load_tensors(CHECKPOINT, c))
    w1 = tower.params["aligner.w1.weight"]
    b1 = tower.params["aligner.w1.bias"]
    w2 = tower.params["aligner.w2.weight"]
    b2 = tower.params["aligner.w2.bias"]
    rng = np.random.default_rng(5)
    worst = 0.0
    for n_h, n_w in ((28, 28), (34, 45)):
        x = torch.from_numpy(
            rng.standard_normal((n_h * n_w, c.hidden)).astype(np.float32) * 3.0
        )
        grid = x.view(n_h, n_w, -1).permute(2, 0, 1)
        r = c.downsample
        grid = F.pad(grid, (0, -n_w % r, 0, -n_h % r))
        windows = F.unfold(grid.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        pre = F.linear(windows, w1, b1)
        exact = F.linear(F.gelu(pre), w2, b2)
        tanh = F.linear(F.gelu(pre, approximate="tanh"), w2, b2)
        error = float((exact - tanh).abs().max()) / float(exact.abs().max())
        worst = max(worst, error)
    assert worst < 1e-4, (
        f"the tanh gelu costs {worst:.2e} through w2: a new kernel is needed"
    )
