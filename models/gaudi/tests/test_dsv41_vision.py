"""The DeepSeek-V4.1 vision tower's gates: the port against the checkpoint's own reference.

``tools/dsv41_vision_reference.py`` is the harness; these tests are the gate. They need the
checkpoint (``RESIN_DS41_CKPT``, or the default cache path) and torch on the CPU, and nothing on
the card: the tower is compared to ``inference/vision.py``, which is what the release ships.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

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
def test_the_splicing_embed_graph_is_built_with_the_buffer_width():
    """``img`` must be as wide as the model's buffer, not as wide as the step's bucket.

    A batched prefill packs every splicing row's features into one ``img`` buffer, so a row's
    block starts at ``off`` past its own chunk - up to ``rows * chunk`` columns. Declared at the
    bucket, a span whose block ended past it read outside the tensor and ``rg_splice_f32``
    silently wrote nothing for those columns: a 4-row image step then had one row whose embed was
    zeros, and the model answered "Blue" - the unspliced answer. Measured on the card at the
    serving shape (``models/gaudi/tests/test_splice_real.py``): correct while
    ``off + count <= tokens``, 184 columns untouched past it.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    model = (root / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
    assert "img_tokens=TMAX" in model, (
        "the embed_img graph must be built with the img buffer's width (TMAX), not the bucket's"
    )
    layers = (root / "models/gaudi/resin_models_gaudi/deepseek_v41/layers.py").read_text()
    assert 'lg.input("img", (H, max(tokens, img_tokens or tokens)), F32)' in layers, (
        "the splicing embed graph must declare img at max(bucket, buffer width)"
    )


def test_the_grid_guard_is_a_memory_bound_and_full_size_images_pass_it():
    """The guard is on the quadratic attention scratch, not on the grid.

    The tower's per-layer scores + softmax are `(patches, patches, heads)` f32 + bf16 = 96 bytes
    per (key, query) pair. The server has ~16.6 GiB free per card after the LM's recipes compile,
    and a 92x92 grid (a 1280x1280 image) needs 6.4 GiB, so it is served - the earlier note that
    "1280x1280 does not compile" was a budget question: on an idle card it compiles in 2.2 s.
    The checkpoint's own processor bounds a grid at 1024 LLM tokens (~93x93 patches), so this
    guard only catches a grid the processor should not have produced.
    """
    from resin_models_gaudi.deepseek_v41 import vision_device as V

    # every grid the processor can produce for a normal photo passes
    for n_h, n_w in [(54, 72), (74, 74), (92, 92), (93, 93), (108, 81)]:
        assert V.grid_scratch(n_h, n_w) <= V.MAX_GRID_BYTES, (n_h, n_w)

    # and the arithmetic is the one the graph's tensors cost
    assert V.grid_scratch(92, 92) == 8464 * 8464 * 96 == 6_877_372_416  # 6.41 GiB

    class Bare:
        _prepare = V.DeviceTower._prepare

        def __init__(self):
            self._recipes = {}
            self._scratch = {}
            self.config = object()
            # any device use here is a failure: the guard must fire first
            self.device = None

    bare = Bare()
    for n_h, n_w in [(200, 200), (150, 150)]:
        with pytest.raises(ValueError, match="attention scratch"):
            bare._prepare(n_h, n_w, "full")


def test_the_runner_refuses_a_block_that_cannot_fit_img():
    """A packed block past the buffer is refused by name, not silently spliced short."""
    from dataclasses import replace

    r, _ = _media_runner()
    # two rows whose spans pack to 2 * 1200 columns, past the fake buffer's 2048
    spans = [(2, 1200)]
    a = replace(_prompt(spans, hidden=4), digest="a")
    b = replace(_prompt(spans, hidden=4), digest="b")
    r._prepared.update({"a": a, "b": b})
    plan = SimpleNamespace(
        media=[_payload("a", spans), _payload("b", spans)],
        phase="PREFILL",
        context_lengths=[0, 0],
        token_indptr=[0, 1300, 2600],
    )
    with pytest.raises(NotImplementedError, match="packed image columns"):
        r._prepare_media(plan)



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

    tower = VisionTower(c, tensors)
    with pytest.raises(ValueError, match="aligner rows"):
        tower.span_embeddings(np.zeros((3, c.out_hidden), np.float32), 27, 27)


def test_the_tower_rejects_a_grid_that_does_not_match_the_patches() -> None:
    pytest.importorskip("torch")
    c = tiny()
    tower_tensors = {
        name: np.zeros(shape(c, name), np.float32) for name in tensor_names(c)
    }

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
def test_prepare_vision_keeps_the_reference_layout_and_scales_q() -> None:
    """``prepare_vision``: the fused projection as the checkpoint has it, the scale on q's rows.

    The card's attention is batched over the head axis, so there is no per-head slicing and no
    lane permutation to get wrong: ``wqkv`` is the checkpoint's own (out, in) transposed to (in,
    out), with 1/sqrt(head_dim) on the first ``hidden`` rows (q) because the softmax kernel
    takes no scale. The multiply is exact - 1/sqrt(64) is a power of two - and is done in float,
    never on the bf16 bit pattern, which is the bug that made one head's projection come back
    zero.
    """
    from resin_models_gaudi.deepseek_v41.weights import prepare_vision, reader
    from resin_models_gaudi.loading.convert import bf16_rne, bf16_to_f32

    c = config()
    src = reader(CHECKPOINT)
    weights = prepare_vision(src, c)
    wqkv = bf16_to_f32(
        src.raw("vision.blocks.0.attn.wqkv.weight")[0]
    ).T  # (hidden, 3*hidden)
    scale = np.float32(1.0 / np.sqrt(c.head_dim))
    want = wqkv.copy()
    want[:, : c.hidden] = bf16_to_f32(bf16_rne(wqkv[:, : c.hidden] * scale))
    assert np.array_equal(weights.tensors["l0.wqkv"], bf16_rne(want))
    # k and v are untouched
    assert np.array_equal(
        bf16_to_f32(weights.tensors["l0.wqkv"][:, c.hidden :]), wqkv[:, c.hidden :]
    )
    bqkv = bf16_to_f32(src.raw("vision.blocks.0.attn.wqkv.bias")[0])
    want_b = bqkv.copy()
    want_b[: c.hidden] = bf16_to_f32(bf16_rne(bqkv[: c.hidden] * scale))
    assert np.array_equal(bf16_to_f32(weights.tensors["l0.wqkv.bias"]), want_b)
    # wo is the checkpoint's transpose, and the bias is as it is
    wo = bf16_to_f32(src.raw("vision.blocks.0.attn.wo.weight")[0]).T
    assert np.array_equal(bf16_to_f32(weights.tensors["l0.wo"]), wo)
    assert np.array_equal(
        bf16_to_f32(weights.tensors["l0.wo.bias"]),
        bf16_to_f32(src.raw("vision.blocks.0.attn.wo.bias")[0]),
    )
    # the aligner's K axis is permuted into the gather kernel's patch-major order
    from resin_models_gaudi.deepseek_v41.vision import merge9_rows

    w1 = bf16_to_f32(src.raw("aligner.w1.weight")[0]).T
    assert np.array_equal(weights.tensors["aligner.w1"], bf16_rne(w1[merge9_rows(c)]))


def test_the_rope_of_a_whole_head_is_the_reference_rotation() -> None:
    """The property the batched rope has to have: one 64-lane head rotates as the reference does.

    ``rg_rope_heads_b16_f32`` pairs lane ``i`` with ``i ^ 32`` *inside* a head and reads one angle
    table per token, shared by every head. The reference splits the head into two 32-lane halves
    and rotates them with the same angles. Same thing iff the partner and the sign are right, and
    a wrong sign or partner keeps every value and still breaks the scores - which is what this
    checks, for every head at once.
    """
    c = tiny()
    rng = np.random.default_rng(11)
    n_h, n_w = 3, 4
    tokens = n_h * n_w
    x = rng.standard_normal((tokens, c.heads, c.head_dim)).astype(np.float32)
    cos, sin = vision_cos_sin(np, n_h, n_w, c.rope_dim, c.rope_theta)
    from resin_models_gaudi.deepseek_v41.vision import apply_rotary_np

    # the reference, per head
    reference = np.stack(
        [apply_rotary_np(x[:, h], cos, sin) for h in range(c.heads)], 1
    )
    # the card: every head's lanes in a row, the table duplicated across the two halves
    table_cos = np.concatenate([cos, cos], -1)  # (tokens, head_dim)
    table_sin = np.concatenate([sin, sin], -1)
    flat = x.transpose(1, 2, 0).reshape(c.heads * c.head_dim, tokens)  # (hidden, T)
    got = np.empty_like(flat)
    for t in range(tokens):
        for h in range(c.heads):
            head = flat[h * c.head_dim : (h + 1) * c.head_dim, t]
            other = np.concatenate([head[c.rope_dim :], head[: c.rope_dim]])
            sign = np.concatenate([-np.ones(c.rope_dim), np.ones(c.rope_dim)])
            got[h * c.head_dim : (h + 1) * c.head_dim, t] = (
                head * table_cos[t] + other * table_sin[t] * sign
            )
    got = got.reshape(c.heads, c.head_dim, tokens).transpose(2, 0, 1)
    scale = np.abs(reference).max()
    assert np.abs(reference - got).max() / scale < 1e-6


# --------------------------------------------------------------------------- the media path
def _tiny_tower(c: VisionConfig):
    pytest.importorskip("torch")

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


def test_the_tower_switch_offers_the_card_and_the_oracle(monkeypatch) -> None:
    """``RESIN_GAUDI_VISION``: the card is the default, the oracle stays reachable, junk fails.

    The card path is the one that serves and the one the device gate measured; the oracle is what
    that gate compares against, so it has to stay selectable. An unknown value fails rather than
    silently choosing one.
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import media

    c = tiny()
    source = inspect.getsource(media.tower_from_checkpoint)
    assert 'os.environ.get(VISION_SWITCH, "device")' in source
    monkeypatch.setenv(media.VISION_SWITCH, "quantum")
    with pytest.raises(ValueError, match="expected 'device' or 'cpu'"):
        media.tower_from_checkpoint(CHECKPOINT, c)
    monkeypatch.setenv(media.VISION_SWITCH, "cpu")
    assert type(media.tower_from_checkpoint(CHECKPOINT, c)).__name__ == "VisionTower"


# --------------------------------------------------------------------------- several images
def _prompt(spans, hidden=4):
    """An ImagePrompt whose features are one row per span token, numbered by span and position."""
    from resin_models_gaudi.deepseek_v41.media import ImagePrompt, ImageSpan

    pieces, built = [], []
    for s, (first, count) in enumerate(spans):
        rows = np.zeros((count, hidden), np.float32)
        rows[:, 0] = 100 * (s + 1) + np.arange(count)
        built.append(
            ImageSpan(
                first, count, 1, count, count, offset=sum(p.shape[0] for p in pieces)
            )
        )
        pieces.append(rows)
    return ImagePrompt(
        features=np.concatenate(pieces), spans=tuple(built), tokens=4096, digest="d"
    )


def test_splice_spans_packs_each_images_slice_with_its_own_offset():
    """Two images in one chunk: two rows in the table, features packed in span order.

    ``off`` is where each span's features start inside the packed block - a running sum of the
    earlier counts - and the kernel indexes ``img[:, off + t - first]``. A wrong offset puts the
    second image's features where the first's should be, and every value is still present.
    """
    from resin_models_gaudi.deepseek_v41.media import splice_spans

    prompt = _prompt([(10, 4), (30, 3)])
    piece = splice_spans(prompt, start=0, chunk=64)
    assert piece.spans == ((10, 4, 0), (30, 3, 4))
    assert piece.features.shape == (7, 4)
    # span 0's rows, then span 1's
    assert piece.features[:4, 0].tolist() == [100, 101, 102, 103]
    assert piece.features[4:, 0].tolist() == [200, 201, 202]


def test_splice_spans_rebases_on_the_chunk_and_skips_what_is_outside():
    from resin_models_gaudi.deepseek_v41.media import splice_spans

    prompt = _prompt([(10, 4), (30, 3), (200, 5)])
    piece = splice_spans(
        prompt, start=12, chunk=64
    )  # holds the tail of span 0 and all of span 1
    assert piece.spans == ((0, 2, 0), (18, 3, 2))
    # span 0's last two rows, then span 1's three
    assert piece.features[:, 0].tolist() == [102, 103, 200, 201, 202]
    # a chunk past every span is empty, not an error
    assert splice_spans(prompt, start=300, chunk=64).empty


def test_splice_spans_refuses_more_than_the_table_holds():
    from resin_models_gaudi.deepseek_v41.layers import MAX_SPANS
    from resin_models_gaudi.deepseek_v41.media import splice_spans

    spans = [(i, 1) for i in range(MAX_SPANS + 1)]
    with pytest.raises(NotImplementedError, match=f"span table holds {MAX_SPANS}"):
        splice_spans(_prompt(spans), start=0, chunk=4096)
    # exactly the table's size is fine
    assert len(splice_spans(_prompt(spans[:MAX_SPANS]), 0, 4096).spans) == MAX_SPANS


def _payload(digest, spans):
    """A stand-in for the recipe's media payload: a digest and its images' spans.

    The runner reads the Engram mask off `payload.images` - `(start, len(types))` - so the mask
    never needs the tower, and the tower runs only for a chunk that actually splices.
    """
    images = [
        SimpleNamespace(start=first, types=[1] * count, n_vit_h=1, n_vit_w=count)
        for first, count in spans
    ]
    return SimpleNamespace(digest=digest, images=images)


def _table(uploaded, r, row):
    """The span table the runner staged for plan `row` of runner `r`: the newest int32 pinned
    block (the tables), at the row's position among the step's splicing rows."""
    tables = [a for a in uploaded["pinned"] if a.dtype == np.int32][-1]
    return tables[r.executor.splice.index(row)]


def _features(uploaded):
    """The newest f32 pinned block: the step's packed features."""
    return [a for a in uploaded["pinned"] if a.dtype == np.float32][-1]


def _media_runner(hidden=4):
    """A DeepSeekV41GaudiRunner with just the fields `_prepare_media` reads, and its uploads.

    The executor stands in for `set_media_splices`: a prefill row runs as its **own pass** at step
    column 0, so each splicing row's table is in the row's own columns, keyed by plan row, and
    `splice` is the sorted list of rows that splice (`None`: no row does, the plain graph).
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import runner as R

    r = object.__new__(R.DeepSeekV41GaudiRunner)
    r._tower = object()  # already built
    r._prepared = {}
    uploaded = {}

    class Device:
        def h2d(self, address, array):
            uploaded[address] = np.array(array)

        def host_buffer(self, shape, dtype):
            # pinned memory, as the real device allocates it; the test reads what was copied in
            array = np.zeros(shape, dtype)
            uploaded.setdefault("pinned", []).append(array)
            return array

    class Executor:
        spans = None
        splice = None
        cleared = 0

        def set_media(self, spans):
            self.spans = [tuple(s) for s in spans]

        def set_media_splices(self, table_uploads, uploads):
            # table_uploads: row -> (img_span address, pinned host address, bytes)
            self.splice = sorted(table_uploads)
            self.uploads = uploads
            self.table_uploads = table_uploads

        def clear_splices(self):
            self.splice = None

        def clear_media(self):
            self.spans = None
            self.splice = None
            self.cleared += 1

    r.device = Device()
    r.executor = Executor()
    r.model = SimpleNamespace(io={"img": 1, "img_span": 2, "img_span_len": 3 * 65, "img_shape": (4, 2048)}, x=[8, 9, 10])
    return r, uploaded


def test_the_runner_masks_every_image_of_the_prompt_but_splices_the_chunks_slice():
    """`_prepare_media`: the splice is this chunk's, in the row's columns; the mask is every image.

    Two images in two prefill chunks. The second chunk's look-back reaches the first image's
    tokens through the cache, and the reference keeps them DEAD for the whole sequence - so the
    mask handed to the executor is every span of every row, with its row. With only the chunk's
    own spans the first image hashed as real tokens into the second chunk's n-grams, and the
    model answered the second image with the first's colour (measured, 3/12 right; the same two
    images in one chunk were 8/8). The upload is the other way round: only what the chunk holds.
    """
    r, uploaded = _media_runner()
    prompt = _prompt([(2, 4), (2000, 3)], hidden=4)
    payload = _payload("d", [(2, 4), (2000, 3)])
    r._prepared["d"] = prompt
    # the second chunk: [1792, 2048), holding only the second image; the row runs as its own
    # pass at step column 0, so chunk column 208 is the row's column 208
    plan = SimpleNamespace(
        media=[payload],
        phase="PREFILL",
        context_lengths=[1792],
        token_indptr=[0, 2048],
    )
    r._prepare_media(plan)
    assert r.executor.spans == [(0, 2, 4), (0, 2000, 3)]  # every image, absolute, with its row
    table = _table(uploaded, r, 0)
    assert table[0] == 1
    assert table[3:6].tolist() == [208, 3, 0]
    # the features went into the pinned block the executor uploads from
    assert _features(uploaded)[:3, 0].tolist() == [200, 201, 202]


def test_a_batched_prefill_splices_the_image_into_its_own_row():
    """A text row and an image row in one step: the image row's table is in **its own** columns.

    The review's first reproduction had row-relative columns written into a step-wide table. The
    executor runs a prefill row as its own pass at step column 0, so the contract is per row:
    each splicing row's table is in the row's columns, keyed by plan row, and the executor
    uploads it before that row's passes. The Engram mask is applied by position and both rows
    have a position 2..6, so it carries the row: row 0's tokens must not be dead.

    (The served two-image run proved a step-wide table wrong: row 1 spliced row 0's features
    into its own columns and both rows answered with one image.)
    """
    r, uploaded = _media_runner()
    prompt = _prompt([(2, 4)], hidden=4)
    payload = _payload("img", [(2, 4)])
    r._prepared["img"] = prompt
    plan = SimpleNamespace(
        media=[None, payload],
        phase="PREFILL",
        context_lengths=[0, 0],
        token_indptr=[0, 5, 215],
    )
    r._prepare_media(plan)
    assert r.executor.splice == [1]  # row 1 splices, row 0 does not
    table = _table(uploaded, r, 1)
    assert int(table[0]) == 1
    assert table[3:6].tolist() == [2, 4, 0]  # the row's own columns
    assert r.executor.spans == [(1, 2, 4)]  # the image row's, with its row
    # and the text row's same positions are not masked
    assert all(row == 1 for row, _, _ in r.executor.spans)


def test_a_chunk_past_the_image_takes_the_plain_embed_graph():
    """The register that selects the splicing graph is the *splice*, not the mask.

    A 4000-token prompt with its image at `[100, 752)`: chunk 0 splices, chunk 1 holds no part of
    it. Both steps carry the mask (the Engram hash must stay masked for the whole sequence), so a
    register derived from the mask launches the splicing graph on chunk 1 too - with chunk 0's
    table still in `img_span`, which writes the image's 652 features into chunk 1's columns
    100..751. On the first such step the table is uninitialised instead. So the two must be
    separate: `set_media` is the mask, the per-row splice tables are what the step program
    selects on.
    """
    r, uploaded = _media_runner()
    prompt = _prompt([(100, 652)], hidden=4)
    payload = _payload("d", [(100, 652)])
    r._prepared["d"] = prompt
    # chunk 0 holds the image: the mask is on and the splice is uploaded
    plan = SimpleNamespace(
        media=[payload], phase="PREFILL", context_lengths=[0], token_indptr=[0, 2048]
    )
    r._prepare_media(plan)
    assert r.executor.spans == [(0, 100, 652)]  # masked for the whole sequence
    assert r.executor.splice == [0]
    assert 0 in r.executor.table_uploads  # the splice table goes up
    # chunk 1 does not: the mask stays, the splice must not
    plan = SimpleNamespace(
        media=[payload], phase="PREFILL", context_lengths=[2048], token_indptr=[0, 1952]
    )
    r._prepare_media(plan)
    assert r.executor.spans == [(0, 100, 652)]  # still masked
    assert r.executor.splice is None, "chunk 1 would splice chunk 0's features into its columns"
    # and a decode step after it likewise
    plan = SimpleNamespace(
        media=[payload], phase="DECODE", context_lengths=[4000], token_indptr=[0, 1]
    )
    r._prepare_media(plan)
    assert r.executor.splice is None


def test_the_tower_runs_once_per_image_payload_not_once_per_step():
    """The reviewer's measurement: two image payloads in one plan ran the tower twice **per step**.

    The mask used to be built by `prepare_image_prompt`, so it needed the tower, and the one-entry
    `_prepared` cache missed for both rows of a batched step - 2 launches per step, forever, and a
    recipe compile mid-decode on a cold grid. The mask now comes off the payload's own `images`
    (`(start, len(types))`), and the tower runs only for a chunk that splices, once per digest.
    """
    r, _ = _media_runner()
    calls = []

    def fake_prepare(payload, tower):
        calls.append(payload.digest)
        return _prompt([(2, 4)], hidden=4)

    import resin_models_gaudi.deepseek_v41.media as media_module

    original = media_module.prepare_image_prompt
    media_module.prepare_image_prompt = fake_prepare
    try:
        # two rows with images in one step, but only row 0's chunk holds its own (row 1's image
        # is at 5000, outside this chunk): one row splices, both are masked
        pa, pb = _payload("a", [(2, 4)]), _payload("b", [(5000, 4)])
        for phase in ("PREFILL", "PREFILL", "DECODE", "DECODE"):
            plan = SimpleNamespace(
                media=[pa, pb],
                phase=phase,
                context_lengths=[0, 0],
                token_indptr=[0, 32, 64],
            )
            r._prepare_media(plan)
    finally:
        media_module.prepare_image_prompt = original
    # one run, for the one payload whose chunk splices - not one per payload per step
    assert calls == ["a"], f"the tower ran {len(calls)} times: {calls}"
    # and the mask is still every image of every row, on every step
    assert r.executor.spans == [(0, 2, 4), (1, 5000, 4)]
    assert r.executor.splice is None  # the last step was a decode step


def test_the_enqueue_path_prepares_media_too():
    """`_wrap_enqueue` runs `_prepare_media` before the original enqueue.

    The distributed server (`enqueue_distributed`) never calls `forward`, so without this the
    first step of a plan would run with whatever mask the previous plan left in the executor -
    and an image prompt's first step would splice nothing.
    """
    r, uploaded = _media_runner()
    prompt = _prompt([(2, 4)], hidden=4)
    payload = _payload("d", [(2, 4)])
    r._prepared["d"] = prompt
    calls = []

    def enqueue(plan, *args, **kwargs):
        calls.append((r.executor.spans, args, kwargs))
        return "ran"

    wrapped = r._wrap_enqueue(enqueue)
    plan = SimpleNamespace(
        media=[payload], phase="PREFILL", context_lengths=[0], token_indptr=[0, 64]
    )
    assert wrapped(plan, feedback="f") == "ran"
    # prepared before the enqueue, and the arguments pass through untouched
    assert calls == [([(0, 2, 4)], (), {"feedback": "f"})]
    assert 0 in r.executor.table_uploads  # the splice table goes up


def test_two_image_rows_in_one_step_splice_both():
    """A batched prefill with an image in **two** of its rows is two tables, not a refusal.

    Each row's table is in its own columns (the row's pass runs at step column 0) and the
    features pack into one block in step order, each table's `off` renumbered into it. That is
    what a batch of two image requests is - two users sending an image at the same time.
    """
    from dataclasses import replace

    r, uploaded = _media_runner()
    # row 0's image is at its columns 2..6; row 1's at its own 3..7
    a = replace(_prompt([(2, 4)]), digest="a")
    b = _prompt([(3, 4)])
    b = replace(b, digest="b", features=b.features + 100)
    pa, pb = _payload("a", [(2, 4)]), _payload("b", [(3, 4)])
    r._prepared.update({"a": a, "b": b})
    plan = SimpleNamespace(
        media=[pa, pb], phase="PREFILL", context_lengths=[0, 0], token_indptr=[0, 10, 20]
    )
    r._prepare_media(plan)
    assert r.executor.splice == [0, 1]
    # each table in its row's own columns, the second block numbered past the first
    assert _table(uploaded, r, 0)[3:6].tolist() == [2, 4, 0]
    assert _table(uploaded, r, 1)[3:6].tolist() == [3, 4, 4]
    # and the features are packed in step order: row 0's four rows, then row 1's, each row's
    # upload pointing at its own slice of the pinned block (16 bytes a row of hidden 4)
    host = _features(uploaded)
    assert host[:8, 0].tolist() == [100, 101, 102, 103, 200, 201, 202, 203]
    assert r.executor.uploads[0][2] == r.executor.uploads[1][2] == 4 * 4 * 4
    assert r.executor.uploads[1][1] - r.executor.uploads[0][1] == 4 * 4 * 4
    assert r.executor.uploads[1][0] - r.executor.uploads[0][0] == 4 * 4 * 4
    # the mask still carries both rows
    assert r.executor.spans == [(0, 2, 4), (1, 3, 4)]


def test_too_many_spans_in_one_row_is_refused_and_two_full_rows_are_fine():
    """A row's table holds MAX_SPANS spans; a row with more is refused by `splice_spans`, and two
    rows of MAX_SPANS each are two full tables, which is fine."""
    from dataclasses import replace

    from resin_models_gaudi.deepseek_v41.media import MAX_SPANS, splice_spans

    r, uploaded = _media_runner()
    spans = [(2 + 8 * i, 4) for i in range(MAX_SPANS)]
    a = replace(_prompt(spans, hidden=4), digest="a")
    b = replace(_prompt([(1, 4)], hidden=4), digest="b")
    r._prepared.update({"a": a, "b": b})
    plan = SimpleNamespace(
        media=[_payload("a", spans), _payload("b", [(1, 4)])],
        phase="PREFILL",
        context_lengths=[0, 0],
        token_indptr=[0, 600, 700],
    )
    r._prepare_media(plan)
    assert r.executor.splice == [0, 1]
    assert int(_table(uploaded, r, 0)[0]) == MAX_SPANS
    # the second row's block starts after the first's MAX_SPANS * 4 rows: its one span is
    # [first, count, off] = [1, 4, 256]
    assert _table(uploaded, r, 1)[3:6].tolist() == [1, 4, MAX_SPANS * 4]
    # and one more span in a single row is the table's limit, refused by `splice_spans`
    with pytest.raises(NotImplementedError, match=f"span table holds {MAX_SPANS}"):
        splice_spans(replace(_prompt(spans + [(900, 4)], hidden=4)), 0, 1000)


def test_the_mask_stays_on_for_a_step_that_does_not_splice():
    """A later chunk with no image in it, and a decode step, keep the mask: clearing it there
    dropped it for the rest of the prompt (and every decode token looked back into the image
    as live tokens). A step with no media at all clears it."""
    r, uploaded = _media_runner()
    prompt = _prompt([(2, 4)], hidden=4)
    payload = _payload("d", [(2, 4)])
    r._prepared["d"] = prompt
    # a prefill chunk past the image
    plan = SimpleNamespace(
        media=[payload], phase="PREFILL", context_lengths=[1000], token_indptr=[0, 512]
    )
    r._prepare_media(plan)
    assert r.executor.spans == [(0, 2, 4)]
    assert r.executor.splice is None  # nothing uploaded, so the plain embed graph
    assert not uploaded  # no splice table uploaded
    # a decode step
    plan = SimpleNamespace(
        media=[payload], phase="DECODE", context_lengths=[1500], token_indptr=[0, 1]
    )
    r._prepare_media(plan)
    assert r.executor.spans == [(0, 2, 4)]
    assert r.executor.splice is None
    # a text-only step clears it
    r._prepare_media(SimpleNamespace(media=[None], phase="DECODE", context_lengths=[0], token_indptr=[0, 1]))
    assert r.executor.spans is None
    assert r.executor.splice is None
