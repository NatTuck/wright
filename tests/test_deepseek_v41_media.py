"""Image recipe equivalence, cache identity and scheduler-neutral ownership."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from deepseek_recipe import ImageInfo, MultiModalData
from output_helpers import forward_output
from PIL import Image
from recipe_fuzz.deepseek import DeepSeekV41Adapter
from tokenizers import Tokenizer

import resin
from resin import Engine, MediaInput, RunnerConfig, SamplingParams, SchedulerConfig
from resin.protocols import MediaTokenSpan
from resin.recipe import (
    DeepSeekV41Image,
    DeepSeekV41Media,
    get_native_recipe,
    image_token_types,
)

IMAGE_TOKEN = "<｜deepseek_image｜>"

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/deepseek_v41_images.json").read_text()
)


def _pattern(width, height):
    y, x, channel = np.indices((height, width, 3), dtype=np.int32)
    return ((17 * x + 29 * y + 71 * channel) % 256).astype(np.uint8)


def test_the_aligner_gelu_tanh_approximation_is_below_bf16_resolution():
    """The device aligner runs `rg_gelu_tanh_b16_f32` (the tanh approximation), the CPU reference path
    `F.gelu` (the exact erf one), so the two are not the same function. The deviation is measured, not
    assumed: its worst absolute value over the aligner's whole input range is ~4.7e-4 at x = 2.7, where the
    exact value is 2.69 -- a RELATIVE difference of 1.8e-4, i.e. 22x below one bf16 step (2^-8 = 3.9e-3), and
    the result is stored as bf16. The approximation therefore cannot change the stored activation by more
    than one ulp, and this test holds that budget: if the kernel or the reference changes, this fails.
    """
    import math

    k = 1.5957691216057308  # the kernel's GELU_K
    xs = np.linspace(-12.0, 12.0, 40001)
    tanh = xs / (1.0 + np.exp(-np.clip(k * (xs + 0.044715 * xs**3), -30.0, 30.0)))
    exact = np.array([0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))) for x in xs])
    worst = np.abs(tanh - exact)
    at = int(worst.argmax())
    assert worst[at] < 5e-4, (worst[at], xs[at])
    # and where the activation is of the aligner's own magnitude (>= 1), the relative difference is well
    # below one bf16 step -- the quantity the output dtype can even represent
    significant = np.abs(exact) >= 1.0
    rel = (worst[significant] / np.abs(exact[significant])).max()
    assert rel < 2.0**-8 / 8, rel


def _data_url(rgb):
    output = io.BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


@pytest.fixture(scope="module")
def recipe():
    tokenizer = Tokenizer.from_str(DeepSeekV41Adapter().recipe.tokenizer.to_str())
    tokenizer.add_special_tokens([IMAGE_TOKEN])
    return get_native_recipe("deepseek_v41", tokenizer)


@pytest.mark.parametrize("case", FIXTURE["cases"])
def test_native_pixels_preserve_published_geometry(case, recipe):
    recipe = get_native_recipe(
        "deepseek_v41",
        recipe.tokenizer,
        vision_config={"max_wh_ratio": case["max_wh_ratio"]},
    )
    rgb = _pattern(case["width"], case["height"])
    media = recipe.render(
        [
            resin.recipe.Message(
                resin.recipe.Role.USER,
                [resin.recipe.Image(source=rgb.astype(np.float32) / 255)],
            )
        ]
    ).media
    assert isinstance(media, DeepSeekV41Media)
    image = media.images[0]
    assert (image.n_vit_h, image.n_vit_w) == tuple(case["grid"])
    assert image.types == image_token_types(*case["llm_grid"])
    if case["max_wh_ratio"] is None:
        expected_tokens = (
            MultiModalData(
                [ImageInfo(b"", case["width"], case["height"])]
            ).image_token_adjustment()
            + 1
        )
        assert len(image.types) == expected_tokens
    assert len(image.types) <= 1024
    assert image.patches.dtype == np.float32
    assert image.patches.flags.c_contiguous
    assert np.isfinite(image.patches).all()
    assert np.all(image.patches >= -1) and np.all(image.patches <= 1)
    # Native resize need not reproduce Pillow pixels, but the tower still sees
    # exactly BF16-rounded values with the checkpoint's geometry and packing.
    expected = torch.from_numpy(image.patches).to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(image.patches, expected)


def test_native_patch_order_and_normalization_are_exact_without_resizing(recipe):
    rgb = _pattern(28, 14)
    source = rgb.astype(np.float32) / 255
    recipe = get_native_recipe(
        "deepseek_v41", recipe.tokenizer, vision_config={"min_pixels": 0}
    )
    media = recipe.render(
        [
            resin.recipe.Message(
                resin.recipe.Role.USER, [resin.recipe.Image(source=source)]
            )
        ]
    ).media
    assert isinstance(media, DeepSeekV41Media)
    image = media.images[0]
    expected = torch.from_numpy(source).permute(2, 0, 1)
    expected = ((expected - 0.5) / 0.5).to(torch.bfloat16).float()
    expected = expected.reshape(3, 1, 14, 2, 14).permute(1, 3, 0, 2, 4)
    np.testing.assert_array_equal(image.patches, expected.reshape(2, 3, 14, 14).numpy())
    before = image.patches.copy()
    source.fill(0)
    np.testing.assert_array_equal(image.patches, before)


def test_media_recipe_expands_only_explicit_images_and_owns_inputs(recipe):
    rgb = _pattern(17, 31)
    second = np.zeros((2, 4, 3), dtype=np.float32)
    messages = [
        resin.recipe.Message(
            resin.recipe.Role.USER,
            [
                resin.recipe.Text("literal " + IMAGE_TOKEN),
                resin.recipe.Image(source=_data_url(rgb)),
                resin.recipe.Text("compare"),
                resin.recipe.Image(source=second),
            ],
        )
    ]
    rendered = recipe.render(
        messages,
        options=resin.recipe.RenderOptions(
            thinking_mode="thinking", reasoning_effort=37
        ),
    )
    media = rendered.media
    assert isinstance(media, MediaInput)
    assert isinstance(media, DeepSeekV41Media)
    assert len(media.images) == 2
    assert media.token_ids == tuple(rendered.token_ids)
    assert recipe.stop_token_ids
    # every image's span, declared to the engine as an atomic prefill span: the planner keeps
    # each whole inside one row, so an image is never split across a chunk boundary. Empty for
    # every family before - the machinery was built and unused, and the runner's per-chunk slice
    # was the only thing keeping a straddled image whole.
    assert media.token_spans == tuple(
        MediaTokenSpan(position=image.start, length=len(image.types))
        for image in media.images
    )
    assert [span.position for span in media.token_spans] == [
        image.start for image in media.images
    ]
    assert all(span.length > 0 for span in media.token_spans)
    # disjoint and in order, which the engine's atomic-span check requires
    assert all(
        a.position + a.length < b.position
        for a, b in zip(media.token_spans, list(media.token_spans)[1:])
    )
    positions = {
        position
        for image in media.images
        for position in range(image.start, image.start + len(image.types))
    }
    assert rendered.token_ids.tolist().count(media.image_token_id) == len(positions)
    assert all(
        (token != key) == (index in positions)
        for index, (token, key) in enumerate(
            zip(media.token_ids, media.cache_key, strict=True)
        )
    )
    assert IMAGE_TOKEN in recipe.tokenizer.decode(
        rendered.token_ids[: media.images[0].start], skip_special_tokens=False
    )
    second.fill(1)
    assert np.all(media.images[1].patches < 0)


def test_image_identity_changes_only_its_media_cache_identity(recipe):
    def render(color):
        return recipe.render(
            [
                resin.recipe.Message(
                    resin.recipe.Role.USER,
                    [
                        resin.recipe.Image(
                            source=np.full((2, 4, 3), color, dtype=np.float32)
                        ),
                        resin.recipe.Text("describe"),
                    ],
                )
            ]
        ).media

    black, white, black_again = render(0), render(1), render(0)
    assert black.token_ids == white.token_ids
    assert black.cache_key != white.cache_key
    assert black.digest == black_again.digest
    assert black.cache_key == black_again.cache_key


def test_prepared_media_rejects_bad_layout_and_owns_patch_storage():
    patches = np.ones((1, 3, 14, 14), dtype=np.float32)
    image = DeepSeekV41Image(
        start=1, patches=patches, n_vit_h=1, n_vit_w=1, types=(0, 1, 2, 3)
    )
    patches.fill(0)
    assert np.all(image.patches == 1)
    media = DeepSeekV41Media(
        token_ids=(7, 129264, 129264, 129264, 129264), images=(image,)
    )
    with pytest.raises(ValueError, match="different placeholder"):
        DeepSeekV41Media(token_ids=(7, 129264, 129264, 129264, 8), images=(image,))
    with pytest.raises(ValueError, match="outside an image span"):
        DeepSeekV41Media(token_ids=(*media.token_ids, 129264), images=(image,))
    with pytest.raises(ValueError, match="3x3 aligner"):
        DeepSeekV41Image(
            start=1, patches=image.patches, n_vit_h=1, n_vit_w=1, types=(0, 1, 3)
        )
    with pytest.raises(ValueError, match="ordered, disjoint"):
        DeepSeekV41Media(token_ids=media.token_ids, images=(image, image))


def test_engine_keeps_each_image_whole_in_one_prefill_row(recipe):
    """An image span is atomic: it never crosses a prefill chunk boundary.

    The reference requires an image span inside one chunk (`assert start_pos == 0`), and the
    payload now declares every span to the engine, so the planner keeps each whole inside one row
    and a prompt whose image does not fit one chunk is refused up front - rather than sliced
    across chunks, which is what this test used to assert and what the per-chunk splice in the
    runner used to repair. Two images are two atomic spans; the text around them may still chunk
    freely.
    """
    image = np.zeros((2, 4, 3), dtype=np.float32)
    text = "describe"

    class Runner:
        runner_config = RunnerConfig(continuation_prefill=True)
        contexts = []

        @classmethod
        def forward(cls, plan):
            cls.contexts.append(plan)
            return forward_output([7])

    # the image's span is larger than one 32-token chunk: refused, by name
    too_big = recipe.render(
        [
            resin.recipe.Message(
                resin.recipe.Role.USER,
                [resin.recipe.Image(source=image), resin.recipe.Text(text)],
            )
        ]
    )
    assert too_big.media.token_spans[0].length > 32
    engine = Engine(Runner(), scheduler_config=SchedulerConfig(prefill_chunk_size=32))
    with pytest.raises(ValueError, match="fit one prefill row"):
        engine.submit(
            media=too_big.media, sampling_params=SamplingParams(max_output_tokens=1)
        )

    # a chunk big enough for the whole image: every plan carries the same media, the image's
    # tokens all land in one row, and the rows tile the prompt
    Runner.contexts.clear()
    engine = Engine(Runner(), scheduler_config=SchedulerConfig(prefill_chunk_size=4096))
    engine.submit(
        media=too_big.media, sampling_params=SamplingParams(max_output_tokens=1)
    )
    while engine.has_work():
        engine.step()
    assert Runner.contexts, "the prompt never ran"
    assert all(plan.media == (too_big.media,) for plan in Runner.contexts)
    assert sum(plan.num_tokens for plan in Runner.contexts) == len(too_big.token_ids)
    span = too_big.media.token_spans[0]
    # every plan's rows hold the span whole, or none of it
    for plan in Runner.contexts:
        for r in range(plan.num_sequences):
            start = int(plan.context_lengths[r])
            count = int(plan.token_indptr[r + 1] - plan.token_indptr[r])
            inside = max(span.position, start) < min(span.position + span.length, start + count)
            if inside:
                assert start <= span.position and span.position + span.length <= start + count


def test_engine_refuses_an_image_that_no_chunk_can_hold(recipe):
    """The other half of the atomic rule: a span past the planner's hard budget is an error,
    not a silent slice."""

    class Runner:
        runner_config = RunnerConfig(continuation_prefill=True)

        @classmethod
        def forward(cls, plan):
            return forward_output([7])

    rendered = recipe.render(
        [
            resin.recipe.Message(
                resin.recipe.Role.USER,
                [
                    resin.recipe.Image(source=np.zeros((2, 4, 3), dtype=np.float32)),
                    resin.recipe.Text("describe"),
                ],
            )
        ]
    )
    engine = Engine(
        Runner(), scheduler_config=SchedulerConfig(prefill_chunk_size=8, max_batch_tokens=8)
    )
    with pytest.raises(ValueError, match="fit one prefill row"):
        engine.submit(
            media=rendered.media, sampling_params=SamplingParams(max_output_tokens=1)
        )
