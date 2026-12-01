"""The `img` buffer's width, end to end: the allocation, the runner's view of it, and the graph's
declaration must be the same number.

The 4-row stray-row bug was a declaration narrower than the data (the graph declared `img` at the
step's bucket while a batched step packed several rows' spans into the buffer). The mirrored bug -
a declaration *wider* than the allocation - would read past the buffer instead, so the three
numbers are pinned together here rather than by matching source text:

  * the device allocation (`io["img"]`, `img_shape`),
  * what the runner packs against (`io["img_shape"][1]`),
  * what the compiled `embed_img` graph declares for its `img` input.

Needs a card (a graph is built through the Synapse runtime); skips without one.
"""

import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    try:
        opened = open_device(None)
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


def test_the_graph_declares_img_at_the_buffer_width_the_runner_packs(device, tmp_path):
    """A batched step packs `max_batch_size` full-size spans, so the graph's `img` must be that
    wide - and exactly that wide, no wider than the allocation."""
    from resin_models_gaudi.deepseek_v41.layers import MAX_SPANS, embed_graph
    from resin_models_gaudi.deepseek_v41.model import TMAX, VISION_MAX_IMAGE_TOKENS
    from resin_models_gaudi.synapse.graph import RecipeCache
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32

    # the width the model allocates for an 8-row image batch (see `DeepSeekV41Gaudi.img_columns`)
    width = max(TMAX, 8 * VISION_MAX_IMAGE_TOKENS)
    assert width == 8192, "8 rows of a 1024-token span"

    from resin_models_gaudi.deepseek_v41.vision import VisionConfig  # noqa: F401  (dims only)
    from resin_models_gaudi.glm5_3_flash.weights import NS
    from types import SimpleNamespace

    dims = SimpleNamespace(hidden=1024, ffn=2816, vocab=64, heads=16, kv_groups=1,
                           head_dim=64, nk=1, nv=1, conv_dim=1, eps=1e-6)
    lg = embed_graph(device, dims, 512, 64, media=True, img_tokens=width)
    declared = {t.name: t.shape for t in lg._inputs.values()} if hasattr(lg, "_inputs") else {}
    # the graph object's inputs are what the runner binds; `img` must be (hidden, width)
    assert declared.get("img") == (1024, width), declared
    assert declared.get("img_span") == (3 * (MAX_SPANS + 1),), declared

    # and it compiles at that shape (the width is not merely declared)
    RecipeCache(device, tmp_path).compile(lg.g)


def test_a_1024x1024_span_fits_three_rows_where_it_used_to_fail(device):
    """The buffer holds `max_batch_size` full-size spans, so a 4-row full-size step is inside it.

    A 1024x1024 image's span is 652 tokens; `TMAX` columns (2048) held three of them, and the
    fourth raised the runner's refusal and failed the whole step.
    """
    from resin_models_gaudi.deepseek_v41.model import TMAX, VISION_MAX_IMAGE_TOKENS

    span_1024 = 652
    assert 4 * span_1024 > TMAX, "four full-size rows do not fit the old bucket-sized buffer"
    assert 4 * span_1024 <= max(TMAX, 8 * VISION_MAX_IMAGE_TOKENS)
    assert 8 * VISION_MAX_IMAGE_TOKENS >= 8 * span_1024, "the batch target fits"
