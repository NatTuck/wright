"""Turn a prepared media prompt into what the Qwen3.5 runner needs.

The recipe (Rust, `crates/resin-recipe/src/media/qwen.rs`) already produces the
hard part: ``pixel_values``, ``image_grid_thw``, per-token ``position_ids`` and
``rope_delta``. This module joins that to a vision tower - `DeviceTower`
(`vision_device.py`) on the card by default, `VisionTower` (`vision.py`) as the
CPU oracle - and the mrope row builder, so the runner has one call to make once
its graph can consume the result.

The device side the towers feed is in `layers.py` (the `media` variant of
``embed_graph`` splices the image rows into the embedding before the input
norm) and `model.py` (``_splice_media`` uploads this prompt's rope rows into
the plan's own table). The investigation that got this working is in
`docs/vision.md`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from resin_models_gaudi.qwen3_5.mrope import rope_rows
from resin_models_gaudi.qwen3_5.vision import VisionTower

VISION_SWITCH = "RESIN_GAUDI_VISION"

VISION_SWITCH = "RESIN_GAUDI_VISION"


@dataclass(frozen=True, slots=True)
class ImagePrompt:
    """The device-side inputs an image prompt needs, in prompt order - several images or one."""

    # every image's features, packed in prompt order: image s's rows are
    # features[spans[s].offset : spans[s].offset + spans[s].count]
    features: np.ndarray  # (total image tokens, out_hidden) f32
    # (first, count, offset) per image, in prompt order: the prompt column of the image's first
    # placeholder, how many it holds, and where its rows start inside `features`. These are the
    # payload's `token_spans`, which the Rust side validated as contiguous within each image and
    # grid-consistent, and which it also declares as the engine's atomic prefill spans. They are
    # NOT found by scanning the token ids: the runner only ever sees one prefill chunk's tokens,
    # and a chunk boundary (or a prefix-cache restore) can start or end inside a run.
    spans: tuple[tuple[int, int, int], ...]
    rope: np.ndarray  # (tokens, 2 * rotary) f32
    tokens: int
    # `max(position_ids) + 1 - tokens`: how far the prompt's compressed positions fall behind
    # its token count. HF adds this to every later position, so a decode step after an image
    # sits at token index + delta, not at the token index. It is negative, and its magnitude
    # is the images' token count minus their merged grids' larger sides.
    delta: int = 0

    @property
    def image_tokens(self) -> int:
        return int(self.features.shape[0])


def prepare_image_prompt(media, tower, config) -> ImagePrompt:
    """Run the tower over every image in ``media`` and build the prompt's rope rows.

    ``media`` is the recipe's payload: ``pixel_values``, ``image_grid_thw``,
    ``position_ids``, ``token_ids`` and ``token_spans`` - one ``(start, length)`` per image, the
    engine's atomic prefill spans. The tower runs over every image at once (the grids carry the
    image boundaries) and the features are concatenated in prompt order, one packed block.
    """
    pixel_values = np.asarray(media.pixel_values)
    grids = np.asarray(media.image_grid_thw)
    position_ids = np.asarray(media.position_ids)
    tokens = len(media.token_ids)
    spans = tuple((int(a), int(b)) for a, b in media.token_spans)

    features = tower.forward(pixel_values, grids)
    rows = rope_rows(config, position_ids)

    if rows.shape[0] != tokens:
        raise ValueError(
            f"{rows.shape[0]} rope rows for {tokens} prompt tokens; "
            "the recipe and the tower disagree on the prompt"
        )
    # HF's `mrope_position_deltas`: the decode positions after this prompt are the token
    # index plus this, because each image's 64 tokens occupy only 8 positions.
    delta = int(position_ids.max()) + 1 - tokens
    # an image's merged rows are h * w / merge^2; summed over its images, not the product over
    # the image axis (which is right for one image and wrong for two)
    expected = int(sum(int(h) * int(w) for _, h, w in grids)) // (tower.config.merge**2)
    if features.shape[0] != expected:
        raise ValueError(
            f"{features.shape[0]} image tokens, expected {expected} from the grid"
        )
    if not spans:
        raise ValueError("the media payload has no image spans")
    # one run per image, in order and disjoint, every placeholder inside the prompt, and the
    # runs' lengths sum to the tower's rows (an image's placeholders are its merged rows, one
    # per). The same checks the payload's builder made, repeated here because a wrong span is
    # silent: the model runs and reads the wrong vectors.
    end, offset = 0, 0
    packed = []
    for first, count in spans:
        if count <= 0 or first < end or first + count > tokens:
            raise ValueError(
                f"image span {first}+{count} is not ordered, disjoint and inside the "
                f"{tokens}-token prompt; the payload and the prompt disagree"
            )
        packed.append((first, count, offset))
        end, offset = first + count, offset + count
    if offset != features.shape[0]:
        raise ValueError(
            f"{offset} placeholder positions for {features.shape[0]} image tokens"
        )
    return ImagePrompt(
        features=np.ascontiguousarray(features, np.float32),
        spans=tuple(packed),
        rope=rows,
        tokens=tokens,
        delta=delta,
    )


def tower_from_checkpoint(path, config, device=None):
    """The tower `RESIN_GAUDI_VISION` asks for.

    ``device`` runs it on the card (`vision_device.DeviceTower`); ``cpu`` runs the torch
    oracle in `vision.py`. The default is ``device``: the card path is the one the accuracy
    set was measured with (19/19), and the CPU oracle is 181-1241 ms per image against
    19-74 ms on the card. Both return an object with the same ``forward`` and
    ``config.merge``, which is all `prepare_image_prompt` uses.
    """
    which = os.environ.get(VISION_SWITCH, "device").strip().lower()
    if which == "cpu":
        return VisionTower.from_checkpoint(path, config)
    if which == "device":
        from resin_models_gaudi.qwen3_5.vision_device import DeviceTower

        return DeviceTower.from_checkpoint(path, config, device=device)
    raise ValueError(f"{VISION_SWITCH}={which!r}: expected 'device' or 'cpu'")
