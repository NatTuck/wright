"""Turn a prepared DeepSeek-V4.1 media payload into the image span the model needs.

The recipe (Rust, ``crates/resin-recipe/src/media/deepseek.rs``) has already done the hard part
before this module runs: it resized the image, packed its patches, and expanded the prompt's one
image placeholder into the span's tokens, and ``crates/resin-py/src/media_payload.rs`` validated
that every token of every span is ``image_token_id`` and that each image's ``types`` is the 3x3
aligner grid. What is left is the arithmetic: run the tower, and put the result where the prompt
expects it.

The span, from ``inference/image_processor.py`` and ``inference/model.py``'s
``merge_image_embeddings``::

    [IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]

Every position carries ``image_token_id``; the ``types`` tuple is the only thing that tells them
apart, and only the ``IMAGE`` positions take aligner rows. The other three take the checkpoint's
learned ``image_start`` / ``image_end`` / ``image_newline`` vectors - three tensors that are easy
to miss, because they are not under ``vision.*`` and they are not the tower's output.

**What this module does not do, and why.** It produces the span; it does not inject it. The
DeepSeek-V4.1 runner has no image path: ``resin._resin.Ds41Executor`` refuses ``plan.media``
outright (``"this runner has no vision tower; text prompts only"``), every step of the model is
built and run by that executor, and its per-step tables are filled by ``resin._resin.Ds41Fill``.
Injecting host-produced features into the embedding stream therefore needs, in order:

1. an embedding graph variant with a splice (the Qwen branch's ``embed_graph(..., media=True)``
   is the pattern, and its ``rg_splice_f32`` is the kernel);
2. a per-step host tensor the fill writes the features into (the shape of the Engram path's
   ``eg_emb`` table);
3. the executor's refusal replaced by a validated path, and the Engram hash masked off the image
   positions - ``inference/model.py`` excludes image tokens from the n-gram hash
   (``engram_mask = ~image_mask``), and the Engram layer reads the three tokens before each
   position;
4. the aligner's 3x3 gather as a device kernel. ``rg_merge4_f32`` merges 4 consecutive patch
   columns per row (``y[f + H*j]``); the aligner needs 9, and in ``F.unfold``'s channel-major
   order (``y[c*9 + j]``), which is a different permutation of the same gather. It also needs the
   exact (erf) gelu: ``rg_gelu_tanh_f32`` is the tanh approximation, and the reference's aligner
   calls ``F.gelu`` with no ``approximate`` argument.

None of that is in this commit. So ``media=True`` stays off for the DeepSeek presets, and
``tower_from_checkpoint`` runs the CPU oracle. The span this module builds is what a device path
will upload, so the part that is verifiable today - the geometry, the ordering, the delimiters and
the prompt bookkeeping - is verified today, and the part that is not is named rather than stubbed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from resin_models_gaudi.deepseek_v41.vision import VisionConfig, VisionTower

VISION_SWITCH = "RESIN_GAUDI_VISION"
# kinds in the payload's `types` (image_processor.py: TEXT is -1, these are 0..3)
START, IMAGE, NEW_LINE, END = 0, 1, 2, 3


@dataclass(frozen=True, slots=True)
class ImageSpan:
    """One image's place in the prompt."""

    first: int  # the prompt column of the span's first token
    count: int  # span tokens, delimiters included
    n_vit_h: int
    n_vit_w: int
    rows: int  # aligner rows this image contributed (count - the delimiters)

    @property
    def last(self) -> int:
        return self.first + self.count


@dataclass(frozen=True, slots=True)
class ImagePrompt:
    """The host side of one prompt's images: the span's rows, and where the span goes."""

    features: np.ndarray  # (total span tokens, out_hidden) f32, delimiters included
    spans: tuple[ImageSpan, ...]
    tokens: int  # the prompt's token count
    digest: str = ""

    @property
    def image_tokens(self) -> int:
        """Aligner rows over every image: the number of IMAGE positions, not the span's length."""
        return sum(span.rows for span in self.spans)

    @property
    def span_tokens(self) -> int:
        return int(self.features.shape[0])

    def block(self) -> np.ndarray:
        """The array a splice reads: (span tokens, hidden), which is what the host uploads."""
        return np.ascontiguousarray(self.features, np.float32)


def splice_span(prompt: ImagePrompt) -> tuple[int, int]:
    """The ``[first, count]`` pair ``rg_splice_f32`` takes for this prompt's images.

    One contiguous span, because the recipe refuses anything else: the payload's images are
    ordered and disjoint and each one's ``types`` covers its whole span, so a single image gives
    one run. A second image would give a second run, and the kernel takes one - so this raises
    rather than splicing the first and silently dropping the rest.
    """
    if not prompt.spans:
        raise ValueError("this prompt has no images to splice")
    first = prompt.spans[0]
    if len(prompt.spans) > 1 or first.count != prompt.span_tokens:
        raise ValueError(
            f"{len(prompt.spans)} image spans: rg_splice_f32 takes one contiguous run, and "
            "splicing the first would drop the others"
        )
    return first.first, first.count


def tower_from_checkpoint(path, config, device=None):
    """The tower ``RESIN_GAUDI_VISION`` asks for.

    ``device`` runs it on the card (`vision_device.DeviceTower`), ``cpu`` runs the torch oracle.
    The card path is the one that serves and the one measured against the oracle stage by stage;
    the oracle stays reachable because it is what the gate compares against.
    """
    which = os.environ.get(VISION_SWITCH, "device").strip().lower()
    if which == "cpu":
        return VisionTower.from_checkpoint(path, config)
    if which == "device":
        from resin_models_gaudi.deepseek_v41.vision_device import DeviceTower

        return DeviceTower.from_checkpoint(path, config, device=device)
    raise ValueError(f"{VISION_SWITCH}={which!r}: expected 'device' or 'cpu'")


def prepare_image_prompt(
    media, tower, config: VisionConfig | None = None
) -> ImagePrompt:
    """Run the tower over every image in ``media`` and lay the span out.

    ``media`` is the recipe's payload (``resin._resin.DeepSeekV41Media``): ``token_ids``, the
    ``images`` (each with ``start``, ``patches``, ``n_vit_h``, ``n_vit_w`` and ``types``) and
    ``image_token_id``. Everything here is a check on what the Rust side already validated plus
    the tower's own arithmetic, because a wrong span is silent: the model still runs, it just
    reads the wrong vectors at the image's positions.
    """
    config = config if config is not None else tower.config
    tokens = list(media.token_ids)
    marker = int(media.image_token_id)
    images = list(media.images)
    if not images:
        raise ValueError("the media payload has no images")
    pieces, spans, end = [], [], 0
    for image in images:
        n_vit_h, n_vit_w = int(image.n_vit_h), int(image.n_vit_w)
        start = int(image.start)
        types = np.asarray(image.types, np.int64)
        expected = config.span_types(n_vit_h, n_vit_w)
        if types.shape != expected.shape or not np.array_equal(types, expected):
            raise ValueError(
                f"image at {start}: the payload's token types are not the "
                f"{config.token_grid(n_vit_h, n_vit_w)} aligner grid's layout"
            )
        if start < end:
            raise ValueError(f"image at {start}: spans must be ordered and disjoint")
        end = start + types.size
        if start < 0 or end > len(tokens):
            raise ValueError(
                f"image at {start}: span {start}..{end} is outside the prompt"
            )
        if any(token != marker for token in tokens[start:end]):
            raise ValueError(
                f"image at {start}: the span holds a token that is not image_token_id {marker}"
            )
        patches = np.asarray(image.patches, np.float32)
        n_h, n_w = config.token_grid(n_vit_h, n_vit_w)
        rows = tower.forward(patches, n_vit_h, n_vit_w)
        if rows.shape != (n_h * n_w, config.out_hidden):
            raise ValueError(
                f"image at {start}: the tower returned {rows.shape}, expected "
                f"({n_h * n_w}, {config.out_hidden})"
            )
        pieces.append(tower.span_embeddings(rows, n_vit_h, n_vit_w))
        spans.append(
            ImageSpan(
                first=start,
                count=int(types.size),
                n_vit_h=n_vit_h,
                n_vit_w=n_vit_w,
                rows=int(n_h * n_w),
            )
        )
    if tokens.count(marker) != sum(span.count for span in spans):
        raise ValueError(
            f"{tokens.count(marker)} image tokens in the prompt for "
            f"{sum(span.count for span in spans)} in the spans: the prompt and the payload disagree"
        )
    return ImagePrompt(
        features=np.concatenate(pieces, axis=0),
        spans=tuple(spans),
        tokens=len(tokens),
        digest=getattr(media, "digest", ""),
    )
