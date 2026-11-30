"""The DeepSeek-V4.1-Flash vision tower on the card, with the same `forward` contract as the oracle.

`VisionTower` (`vision.py`) stays the oracle; this is the path that serves. One Synapse graph per
patch grid, one launch per image, and the checkpoint loaded and uploaded once.

Shape cost, which is why there is a cache: the graph's tensors are static, so a recipe is compiled
per (n_h, n_w). `RecipeCache` keeps compiled recipes on disk keyed by graph name, so a given image
size is paid for once per host and then loaded.

There is deliberately no "pad the grid up to the next bucket" scheme: the attention is
bidirectional over every patch with no mask, so a padded patch is a real token that every real
patch attends to, and the rope's angles are per-token, so padding changes the real patches' angles
too. A new image size is a new compile, not an approximation.

The rope table is built on the host with **numpy**, and that is a deliberate choice with a
measured cost: `torch.cos` and `np.cos` part by up to 1.5e-4 on a 34x45 grid (see
`docs/dsv41-vision.md`), and `torch.cos` is not even consistent with itself for identical inputs.
numpy is the deterministic one, so the serving path uses it and the gate reports the difference it
causes separately from the kernels' own error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from resin_models_gaudi.deepseek_v41.vision import (
    VisionConfig,
    assemble_span,
    pad_rope_tables,
    vision_cos_sin,
)
from resin_models_gaudi.deepseek_v41.vision_graph import token_grid, vision_graph
from resin_models_gaudi.deepseek_v41.weights import prepare_vision, reader
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import SynapseError, open_device


def read(device, address: int, shape: tuple[int, ...]) -> np.ndarray:
    """A logical (d0, d1) device tensor as numpy in the same (d0, d1) order."""
    if len(shape) == 1:
        return device.d2h(address, shape, np.float32)
    return device.d2h(address, (shape[1], shape[0]), np.float32).T


def rope_tables(
    config: VisionConfig, n_h: int, n_w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token cos/sin for the rope, (128, patches), in the kernel's lane layout.

    Built from `vision.vision_cos_sin`'s numpy twin and `vision.pad_rope_tables`, the same two
    functions the tests check against the oracle's table, so the serving path and the gate cannot
    drift apart.
    """
    cos, sin = vision_cos_sin(np, n_h, n_w, config.rope_dim, config.rope_theta)
    return pad_rope_tables(cos, sin, config)


class DeviceTower:
    """The tower on the card. Same `forward` contract as `VisionTower`."""

    def __init__(self, config: VisionConfig, path: str | Path, device=None) -> None:
        self.config = config
        self.path = str(path)
        if device is None:
            try:
                device = open_device(None)
            except SynapseError as error:
                raise RuntimeError(f"no card for the vision tower: {error}") from error
        self.device = device
        weights = prepare_vision(reader(self.path), config).tensors
        # The reference's attention scales the scores by 1/sqrt(head_dim) (SDPA's default), and
        # `rg_softmax_rows_f32` takes no scale, so the scale is folded into q here - q feeds only
        # the scores, and 1/sqrt(64) is a power of two, so the multiply is exact. The gate divides
        # the q stage's expectation by the same factor to compare like for like.
        scale = np.float32(1.0 / np.sqrt(config.head_dim))
        for layer in range(config.depth):
            for h in range(config.heads):
                for name in (f"l{layer}.q{h}", f"l{layer}.q{h}.bias"):
                    weights[name] = np.ascontiguousarray(weights[name] * scale)
        self._buf = {name: device.malloc(a.nbytes) for name, a in weights.items()}
        for name, array in weights.items():
            device.h2d(self._buf[name], array)
        del weights  # the card has them; no reason to hold 2.2 GB of host copies
        # the span's delimiter vectors stay on the host: the span is assembled there and uploaded
        files = reader(self.path)
        from resin_models_gaudi.loading.convert import bf16_to_f32

        self.delimiters = {}
        for name in ("image_start", "image_end", "image_newline"):
            array, dtype = files.raw(name)
            self.delimiters[name] = (
                bf16_to_f32(array) if dtype == "BF16" else np.array(array, np.float32)
            )
        self._recipes: dict[tuple[int, int, str], object] = {}
        self._scratch: dict[tuple[int, int, str], dict[str, int]] = {}
        self._names: dict[tuple[int, int, str], tuple[str, ...]] = {}
        self._cache = RecipeCache(device)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, config: dict | VisionConfig, device=None
    ) -> DeviceTower:
        """Load the tower from a checkpoint directory, as `VisionTower.from_checkpoint` does."""
        if not isinstance(config, VisionConfig):
            config = VisionConfig.from_hugging_face(config)
        return cls(config, path, device=device)

    @property
    def cache(self) -> tuple[int, int]:
        """Recipe cache (hits, misses), so a caller can tell a cold compile from a load."""
        return self._cache.hits, self._cache.misses

    # ---- shapes
    def warm(self, n_h: int, n_w: int, stage: str = "full") -> None:
        """Compile (or load) the recipe for this patch grid, so `forward` does not."""
        self._prepare(n_h, n_w, stage)

    def _prepare(self, n_h: int, n_w: int, stage: str):
        key = (n_h, n_w, stage)
        if key in self._recipes:
            return self._recipes[key], self._scratch[key]
        c = self.config
        lg = vision_graph(self.device, c, n_h, n_w, stage)
        # one scratch set per (shape, stage), held for the tower's lifetime: a shape seen once is
        # likely seen again, and the set is bounded by the image sizes actually served
        scratch = {
            name: self.device.malloc(int(np.prod(t.shape)) * 4)
            for name, t in lg._inputs.items()
            if name not in self._buf
        }
        unknown = set(scratch) - {
            "pix",
            "rope_cos",
            "rope_sin",
            "zeros",
            "out",
            "outb",
        }
        if unknown:
            raise RuntimeError(
                f"the graph wants tensors the tower cannot fill: {unknown}"
            )
        # an early stage (`embed`) returns before the rope tables are declared, so fill what
        # this graph actually has
        if "rope_cos" in scratch:
            # a device tensor declared (d0, d1) has d0 contiguous, so its host array is (d1, d0):
            # the tables are built (lanes, patches) and uploaded (patches, lanes). Getting this
            # backwards reads the table transposed, which still looks like a table.
            cos, sin = rope_tables(c, n_h, n_w)
            self.device.h2d(scratch["rope_cos"], np.ascontiguousarray(cos.T))
            self.device.h2d(scratch["rope_sin"], np.ascontiguousarray(sin.T))
        if "zeros" in scratch:
            self.device.h2d(
                scratch["zeros"], np.zeros(lg._inputs["zeros"].shape, np.float32)
            )
        recipe = self._cache.compile(lg.g)
        self._recipes[key] = recipe
        self._scratch[key] = scratch
        # bind only what this graph declares: a stage graph uses a fraction of the weights and
        # `bind_all` rejects a tensor the recipe does not have
        self._names[key] = tuple(lg._inputs)
        return recipe, scratch

    def shapes(self, n_h: int, n_w: int) -> dict[str, tuple[int, ...]]:
        """The tap shapes of each stage, so a harness knows what to read back."""
        c = self.config
        patches = n_h * n_w
        _, _, merged = token_grid(n_h, n_w, c.downsample)
        return {
            "embed": (c.hidden, patches),
            "norm1": (c.hidden, patches),
            "q0": (128, patches),
            "k0": (128, patches),
            "scores": (patches, patches),
            "o0": (c.head_dim, patches),
            "attn": (c.hidden, patches),
            "block0": (c.hidden, patches),
            "blocks": (c.hidden, patches),
            "norm": (c.hidden, patches),
            "aligner": (c.hidden * 9, merged),
            "full": (c.out_hidden, merged),
        }

    # ---- the tower
    def run_stage(
        self, pixel_values, n_h: int, n_w: int, stage: str = "full"
    ) -> np.ndarray:
        """One stage of the tower on one image, as numpy in the stage's logical (d0, d1) order.

        The gate uses this to diff every stage against the oracle rather than only the output.
        """
        recipe, scratch = self._prepare(n_h, n_w, stage)
        pixels = np.ascontiguousarray(np.asarray(pixel_values, np.float32))
        if pixels.ndim == 3:  # (patches, 3, patch, patch)
            pixels = pixels.reshape(pixels.shape[0], -1)
        if pixels.shape[0] != n_h * n_w:
            raise ValueError(
                f"grid {n_h}x{n_w} does not match {pixels.shape[0]} patches"
            )
        self.device.h2d(scratch["pix"], pixels)
        everything = {**self._buf, **scratch}
        recipe.bind_all(
            {name: everything[name] for name in self._names[(n_h, n_w, stage)]}
        )
        recipe.launch()
        self.device.sync()
        shape = self.shapes(n_h, n_w)[stage]
        address = scratch["outb"] if stage == "full" else scratch["out"]
        return read(self.device, address, shape)

    def forward(self, pixel_values, n_h: int, n_w: int) -> np.ndarray:
        """``pixel_values`` (patches, patch_features) -> (merged, out_hidden)."""
        features = self.run_stage(pixel_values, n_h, n_w, "full")
        return np.ascontiguousarray(features.T, np.float32)

    def span_embeddings(self, features: np.ndarray, n_vit_h: int, n_vit_w: int) -> np.ndarray:
        """The whole prompt span for one image, as `VisionTower.span_embeddings` builds it."""
        return assemble_span(
            features,
            n_vit_h,
            n_vit_w,
            self.config,
            self.delimiters["image_start"],
            self.delimiters["image_end"],
            self.delimiters["image_newline"],
        )

    def close(self) -> None:
        for address in self._buf.values():
            self.device.free(address)
        for scratch in self._scratch.values():
            for address in scratch.values():
                self.device.free(address)
        self._buf.clear()
        self._scratch.clear()
        self._recipes.clear()
        self._names.clear()
