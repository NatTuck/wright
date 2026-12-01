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

import os
from pathlib import Path

import numpy as np

from resin_models_gaudi.deepseek_v41.vision import (
    VisionConfig,
    assemble_span,
    vision_cos_sin,
)
from resin_models_gaudi.deepseek_v41.vision_graph import token_grid, vision_graph
from resin_models_gaudi.deepseek_v41.weights import prepare_vision, reader
from resin_models_gaudi.loading.convert import bf16_rne, bf16_to_f32
from resin_models_gaudi.synapse.graph import RecipeCache
from resin_models_gaudi.synapse.runtime import SynapseError, open_device

# The tower's per-layer attention holds `(patches, patches, heads)` scores in f32 and the softmax
# in bf16: 4 + 2 bytes times 16 heads = **96 bytes per (key, query) pair**, quadratic in the patch
# count. That is the only cost that grows faster than linearly (q/k/v are 2 bytes x 1024 x
# patches), so it is what a grid has to fit in:
#
#   34x45 (1530 patches)  0.21 GiB      74x74 (5476)   2.68 GiB
#   92x92 (8464)          6.41 GiB     108x81 (8748)   7.35 GiB
#
# The server has ~16.6 GiB free per card once the LM's recipes are compiled (measured at boot:
# "20.7 GiB free at attach, 16.6 GiB after the recipes compiled"), so a grid up to ~100x100 fits
# with room to spare - and the checkpoint's own processor bounds a grid at `max_image_tokens`
# (1024 LLM tokens, about 93x93 patches), so this guard only ever catches a grid the processor
# should not have produced. It is a **memory** guard, not a model limit: 92x92 compiles in 2.2 s
# on an idle card, which is how the earlier "1280x1280 does not compile" note turned out to be a
# budget question, not a ceiling.
GRID_BYTES_PER_PAIR = 96
MAX_GRID_BYTES = 8 << 30


def grid_scratch(n_h: int, n_w: int) -> int:
    """The tower's per-layer score + softmax bytes for a grid (the quadratic term)."""
    patches = n_h * n_w
    return patches * patches * GRID_BYTES_PER_PAIR


def read(device, address: int, shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
    """A logical device tensor as numpy in the same logical order, bf16 widened to f32.

    A device tensor's dim 0 is contiguous, so a 2-D ``(d0, d1)`` tensor takes a ``(d1, d0)`` host
    array and comes back transposed; a 3-D ``(d0, d1, d2)`` takes ``(d2, d1, d0)``. The tower is
    bf16 the way the reference is; the splice point in the embedding stream is f32, so the
    features widen here, exactly, on the host.
    """
    if len(shape) == 1:
        return bf16_to_f32(device.d2h(address, shape, np.uint16))
    if len(shape) == 2:
        return bf16_to_f32(device.d2h(address, (shape[1], shape[0]), np.uint16)).T
    if dtype == np.float32:
        return device.d2h(address, tuple(shape[::-1]), np.float32).transpose(2, 1, 0)
    return bf16_to_f32(device.d2h(address, tuple(shape[::-1]), np.uint16)).transpose(
        2, 1, 0
    )


def rope_tables(
    config: VisionConfig, n_h: int, n_w: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token cos/sin for the rope, (64, patches): a head's two 32-lane halves share an angle.

    Built from `vision.vision_cos_sin`'s numpy twin (the same function the tests check against the
    oracle's table), duplicated across the head's two halves because the reference rotates both
    with the *same* angles: `rg_rope_heads_b16_f32` reads lane ``i`` and lane ``i + 32`` of its
    table for the head's lanes ``i`` and ``i + 32``, and both carry angle ``i``.
    """
    cos, sin = vision_cos_sin(np, n_h, n_w, config.rope_dim, config.rope_theta)
    cos = np.concatenate([cos, cos], axis=-1)  # (patches, 64)
    sin = np.concatenate([sin, sin], axis=-1)
    return cos.T.copy(), sin.T.copy()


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
        # Every weight is placed at a 4 KiB boundary, and the block is oversized so the aligned
        # address is always inside it. The allocator packs at 256 bytes, so in bf16 - where a
        # 256-byte bias tensor sits between the big weights - a weight's base lands 256-aligned but
        # not 4 KiB-aligned, and a GEMM reading it produced garbage for one head and not the next.
        # The block's own address is kept so `close` can free it.
        self._buf, self._blocks = {}, {}
        for name, a in weights.items():
            base = device.malloc(a.nbytes + 4096)
            aligned = base + (-base % 4096)
            self._buf[name] = aligned
            self._blocks[name] = (base, a.nbytes + 4096)
        for name, array in weights.items():
            device.h2d(self._buf[name], array)
        # the weights must be on the card before the first launch reads them
        device.sync()
        if os.environ.get("RESIN_DS41_VISION_VERIFY"):
            # read every weight back against the very array that was uploaded
            bad = []
            for name, array in weights.items():
                back = device.d2h(self._buf[name], array.shape, array.dtype)
                if not np.array_equal(back, array):
                    bad.append(name)
            print(
                f"[verify] {len(bad)} of {len(weights)} weights differ: {bad[:6]}",
                flush=True,
            )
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
        # A grid is a compile, and a compile that fails takes the serving rank down with it (the
        # request becomes a 500 and the worker exits), so refuse a grid whose scratch cannot fit
        # here, where it is a message, rather than at `compile`. This is a **memory** bound, not a
        # grid ceiling: 92x92 (a 1280x1280 image, 6.4 GiB) compiles in 2.2 s and is gated 13/13,
        # and what used to make it fail in the server was the KV pool's reserve, not the grid (see
        # `workspace_reserve`). Every grid the checkpoint's processor can plan passes this.
        if grid_scratch(n_h, n_w) > MAX_GRID_BYTES:
            raise ValueError(
                f"image grid {n_h}x{n_w} ({n_h * n_w} patches) needs "
                f"{grid_scratch(n_h, n_w) / 2**30:.1f} GiB of attention scratch, past the "
                f"{MAX_GRID_BYTES / 2**30:.0f} GiB this runner will take for it"
            )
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
        heads = c.heads
        _, _, merged = token_grid(n_h, n_w, c.downsample)
        return {
            "embed": (c.hidden, patches),
            "norm1": (c.hidden, patches),
            "q0": (
                c.hidden,
                patches,
            ),  # every head, after the rope, in the projection's layout
            "k0": (c.hidden, patches),
            "v0": (c.hidden, patches),
            # the batched score and value products, as the kernels wrote them: (keys, queries, heads)
            "scores": (patches, patches, heads),
            "o0": (
                c.head_dim,
                patches,
                heads,
            ),  # f32: the value product before its rounding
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
        # the patches are bf16-valued already (the recipe rounds them as the reference does); the
        # tower takes them as bf16 bits, which is the reference's own dtype
        self.device.h2d(scratch["pix"], np.ascontiguousarray(bf16_rne(pixels)))
        everything = {**self._buf, **scratch}
        recipe.bind_all(
            {name: everything[name] for name in self._names[(n_h, n_w, stage)]}
        )
        recipe.launch()
        self.device.sync()
        shape = self.shapes(n_h, n_w)[stage]
        address = scratch["outb"] if stage == "full" else scratch["out"]
        # `o0` is the value product as `batch_gemm` wrote it, in f32; every other tap is bf16
        dtype = np.float32 if stage == "o0" else None
        return read(self.device, address, shape, dtype)

    def forward(self, pixel_values, n_h: int, n_w: int) -> np.ndarray:
        """``pixel_values`` (patches, patch_features) -> (merged, out_hidden)."""
        features = self.run_stage(pixel_values, n_h, n_w, "full")
        return np.ascontiguousarray(features.T, np.float32)

    def span_embeddings(
        self, features: np.ndarray, n_vit_h: int, n_vit_w: int
    ) -> np.ndarray:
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
        for base, _ in self._blocks.values():
            self.device.free(base)
        self._blocks.clear()
        for scratch in self._scratch.values():
            for address in scratch.values():
                self.device.free(address)
        self._buf.clear()
        self._scratch.clear()
        self._recipes.clear()
        self._names.clear()
