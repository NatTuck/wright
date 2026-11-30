"""DeepSeek-V4.1-Flash vision tower, on the CPU, as the oracle.

This is the port of the checkpoint's ``inference/vision.py`` (MIT, DeepSeek) into the engine's
shape: a torch CPU reference for the card path, and the numpy layout helpers the card path
needs without torch. ``tools/dsv41_vision_reference.py`` diffs it against the checkpoint's own
module stage by stage; ``tests/test_dsv41_vision.py`` is the gate.

Geometry, from ``config.json``: 32 blocks, hidden 1024, 16 heads x 64, MLP 1024 -> 2*2816 with
``silu(gate) * up``, patch 14, axial 2D rope with ``theta`` 10000 over 32 of the head's 64 lanes,
**full bidirectional** attention over one image, and a 3x3 aligner from 9*1024 to the language
model's 5120.

Where this tower differs from the Qwen3.8 tower that shares its kernels (``qwen3_5/vision.py``),
and why the device graph cannot be a copy of that one:

* **no position-embedding table**: positions arrive only through the rope, so there is no
  bilinear interpolation and no ``merge_order`` permutation - patches are plain raster order;
* **no temporal axis and no 5-D conv**: ``patch_embed.proj`` is a 2-D ``Linear(3*14*14, 1024)``
  with a bias;
* **RMSNorm, not LayerNorm**: no mean subtraction, no bias;
* **the aligner is 3x3, not 2x2**, its output is channel-major (``F.unfold`` order, so the
  ``c*9 + j``-th input of an output row is channel ``c`` of window patch ``j``), it has **no
  norm**, and its gelu is the exact (erf) one, not the tanh approximation;
* **the span is not all aligner rows**: the prompt's image span is
  ``[IMAGE_START] + ([IMAGE] * n_w + [IMAGE_NEW_LINE]) * n_h + [IMAGE_END]``, and the three
  delimiter positions take the checkpoint's learned ``image_start`` / ``image_end`` /
  ``image_newline`` vectors, not aligner rows (``inference/model.py``'s
  ``merge_image_embeddings``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from resin_models_gaudi.loading.convert import bf16_to_f32
from resin_models_gaudi.loading.source import Safetensors

VISION_PREFIX = "vision."
ALIGNER_PREFIX = "aligner."
# the three learned vectors the image span's delimiter positions take
DELIMITERS = ("image_start", "image_end", "image_newline")


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """The tower's geometry: ``config.json``'s ``vision_*`` keys plus the language model's width."""

    depth: int
    hidden: int
    heads: int
    intermediate: int
    patch: int
    downsample: int
    max_image_tokens: int
    out_hidden: int
    rope_theta: float = 10_000.0
    eps: float = 1e-6
    image_token_id: int = 129_264

    @classmethod
    def from_hugging_face(cls, config: dict) -> VisionConfig:
        """Read ``config.json``'s ``vision_config`` block (the HF spelling).

        ``config.json`` nests the tower's geometry under ``vision_config`` with HF's key names,
        and keeps the language model's width in ``text_config.hidden_size`` (the aligner's
        output width) and ``image_token_id`` at the top level. The checkpoint's own
        ``inference/config.json`` spells the same fields flat (``vision_n_layers``, ...); both
        are accepted so a harness can pass either.
        """
        vision = config.get("vision_config")
        if vision is not None:
            text = config.get("text_config", config)
            return cls(
                depth=int(vision["num_hidden_layers"]),
                hidden=int(vision["hidden_size"]),
                heads=int(vision["num_attention_heads"]),
                intermediate=int(vision["intermediate_size"]),
                patch=int(vision["patch_size"]),
                downsample=int(vision["downsample_ratio"]),
                max_image_tokens=int(vision.get("max_image_tokens", 1024)),
                out_hidden=int(text.get("hidden_size", config.get("dim"))),
                rope_theta=float(vision.get("rope_theta", 10_000.0)),
                image_token_id=int(config.get("image_token_id", 129_264)),
            )
        if not int(config.get("vision_n_layers", 0)):
            raise ValueError("config.json has no vision tower (vision_n_layers == 0)")
        return cls(
            depth=int(config["vision_n_layers"]),
            hidden=int(config["vision_dim"]),
            heads=int(config["vision_n_heads"]),
            intermediate=int(config["vision_inter_dim"]),
            patch=int(config["vision_patch_size"]),
            downsample=int(config["vision_downsample_ratio"]),
            max_image_tokens=int(config["vision_max_n_token"]),
            out_hidden=int(config["dim"]),
            rope_theta=float(config.get("vision_rope_theta", 10_000.0)),
            image_token_id=int(config.get("image_token_id", 129_264)),
        )

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def rope_dim(self) -> int:
        """Lanes the rope rotates: half the head width (``dim // heads // 2`` in the reference)."""
        return self.head_dim // 2

    @property
    def patch_features(self) -> int:
        return 3 * self.patch * self.patch

    @property
    def aligner_input(self) -> int:
        return self.hidden * self.downsample * self.downsample

    # ---- the token span
    def token_grid(self, n_vit_h: int, n_vit_w: int) -> tuple[int, int]:
        """The language model's token grid: the patch grid after the 3x3 downsample."""
        return -(-n_vit_h // self.downsample), -(-n_vit_w // self.downsample)

    def span_length(self, n_vit_h: int, n_vit_w: int) -> int:
        """Prompt tokens one image occupies, delimiters included (``num_image_tokens``)."""
        n_h, n_w = self.token_grid(n_vit_h, n_vit_w)
        return n_h * (n_w + 1) + 2

    def span_types(self, n_vit_h: int, n_vit_w: int) -> np.ndarray:
        """The span's per-position kind: 0 start, 1 image row, 2 newline, 3 end.

        ``image_processor.image_token_types``' layout: ``[start]``, then ``n_h`` rows of
        ``n_w`` image slots and one newline, then ``[end]``. Every one of these positions
        carries ``image_token_id`` in the prompt; only this layout tells them apart.
        """
        n_h, n_w = self.token_grid(n_vit_h, n_vit_w)
        body = np.full((n_h, n_w + 1), 1, np.int8)
        body[:, n_w] = 2
        return np.concatenate(
            [np.zeros(1, np.int8), body.reshape(-1), np.full(1, 3, np.int8)]
        )


# --------------------------------------------------------------------------- weights
def tensor_names(config: VisionConfig) -> list[str]:
    """Every tensor the tower and the aligner need, in checkpoint spelling."""
    names = [
        "vision.patch_embed.proj.weight",
        "vision.patch_embed.proj.bias",
        "vision.norm.weight",
        "aligner.w1.weight",
        "aligner.w1.bias",
        "aligner.w2.weight",
        "aligner.w2.bias",
        *DELIMITERS,
    ]
    for i in range(config.depth):
        names += [
            f"vision.blocks.{i}.norm1.weight",
            f"vision.blocks.{i}.norm2.weight",
            f"vision.blocks.{i}.attn.wqkv.weight",
            f"vision.blocks.{i}.attn.wqkv.bias",
            f"vision.blocks.{i}.attn.wo.weight",
            f"vision.blocks.{i}.attn.wo.bias",
            f"vision.blocks.{i}.mlp.w1.weight",
            f"vision.blocks.{i}.mlp.w2.weight",
        ]
    return names


def load_tensors(path: str | Path, config: VisionConfig) -> dict[str, np.ndarray]:
    """The tower's tensors as float32 numpy, keyed by checkpoint name.

    The checkpoint stores them bf16; the oracle computes in float32 so that a diff against the
    reference measures the code and not the rounding. ``missing`` names are reported, not
    silently zero-filled: a tower that lost a bias still runs.
    """
    files = Safetensors(path, mode="mmap")
    tensors, missing = {}, []
    for name in tensor_names(config):
        if name not in files:
            missing.append(name)
            continue
        array, dtype = files.raw(name)
        if dtype == "BF16":
            tensors[name] = bf16_to_f32(array)
        elif dtype == "F32":
            tensors[name] = np.array(array, np.float32)
        else:
            raise ValueError(f"{name}: expected bf16 or f32, got {dtype}")
    if missing:
        raise ValueError(
            f"the vision tower is missing {len(missing)} tensors: {missing[:8]}"
        )
    return tensors


# --------------------------------------------------------------------------- rope and layout
def vision_cos_sin(module, n_h: int, n_w: int, rope_dim: int, theta: float):
    """Axial 2D rope angles for a patch grid: (patches, rope_dim) cos and sin.

    The reference's ``get_vision_cos_sin``: frequencies run over half of ``rope_dim``
    (``rope_dim // 2`` of them, geometric in ``theta``), each token's angles are
    ``[h * inv_freq, w * inv_freq]`` concatenated, and ``apply_rotary`` rotates the head's two
    halves against each other with them. ``module`` is ``torch`` or ``numpy``.

    The two do **not** agree bit for bit, and the difference is larger than one ulp: on a 34x45
    grid ``np.cos`` and ``torch.cos`` part by up to 1.5e-4 on a few of the 48 960 lanes, and that
    reaches the features (2.1e-4 on the aligner's output). A card path must therefore **upload
    the table the reference's construction makes**, not rebuild it in numpy, or it starts the
    tower 1.5e-4 away from the oracle before any arithmetic of its own.
    """
    if module is np:
        inv_freq = 1.0 / (
            theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim)
        )
        index = np.arange(n_h * n_w)
        rows = (index // n_w).astype(np.float32)
        cols = (index % n_w).astype(np.float32)
        angles = np.concatenate(
            [rows[:, None] * inv_freq, cols[:, None] * inv_freq], -1
        )
        return np.cos(angles), np.sin(angles)
    # torch: the reference's own construction, op for op. Not `cat([rows, cols])` on a tensor
    # built from `//` and `%`: those give the same *angles* and a different `cos` - torch picks
    # a different `cosf` for the two tensors, and they part by up to 1.5e-4 (measured on a
    # 34x45 grid, where 1 530 of 48 960 lanes differ at all). The oracle has to be the
    # reference, so it builds the tensor the way the reference does.
    inv_freq = 1.0 / (
        theta ** (module.arange(0, rope_dim, 2, dtype=module.float32) / rope_dim)
    )
    hpos = module.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = module.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    angles = module.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    angles = angles.flatten(1)
    return angles.cos(), angles.sin()


# --------------------------------------------------------------------------- the card's layout
# `rg_rope_vision_f32` pairs lane i with lane i ^ 64 and subtracts in the first block, adds in the
# second. The reference's `apply_rotary` splits the head into two halves of `rope_dim` and does the
# same. The two agree iff the head's halves land in the two 64-lane blocks - which is a host-side
# permutation of the q and k rows, not a kernel change. `vision_device` needs the same mapping, so
# it lives here, next to the rope it is a mapping for, and `test_dsv41_vision` proves that it
# leaves the scores alone.
PADDED_HEAD = 128  # the kernel's head width: two 64-lane blocks


def rope_lanes(config: VisionConfig) -> np.ndarray:
    """Padded lane -> the real head lane it holds, or -1 for a padding lane.

    The head's first ``rope_dim`` lanes go in lanes ``[0, rope_dim)`` and the rest in
    ``[64, 64 + rope_dim)``. Lanes 32..63 and 96..127 of the padded head are zero, so a zero
    lane pairs with a zero lane through the rotation and stays zero.
    """
    lanes = np.full(PADDED_HEAD, -1, np.int64)
    lanes[: config.rope_dim] = np.arange(config.rope_dim)
    lanes[64 : 64 + config.rope_dim] = np.arange(config.rope_dim, config.head_dim)
    if not np.array_equal(np.sort(lanes[lanes >= 0]), np.arange(config.head_dim)):
        raise ValueError(f"{config.head_dim} head lanes do not fit {PADDED_HEAD}")
    return lanes


def pad_head(rows: np.ndarray, config: VisionConfig) -> np.ndarray:
    """One head's ``(head_dim, ...)`` q or k slice into the kernel's ``(128, ...)`` layout."""
    lanes = rope_lanes(config)
    out = np.zeros((PADDED_HEAD,) + rows.shape[1:], np.float32)
    out[lanes >= 0] = np.asarray(rows, np.float32)[lanes[lanes >= 0]]
    return out


def pad_heads(rows: np.ndarray, config: VisionConfig) -> np.ndarray:
    """Every head's ``(heads * head_dim, ...)`` projection into ``(heads * 128, ...)``.

    The whole projection is permuted at once rather than head by head, so the card runs one GEMM
    per projection (16 heads of 128 lanes) instead of 16 - the same trick that keeps the tower's
    launch count at three GEMMs a block for q, k and v. Each head's 128 lanes are contiguous, so
    a rope launch over the projection sees one 128-lane block per head.
    """
    lanes = rope_lanes(config)
    head = config.head_dim
    out = np.zeros((config.heads * PADDED_HEAD,) + rows.shape[1:], np.float32)
    for h in range(config.heads):
        block = out[h * PADDED_HEAD : (h + 1) * PADDED_HEAD]
        source = rows[h * head : (h + 1) * head]
        block[lanes >= 0] = source[lanes[lanes >= 0]]
    return out


def pad_rope_tables(
    cos: np.ndarray, sin: np.ndarray, config: VisionConfig
) -> tuple[np.ndarray, np.ndarray]:
    """``(tokens, rope_dim)`` angles into the kernel's ``(128, tokens)`` tables.

    The reference rotates both of the head's halves with the *same* angles, so the padding lane
    ``64 + i`` carries the angle of lane ``i``; the padding lanes themselves carry zero.
    """
    lanes = rope_lanes(config)
    source = np.where(lanes >= 0, lanes % config.rope_dim, 0)
    scale = (lanes >= 0).astype(np.float32)[:, None]
    return (
        np.ascontiguousarray(cos.T[source] * scale, np.float32),
        np.ascontiguousarray(sin.T[source] * scale, np.float32),
    )


def rope_swap(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """`rg_rope_vision_f32` in numpy: ``y[i] = x[i] * cos[i] + rot(i) * sin[i]``.

    ``rot(i)`` is ``-x[i ^ 64]`` in the first 64-lane block and ``+x[i ^ 64]`` in the second;
    ``x`` is ``(128, tokens)`` and the tables are ``(128, tokens)``.
    """
    lanes = np.arange(PADDED_HEAD)
    partner = lanes ^ 64
    sign = np.where(lanes < 64, -1.0, 1.0).astype(np.float32)[:, None]
    return (x * cos + sign * x[partner] * sin).astype(np.float32)


def apply_rotary_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """The reference's ``apply_rotary`` for one head's ``(tokens, head_dim)`` slice, in numpy."""
    half = x.shape[-1] // 2
    x1, x2 = x[:, :half], x[:, half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(
        np.float32
    )


def merge9_rows(config: "VisionConfig") -> np.ndarray:
    """The aligner's input permutation: patch-major row -> the reference's channel-major lane.

    `rg_merge9_f32` writes its window index *outside* the channel (``j*C + c``) because a 64-lane
    vector store cannot scatter to rows 9 apart; the reference's ``F.unfold`` puts it inside
    (``c*9 + j``). ``merge9_rows(config)[j*C + c] = c*9 + j``, so permuting the aligner's w1 rows
    by it once at load makes the two orders the same thing. Applied in ``weights.prepare_vision``.
    """
    c = config.hidden
    rows = np.empty(9 * c, np.int64)
    for j in range(9):
        rows[j * c : (j + 1) * c] = np.arange(c) * 9 + j
    return rows


def aligner_windows(n_h: int, n_w: int, r: int) -> tuple[np.ndarray, np.ndarray]:
    """The aligner's gather as index maps over the padded grid.

    ``F.pad(x, (0, -n_w % r, 0, -n_h % r))`` pads the feature grid on the right and the bottom
    with zeros, so the padded grid is ``ceil(n_h/r) x ceil(n_w/r)`` cells of ``r x r`` patches
    and every cell is full. Returns ``(source, keep)``: for each output row ``k`` and each of
    the ``r*r`` window slots, the patch index to read (``-1``: a padded slot, so zero) and the
    output row it belongs to. Output rows run over cells in raster order, which is what
    ``F.unfold`` produces and what the prompt's ``[IMAGE]`` slots expect.
    """
    pad_h = -n_h % r
    pad_w = -n_w % r
    cells_h, cells_w = (n_h + pad_h) // r, (n_w + pad_w) // r
    k = np.arange(cells_h * cells_w, dtype=np.int64)
    cell_row, cell_col = np.divmod(k, cells_w)
    slot = np.arange(r * r, dtype=np.int64)
    slot_row, slot_col = np.divmod(slot, r)
    row = cell_row[:, None] * r + slot_row[None, :]
    col = cell_col[:, None] * r + slot_col[None, :]
    inside = (row < n_h) & (col < n_w)
    source = np.where(inside, row * n_w + col, -1)
    return source, k


# --------------------------------------------------------------------------- the tower
class VisionTower:
    """The ViT and the aligner: torch, CPU, float32, no gradients."""

    def __init__(self, config: VisionConfig, tensors: dict[str, np.ndarray]) -> None:
        import torch

        self.config = config
        self.torch = torch
        self.params = {
            name: torch.from_numpy(np.ascontiguousarray(value, np.float32))
            for name, value in tensors.items()
        }
        missing = [n for n in tensor_names(config) if n not in self.params]
        if missing:
            raise ValueError(f"the vision tower is missing tensors: {missing[:8]}")

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, config: dict | VisionConfig
    ) -> VisionTower:
        if not isinstance(config, VisionConfig):
            config = VisionConfig.from_hugging_face(config)
        return cls(config, load_tensors(path, config))

    # ---- pieces
    def _linear(self, x, name: str):
        """``F.linear``, the reference's own call: same weight layout, same fused bias.

        Deliberately *not* ``x @ w.t() + b``. That is the same arithmetic in a different
        summation order, and it parts from ``F.linear`` by about 1e-7 an element; through 32
        residual blocks of bidirectional attention over 5 439 patches the difference grows to
        4e-4, which reads as a failure of this port when it is only a difference of BLAS paths.
        The card path has its own summation order and is gated against *this* tower with a
        tolerance that accounts for it; the oracle's job is to be the algorithm, not a second
        BLAS.
        """
        w = self.params[name + ".weight"]
        b = self.params.get(name + ".bias")
        return self.torch.nn.functional.linear(x, w, b)

    def _rms_norm(self, x, name: str):
        """The reference's RMSNorm: float32, ``eps`` inside the root, weight after."""
        torch = self.torch
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config.eps)
        return self.params[name + ".weight"] * x

    def _rope_tables(self, n_h: int, n_w: int):
        cos, sin = vision_cos_sin(
            self.torch, n_h, n_w, self.config.rope_dim, self.config.rope_theta
        )
        return cos, sin

    def attention_parts(self, x, index: int, cos, sin):
        """``(q, k, v, attended)``: the heads after the rope, and the attention's output.

        ``attended`` is before ``wo`` and is (tokens, hidden) - the heads concatenated in order.
        The gate reads these to prove that the manual bidirectional softmax the card runs is the
        same arithmetic as the reference's ``scaled_dot_product_attention``.
        """
        torch = self.torch
        c = self.config
        n = x.shape[0]
        qkv = self._linear(x, f"vision.blocks.{index}.attn.wqkv")
        q, k, v = (t.view(n, c.heads, c.head_dim) for t in qkv.chunk(3, dim=-1))
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        # (heads, tokens, head_dim): the last two dims are (sequence, head), and the tower is
        # bidirectional - every patch of one image sees every other patch.
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        )
        return q, k, v, out.transpose(0, 1).reshape(n, -1)

    def _attention(self, x, index: int, cos, sin, taps: dict | None = None):
        q, k, v, attended = self.attention_parts(x, index, cos, sin)
        if taps is not None:
            taps["q"], taps["k"], taps["v"], taps["attended"] = q, k, v, attended
        return self._linear(attended, f"vision.blocks.{index}.attn.wo")

    def _mlp(self, x, index: int):
        gate, up = self._linear(x, f"vision.blocks.{index}.mlp.w1").chunk(2, dim=-1)
        return self._linear(
            self.torch.nn.functional.silu(gate) * up, f"vision.blocks.{index}.mlp.w2"
        )

    def _block(self, x, index: int, cos, sin, taps: dict | None = None):
        a = self._rms_norm(x, f"vision.blocks.{index}.norm1")
        if taps is not None:
            taps["norm1"] = a
        attn = self._attention(a, index, cos, sin, taps)
        if taps is not None:
            taps["attn"] = attn
        x = x + attn
        m = self._rms_norm(x, f"vision.blocks.{index}.norm2")
        if taps is not None:
            taps["norm2"] = m
        mlp = self._mlp(m, index)
        if taps is not None:
            taps["mlp"] = mlp
        return x + mlp

    def vit(self, patches, n_h: int, n_w: int, taps: dict | None = None):
        """Patch embed, 32 blocks, final norm: (patches, hidden)."""
        c = self.config
        x = self._linear(patches.flatten(1), "vision.patch_embed.proj")
        if taps is not None:
            taps["patch_embed"] = x
        cos, sin = self._rope_tables(n_h, n_w)
        if taps is not None:
            taps["cos"], taps["sin"] = cos, sin
        for index in range(c.depth):
            x = self._block(x, index, cos, sin, taps if index == 0 else None)
            if taps is not None and index == 0:
                taps["block0"] = x
        if taps is not None:
            taps["blocks"] = x
        x = self._rms_norm(x, "vision.norm")
        if taps is not None:
            taps["final_norm"] = x
        return x

    def aligner(self, x, n_h: int, n_w: int, taps: dict | None = None):
        """The 3x3 aligner: unfold to channel-major windows, then Linear -> gelu -> Linear.

        ``x`` is the tower's output, (patches, hidden). The reference reshapes to
        ``(n_h, n_w, hidden)``, pads to whole cells and unfolds, which is the same gather as
        ``aligner_windows`` - and the order matters: ``F.unfold`` puts each window's patch
        dimension *inside* the channel, so input lane ``c * 9 + j`` is channel ``c`` of window
        patch ``j``.
        """
        torch = self.torch
        c = self.config
        r = c.downsample
        grid = x.view(n_h, n_w, -1).permute(2, 0, 1)  # (hidden, n_h, n_w)
        grid = torch.nn.functional.pad(grid, (0, -n_w % r, 0, -n_h % r))
        windows = (
            torch.nn.functional.unfold(grid.unsqueeze(0), r, stride=r)
            .squeeze(0)
            .transpose(0, 1)
        )
        if taps is not None:
            taps["unfold"] = windows
        h = torch.nn.functional.gelu(self._linear(windows, "aligner.w1"))
        if taps is not None:
            taps["gelu"] = h
        out = self._linear(h, "aligner.w2")
        if taps is not None:
            taps["aligned"] = out
        return out

    def _check_grid(self, patches, n_h: int, n_w: int) -> None:
        c = self.config
        if n_h * n_w != patches.shape[0]:
            raise ValueError(
                f"patch grid {n_h}x{n_w} does not match {patches.shape[0]} patches"
            )
        if patches.shape[1:] not in ((c.patch_features,), (3, c.patch, c.patch)):
            raise ValueError(
                f"patches must be ({n_h * n_w}, {c.patch_features}) or "
                f"({n_h * n_w}, 3, {c.patch}, {c.patch}), got {tuple(patches.shape)}"
            )

    # ---- forward
    def forward(self, patches, n_h: int, n_w: int) -> np.ndarray:
        """One image: patches (n_h*n_w, 3*patch*patch) f32 -> aligned features.

        Returns (rows, out_hidden) float32 in cell raster order, which is the order the prompt's
        ``[IMAGE]`` slots expect. The span's delimiter positions are **not** part of this: they
        take ``image_start`` / ``image_end`` / ``image_newline`` (``span_embeddings``).
        """
        torch = self.torch
        patches = self._as_patches(patches)
        self._check_grid(patches, n_h, n_w)
        with torch.no_grad():
            return self.aligner(self.vit(patches, n_h, n_w), n_h, n_w).numpy()

    def _as_patches(self, patches):
        """(patches, 3*patch*patch) or (patches, 3, patch, patch) -> a torch tensor, flat.

        The payload's array is a read-only view of the recipe's buffer, and ``torch.from_numpy``
        refuses one with a warning, so it is copied first when it is not writable.
        """
        array = np.ascontiguousarray(patches, np.float32)
        if not array.flags.writeable:
            array = array.copy()
        patches = self.torch.from_numpy(array)
        if patches.dim() == 2:
            return patches
        return patches.flatten(1)

    def stages(self, patches, n_h: int, n_w: int) -> dict[str, np.ndarray]:
        """Every tap the gate diffs, as float32 numpy: the tower is the only reference.

        The harness compares the card (and, before it, this port) against the checkpoint's own
        module; rebuilding an expectation by hand is how a stale second reference appears.
        """
        torch = self.torch
        patches = self._as_patches(patches)
        self._check_grid(patches, n_h, n_w)
        taps: dict[str, np.ndarray] = {}
        with torch.no_grad():
            x = self.vit(patches, n_h, n_w, taps)
            taps["attended_manual"] = manual_attention(taps["q"], taps["k"], taps["v"])
            self.aligner(x, n_h, n_w, taps)
        return {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in taps.items()}

    def span_embeddings(
        self, features: np.ndarray, n_vit_h: int, n_vit_w: int
    ) -> np.ndarray:
        """The whole prompt span for one image: delimiters in, aligner rows in reading order.

        ``inference/model.py``'s ``merge_image_embeddings``: the span is
        ``[IMAGE_START] + ([IMAGE]*n_w + [IMAGE_NEW_LINE])*n_h + [IMAGE_END]``; the IMAGE slots
        take the aligner's rows in order and the other three take their learned vectors.
        """
        return assemble_span(
            features,
            n_vit_h,
            n_vit_w,
            self.config,
            self.params["image_start"].numpy(),
            self.params["image_end"].numpy(),
            self.params["image_newline"].numpy(),
        )


def assemble_span(
    features: np.ndarray,
    n_vit_h: int,
    n_vit_w: int,
    config: "VisionConfig",
    start: np.ndarray,
    end: np.ndarray,
    newline: np.ndarray,
) -> np.ndarray:
    """The whole prompt span for one image: delimiters in, aligner rows in reading order.

    ``inference/model.py``'s ``merge_image_embeddings``: the span is
    ``[IMAGE_START] + ([IMAGE]*n_w + [IMAGE_NEW_LINE])*n_h + [IMAGE_END]``; the IMAGE slots take
    the aligner's rows in order and the other three take their learned vectors. Numpy, so the card
    tower can call it with the checkpoint's three tensors without a torch dependency.
    """
    n_h, n_w = config.token_grid(n_vit_h, n_vit_w)
    types = config.span_types(n_vit_h, n_vit_w)
    rows = np.asarray(features, np.float32)
    if rows.shape != (n_h * n_w, config.out_hidden):
        raise ValueError(
            f"expected ({n_h * n_w}, {config.out_hidden}) aligner rows, got {rows.shape}"
        )
    span = np.empty((types.size, config.out_hidden), np.float32)
    span[types == 1] = rows
    span[types == 0] = np.asarray(start, np.float32)
    span[types == 3] = np.asarray(end, np.float32)
    span[types == 2] = np.asarray(newline, np.float32)
    return span


def manual_attention(q, k, v):
    """``softmax(q k^T / sqrt(head_dim)) v`` per head, computed explicitly.

    ``q``/``k``/``v`` are (tokens, heads, head_dim). This is the arithmetic a card path runs -
    scores, a row softmax over *every* key (the tower is bidirectional, so there is no mask),
    then the value product - and the gate compares it against the reference's
    ``scaled_dot_product_attention``.
    """
    import torch

    d = q.shape[-1]
    qt, kt, vt = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    probs = torch.softmax(qt @ kt.transpose(-1, -2) / (d**0.5), dim=-1)
    return (probs @ vt).transpose(0, 1).reshape(q.shape[0], -1)


def apply_rotary(x, cos, sin):
    """The reference's ``apply_rotary``: the head's two halves rotate against each other.

    ``cos``/``sin`` are (tokens, rope_dim) and broadcast over heads; ``x`` is
    (tokens, heads, head_dim) with ``head_dim == 2 * rope_dim``.
    """
    cos, sin = cos[:, None, :], sin[:, None, :]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch_cat(x1 * cos - x2 * sin, x2 * cos + x1 * sin)


def torch_cat(a, b):
    import torch

    return torch.cat([a, b], dim=-1)
