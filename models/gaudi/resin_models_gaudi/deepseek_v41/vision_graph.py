"""The DeepSeek-V4.1-Flash vision tower as a Synapse graph, on the card.

Companion to `vision.py` (the CPU oracle this is diffed against). Everything below runs on the
device: GEMMs on the MME, and our TPC kernels for what the stock library will not take
(`rg_ml4_norm_f32` in its RMSNorm mode, `rg_softmax_rows_f32`, `rg_rope_vision_f32`,
`rg_gelu_tanh_f32`, `rg_add_f32`, `rg_bias_f32`, `rg_resid_bias_f32`, `rg_merge9_f32`,
`rg_silu_mul_f32`).

Layout, from `layers.py`: activations are (features, tokens) with dim 0 contiguous, so host
arrays are bound feature-major. A checkpoint weight is (out, in); `prepare_vision` uploads its
transpose, (in, out), and `gemm(..., nt=False)` takes exactly that:
``y(M, N) = x(K, N) . w(M, K)^T`` with M = rows.

Attention, head by head, because the fused projections cannot be sliced per head without a copy
and the score product must not sum over heads:

    q_h = gemm(a, Wq_h, 128) + b          (128, tokens)   the head's lanes, rope-padded
    k_h = gemm(a, Wk_h, 128) + b          (128, tokens)
    v_h = gemm(a, Wv_h, 64)  + b          (64, tokens)    v never sees the rope, so no padding
    q_h, k_h = rope(q_h), rope(k_h)                       lanes i and i^64 rotate together
    S   = gemm(q_h, k_h, rows=tokens, nt=True)            (keys, queries): S[k, q] = q_q . k_k
    P   = softmax over dim 0 of S                         every key, no mask: the tower is
                                                          bidirectional
    O_h = gemm(P, v_h, 64)                (64, queries)
    proj += gemm(O_h, Wo_h, hidden)                       heads sum, which is the projection of
                                                          the concatenated heads
    x = resid_bias(x, proj, Wo.bias)

The rope's lane layout is the host's job (`vision.pad_heads` / `vision.pad_rope_tables`): the
kernel swaps lanes i and i ^ 64, so the head's two 32-lane halves sit in the two 64-lane blocks.
`test_the_padded_rope_preserves_the_scores` proves the permutation leaves q.k alone.

The whole tower is one graph and one launch. `stage` exists so a single stage can be read back
and diffed on its own; "full" is the production path.
"""

from __future__ import annotations

import os
import struct

from resin_models_gaudi.common.layers import F32, LayerGraph

PADDED = 128  # the rope kernel's head width: two 64-lane blocks


class _Dims:
    """LayerGraph wants the decoder's dims; the tower only needs `hidden`."""

    def __init__(self, hidden: int) -> None:
        self.hidden = hidden
        self.vocab = 0
        self.eps = 1e-6


def _gemm(lg: LayerGraph, act, name: str, rows: int, nt: bool = False):
    """y(rows, tokens) = act(K, tokens) . weight(rows, K)^T  (nt=False: checkpoint order)."""
    w = lg.input(name, (rows, act.shape[0]), F32)
    return lg.gemm(act, w, rows, nt=nt)


def _node1(lg: LayerGraph, guid: str, act, shape, params: bytes = b""):
    out = lg.tensor(shape, F32)
    lg.node(guid, [act], [out], params)
    return out


def _bias(lg: LayerGraph, act, name: str, rows: int, tokens: int):
    """Add the layer's bias (per row) to every column."""
    b = lg.input(name, (rows,), F32)
    out = lg.tensor((rows, tokens), F32)
    lg.node("rg_bias_f32", [act, b], [out])
    return out


def _resid_bias(lg: LayerGraph, x, m, name: str, rows: int, tokens: int):
    """x + m + bias[row] in one node, so a residual costs one TPC pass instead of two."""
    b = lg.input(name, (rows,), F32)
    out = lg.tensor((rows, tokens), F32)
    lg.node("rg_resid_bias_f32", [x, m, b], [out])
    return out


def _rms(lg: LayerGraph, act, name: str, hidden: int, tokens: int):
    """RMSNorm: `rg_ml4_norm_f32` mode 0, `y = x * rsqrt(mean x^2 + eps) * w`.

    The reference's RMSNorm subtracts no mean and has no bias, which is mode 0 exactly. Mode 1
    (LayerNorm) is the branch that reads the third tensor, so passing the weight there is inert.
    """
    w = lg.input(name, (hidden,), F32)
    out = lg.tensor((hidden, tokens), F32)
    lg.node("rg_ml4_norm_f32", [act, w, w], [out], struct.pack("fi", 1e-6, 0))
    return out


def _add(lg: LayerGraph, a, b, hidden: int, tokens: int):
    out = lg.tensor((hidden, tokens), F32)
    lg.node("rg_add_f32", [a, b], [out])
    return out


def _rope(lg: LayerGraph, act, cos, sin, shape):
    """Axial vision rope on q or k: y = x*cos + rotate_half(x)*sin, per token."""
    out = lg.tensor(shape, F32)
    lg.node("rg_rope_vision_f32", [act, cos, sin], [out])
    return out


def _copy(lg: LayerGraph, act, shape, tokens: int):
    """Hand a pooled tensor back through a bound output, so the harness can read it."""
    out = lg.input("out", shape, F32)
    lg.node("rg_add_f32", [act, lg.input("zeros", shape, F32)], [out])
    return out


def token_grid(n_h: int, n_w: int, downsample: int = 3) -> tuple[int, int, int]:
    """The aligner's output grid and its token count: ceil(n_h/3) x ceil(n_w/3)."""
    cells_h = -(-n_h // downsample)
    cells_w = -(-n_w // downsample)
    return cells_h, cells_w, cells_h * cells_w


def vision_graph(device, config, n_h: int, n_w: int, stage: str = "full") -> LayerGraph:
    """Build the tower for one patch grid. ``stage`` selects a single tap (see the module doc).

    Stages, each writing to the bound ``out`` tensor: ``embed`` (patch GEMM plus bias), ``norm1``
    (block 0's first norm), ``q0``/``k0`` (block 0's head 0 after the rope), ``scores`` (block 0
    head 0's softmax output), ``o0`` (head 0's value product), ``attn`` (block 0's attention
    before the residual), ``block0`` (block 0 whole), ``blocks`` (all 32), ``norm`` (the final
    RMSNorm), ``aligner`` (the gather before w1). ``full`` writes ``outb``.
    """
    hidden, heads, depth = config.hidden, config.heads, config.depth
    inter, out_hidden = config.intermediate, config.out_hidden
    head_dim = config.head_dim
    patches = n_h * n_w
    cells_h, cells_w, merged = token_grid(n_h, n_w, config.downsample)
    tag = os.environ.get("VISION_TAG", "")
    lg = LayerGraph(
        device, f"ds41_vision_H{n_h}W{n_w}_{stage}{tag}", _Dims(hidden), patches
    )

    # ---- patch embed: one GEMM (3*14*14 -> 1024) plus its bias
    pix = lg.input("pix", (config.patch_features, patches), F32)
    x = _bias(
        lg, _gemm(lg, pix, "patch_embed", hidden), "patch_embed.bias", hidden, patches
    )
    if stage == "embed":
        _copy(lg, x, (hidden, patches), patches)
        return lg

    # the rope's tables, per token, in the kernel's lane layout
    cos = lg.input("rope_cos", (PADDED, patches), F32)
    sin = lg.input("rope_sin", (PADDED, patches), F32)

    for i in range(depth):
        a = _rms(lg, x, f"l{i}.norm1", hidden, patches)
        if stage == "norm1":
            _copy(lg, a, (hidden, patches), patches)
            return lg
        proj = None
        for hd in range(heads):
            q = _bias(
                lg,
                _gemm(lg, a, f"l{i}.q{hd}", PADDED),
                f"l{i}.q{hd}.bias",
                PADDED,
                patches,
            )
            k = _bias(
                lg,
                _gemm(lg, a, f"l{i}.k{hd}", PADDED),
                f"l{i}.k{hd}.bias",
                PADDED,
                patches,
            )
            v = _bias(
                lg,
                _gemm(lg, a, f"l{i}.v{hd}", head_dim),
                f"l{i}.v{hd}.bias",
                head_dim,
                patches,
            )
            q = _rope(lg, q, cos, sin, (PADDED, patches))
            k = _rope(lg, k, cos, sin, (PADDED, patches))
            if i == 0 and hd == 0 and stage in ("q0", "k0"):
                _copy(lg, q if stage == "q0" else k, (PADDED, patches), patches)
                return lg
            s = lg.gemm(q, k, patches, nt=True)  # (keys, queries)
            # the key count is n_h*n_w, which is a multiple of 64 only by accident, and a 64-lane
            # reduction over the tensor's dim 0 would let phantom zero lanes into the denominator
            # (`softmax_rows_n.c` masks them)
            p = _node1(
                lg,
                "rg_softmax_rows_n_f32",
                s,
                (patches, patches),
                struct.pack("i", patches),
            )
            if i == 0 and hd == 0 and stage == "scores":
                _copy(lg, p, (patches, patches), patches)
                return lg
            o = lg.gemm(p, v, head_dim, nt=False)  # (head_dim, queries)
            if i == 0 and hd == 0 and stage == "o0":
                _copy(lg, o, (head_dim, patches), patches)
                return lg
            head = _gemm(lg, o, f"l{i}.wo{hd}", hidden)  # (hidden, queries)
            proj = head if proj is None else _add(lg, proj, head, hidden, patches)
        if i == 0 and stage == "attn":
            _copy(lg, proj, (hidden, patches), patches)
            return lg
        x = _resid_bias(lg, x, proj, f"l{i}.wo.bias", hidden, patches)

        m = _rms(lg, x, f"l{i}.norm2", hidden, patches)
        # the reference's MLP has no bias on either projection: `w1 = Linear(dim, 2*inter,
        # bias=False)` and `w2 = Linear(inter, dim, bias=False)`, and the checkpoint has no
        # `mlp.w1.bias` / `mlp.w2.bias` tensors at all
        g = _gemm(lg, m, f"l{i}.mlp.w1", 2 * inter)
        # silu(gate) * up: the reference's `w1(x).chunk(2, -1)`, so the gate is the first half
        a2 = _node1(lg, "rg_silu_mul_f32", g, (inter, patches))
        x = _add(lg, x, _gemm(lg, a2, f"l{i}.mlp.w2", hidden), hidden, patches)

    if stage == "block0":
        _copy(lg, x, (hidden, patches), patches)
        return lg
    if stage == "blocks":
        _copy(lg, x, (hidden, patches), patches)
        return lg

    # ---- final norm, then the 3x3 aligner
    x = _rms(lg, x, "norm", hidden, patches)
    if stage == "norm":
        _copy(lg, x, (hidden, patches), patches)
        return lg
    # (hidden, patches) -> (9 * hidden, merged): the reference's F.unfold over the zero-padded
    # feature grid, channel-major, so input lane c*9 + j is channel c of window patch j
    m9 = lg.tensor((hidden * 9, merged), F32)
    lg.node("rg_merge9_f32", [x], [m9], struct.pack("iii", n_w, n_h, cells_w))
    if stage == "aligner":
        _copy(lg, m9, (hidden * 9, merged), merged)
        return lg
    a = _bias(
        lg,
        _gemm(lg, m9, "aligner.w1", out_hidden),
        "aligner.w1.bias",
        out_hidden,
        merged,
    )
    a = _node1(lg, "rg_gelu_tanh_f32", a, (out_hidden, merged))
    y = _gemm(lg, a, "aligner.w2", out_hidden)
    out = lg.input("outb", (out_hidden, merged), F32)
    lg.node("rg_bias_f32", [y, lg.input("aligner.w2.bias", (out_hidden,), F32)], [out])
    lg.out = out
    return lg
