"""The DeepSeek-V4.1-Flash vision tower as a Synapse graph, on the card.

Companion to `vision.py` (the CPU oracle this is diffed against). Everything below runs on the
device: GEMMs on the MME, and our TPC kernels for what the stock library will not take
(`rg_ml4_norm_b16_f32` in its RMSNorm mode, `rg_softmax_heads_b16_f32`, `rg_rope_heads_b16_f32`,
`rg_gelu_tanh_b16_f32`, `rg_add_b16_f32`, `rg_bias_b16_f32`, `rg_resid_bias_b16_f32`,
`rg_merge9_b16_f32`, `rg_silu_mul_b16_f32`, `rg_round_b16_f32`).

Layout, from `layers.py`: activations are (features, tokens) with dim 0 contiguous, so host
arrays are bound feature-major. A checkpoint weight is (out, in); `prepare_vision` uploads its
transpose, (in, out), and `_gemm` takes exactly that: ``y(M, N) = x(K, N) . w(M, K)^T``.

Everything is bf16, because the checkpoint is bf16 and the reference computes in bf16: the GEMMs
take bf16 operands, and between them every activation is rounded to bf16 exactly where the
reference's own bf16 store rounds it. (`batch_gemm`, not the stock `gemm`: the latter wrote only
the last 128-row tile of its output for bf16 operands on this box, while the DS attention's
`batch_gemm` takes bf16 operands and writes f32 every step it serves.)

Attention is **batched over the head axis**, the way the DS decoder's slot attention is, which is
one GEMM per product for all 16 heads instead of 16 - and no per-head padding:

    qkv = gemm(a, Wqkv, 3*hidden) + b         (3*hidden, T), split into q | k | v
    q, k = rope(q), rope(k)                   every head at once: one 64-lane vector a head
    S   = batch_gemm(q, k, NT)                (keys, queries, heads): S[k, t, h] = q[:, t, h] . k[:, k, h]
    P   = softmax over the keys, per (query, head)
    O   = batch_gemm(P, v, NN)                (64, queries, heads)
    proj = permute(O) -> (hidden, T), gemm(Wo, hidden)   the heads concatenated, as the reference does

The rope is the reference's own `apply_rotary`: each head's two 32-lane halves rotate against each
other, with one axial angle table per token shared by every head. There is no lane permutation on
the host and no padding: a head is one whole 64-lane vector, which is why this form needs no
`pad_head`. The whole tower is one graph and one launch. `stage` exists so a single stage can be
read back and diffed on its own; "full" is the production path.
"""

from __future__ import annotations

import os
import struct

from resin_models_gaudi.common.layers import BF16, F32, GEMM_NN, GEMM_NT, LayerGraph

PADDED = 64  # a head's lanes: one whole f32 vector, two 32-lane rope halves


class _Dims:
    """LayerGraph wants the decoder's dims; the tower only needs `hidden`."""

    def __init__(self, hidden: int) -> None:
        self.hidden = hidden
        self.vocab = 0
        self.eps = 1e-6


def _gemm(lg: LayerGraph, act, name: str, rows: int, nt: bool = False):
    """y(rows, tokens) = act(K, tokens) . weight(rows, K)^T  (nt=False: checkpoint order)."""
    K, N = act.shape[0], act.shape[1]
    w = lg.input(name, (rows, K, 1), BF16)
    y = lg.tensor((rows, N, 1), F32)
    lg.node(
        "batch_gemm", [lg.reshape(act, (K, N, 1)), w], [y], GEMM_NT if nt else GEMM_NN
    )
    return lg.reshape(y, (rows, N))


def _node1(lg: LayerGraph, guid: str, act, shape, params: bytes = b""):
    out = lg.tensor(shape, BF16)
    lg.node(guid, [act], [out], params)
    return out


def _bias(lg: LayerGraph, act, name: str, rows: int, tokens: int):
    """Add the layer's bias (per row) to every column."""
    b = lg.input(name, (rows,), BF16)
    out = lg.tensor((rows, tokens), BF16)
    lg.node("rg_bias_b16_f32", [act, b], [out])  # act is the GEMM's f32 output
    return out


def _resid_bias(lg: LayerGraph, x, m, name: str, rows: int, tokens: int):
    """x + m + bias[row] in one node, so a residual costs one TPC pass instead of two."""
    b = lg.input(name, (rows,), BF16)
    out = lg.tensor((rows, tokens), BF16)
    lg.node("rg_resid_bias_b16_f32", [x, m, b], [out])  # m is a GEMM's f32 output
    return out


def _rms(lg: LayerGraph, act, name: str, hidden: int, tokens: int):
    """RMSNorm: `rg_ml4_norm_b16_f32` mode 0, `y = x * rsqrt(mean x^2 + eps) * w`.

    The reference's RMSNorm subtracts no mean and has no bias, which is mode 0 exactly. Mode 1
    (LayerNorm) is the branch that reads the third tensor, so passing the weight there is inert.
    """
    w = lg.input(name, (hidden,), BF16)
    out = lg.tensor((hidden, tokens), BF16)
    lg.node("rg_ml4_norm_b16_f32", [act, w, w], [out], struct.pack("fi", 1e-6, 0))
    return out


def _add(lg: LayerGraph, a, b, hidden: int, tokens: int):
    """``a + b``; ``b`` is a GEMM's f32 output and ``a`` the bf16 residual."""
    out = lg.tensor((hidden, tokens), BF16)
    lg.node("rg_add_b16_f32", [a, b], [out])
    return out


def _round(lg: LayerGraph, act, rows: int, tokens: int):
    """Round a GEMM's f32 output to bf16, where nothing else follows it to do so."""
    out = lg.tensor((rows, tokens), BF16)
    lg.node("rg_round_b16_f32", [act], [out])
    return out


def _rope(lg: LayerGraph, act, cos, sin, width: int, tokens: int):
    """Axial vision rope on every head: y = x*cos + rotate_half(x)*sin, per token and head."""
    out = lg.tensor((width, tokens), BF16)
    lg.node("rg_rope_heads_b16_f32", [act, cos, sin], [out])
    return out


def _copy(lg: LayerGraph, act, shape, tokens: int):
    """Hand a pooled tensor back through a bound output, so the harness can read it.

    The stock `memcpy`, not an add against zeros: our elementwise kernels write whole 128-lane
    vectors, and a 36-key column of a (36, T) tensor is followed by the next column, so a full
    vector store would run past it. A copy node has no such edge.
    """
    out = lg.input("out", shape, act.dtype)
    lg.node("memcpy", [act], [out])
    return out


def token_grid(n_h: int, n_w: int, downsample: int = 3) -> tuple[int, int, int]:
    """The aligner's output grid and its token count: ceil(n_h/3) x ceil(n_w/3)."""
    cells_h = -(-n_h // downsample)
    cells_w = -(-n_w // downsample)
    return cells_h, cells_w, cells_h * cells_w


def vision_graph(device, config, n_h: int, n_w: int, stage: str = "full") -> LayerGraph:
    """Build the tower for one patch grid. ``stage`` selects a single tap (see the module doc).

    Stages, each writing to the bound ``out`` tensor: ``embed`` (patch GEMM plus bias), ``norm1``
    (block 0's first norm), ``q0``/``k0``/``v0`` (block 0's head 0 after the rope / after the
    bias), ``scores`` (block 0 head 0's softmax output), ``o0`` (head 0's value product),
    ``head0`` (head 0's projection), ``attn`` (block 0's attention before the residual), ``block0``
    (block 0 whole), ``blocks`` (all 32), ``norm`` (the final RMSNorm), ``aligner`` (the gather
    before w1). ``full`` writes ``outb``.
    """
    hidden, heads = config.hidden, config.heads
    # VISION_DEPTH truncates the tower for a gate that wants the error per block count
    depth = int(os.environ.get("VISION_DEPTH", config.depth))
    # VISION_TAP_BLOCK moves the per-block taps (norm1, attn, mlp, block0) to another block, so a
    # gate can read an interior block's stages; the tap names stay the same
    tap = int(os.environ.get("VISION_TAP_BLOCK", 0))
    inter, out_hidden = config.intermediate, config.out_hidden
    head_dim = config.head_dim
    patches = n_h * n_w
    cells_h, cells_w, merged = token_grid(n_h, n_w, config.downsample)
    tag = os.environ.get("VISION_TAG", "")
    lg = LayerGraph(
        device, f"ds41_vision_H{n_h}W{n_w}_{stage}{tag}", _Dims(hidden), patches
    )

    # ---- patch embed: one GEMM (3*14*14 -> 1024) plus its bias
    pix = lg.input("pix", (config.patch_features, patches), BF16)
    x = _bias(
        lg, _gemm(lg, pix, "patch_embed", hidden), "patch_embed.bias", hidden, patches
    )
    if stage == "embed":
        _copy(lg, x, (hidden, patches), patches)
        return lg

    # the rope's tables, per token, one angle for each of a head's two 32-lane halves
    cos = lg.input("rope_cos", (PADDED, patches), F32)
    sin = lg.input("rope_sin", (PADDED, patches), F32)

    for i in range(depth):
        a = _rms(lg, x, f"l{i}.norm1", hidden, patches)
        if i == tap and stage == "norm1":
            _copy(lg, a, (hidden, patches), patches)
            return lg
        qkv = _bias(
            lg,
            _gemm(lg, a, f"l{i}.wqkv", 3 * hidden),
            f"l{i}.wqkv.bias",
            3 * hidden,
            patches,
        )
        q = lg.tensor((hidden, patches), BF16)
        k = lg.tensor((hidden, patches), BF16)
        v = lg.tensor((hidden, patches), BF16)
        lg.node("split", [qkv], [q, k, v], struct.pack("I", 0))
        if i == tap and stage == "v0":
            _copy(lg, v, (hidden, patches), patches)
            return lg
        q = _rope(lg, q, cos, sin, hidden, patches)
        k = _rope(lg, k, cos, sin, hidden, patches)
        if i == tap and stage in ("q0", "k0"):
            _copy(lg, q if stage == "q0" else k, (hidden, patches), patches)
            return lg
        # the head axis last, which is `batch_gemm`'s batch: a gather, not a reshape (a row of
        # the projection is a whole head, and a column of the batched tensor is one lane of one)
        qt = _node1(lg, "rg_split_heads_b16_f32", q, (head_dim, patches, heads))
        kt = _node1(lg, "rg_split_heads_b16_f32", k, (head_dim, patches, heads))
        vt = _node1(lg, "rg_split_heads_b16_f32", v, (head_dim, patches, heads))
        s = lg.tensor((patches, patches, heads), F32)  # (keys, queries, heads)
        lg.node("batch_gemm", [qt, kt], [s], GEMM_NT)
        p = lg.tensor((patches, patches, heads), BF16)
        lg.node("rg_softmax_heads_b16_f32", [s], [p], struct.pack("i", patches))
        if i == tap and stage == "scores":
            _copy(lg, p, (patches, patches, heads), patches)
            return lg
        o = lg.tensor((head_dim, patches, heads), F32)
        lg.node("batch_gemm", [p, vt], [o], GEMM_NN)
        if i == tap and stage == "o0":
            # the batched value product, as the GEMM wrote it: f32 (64, queries, heads)
            _copy(lg, o, (head_dim, patches, heads), patches)
            return lg
        # (64, T, heads) -> (hidden, T): the heads concatenated in order and rounded to bf16,
        # which is the layout `wo` expects (the reference's `out.transpose(0, 1).reshape(n, -1)`)
        concat = _node1(lg, "rg_join_heads_b16_f32", o, (hidden, patches))
        proj = _gemm(lg, concat, f"l{i}.wo", hidden)
        if i == tap and stage == "attn":
            _copy(lg, _round(lg, proj, hidden, patches), (hidden, patches), patches)
            return lg
        x = _resid_bias(lg, x, proj, f"l{i}.wo.bias", hidden, patches)

        m = _rms(lg, x, f"l{i}.norm2", hidden, patches)
        # the reference's MLP has no bias on either projection: `w1 = Linear(dim, 2*inter,
        # bias=False)` and `w2 = Linear(inter, dim, bias=False)`, and the checkpoint has no
        # `mlp.w1.bias` / `mlp.w2.bias` tensors at all
        g = _gemm(lg, m, f"l{i}.mlp.w1", 2 * inter)
        # silu(gate) * up: the reference's `w1(x).chunk(2, -1)`, so the gate is the first half
        a2 = _node1(lg, "rg_silu_mul_b16_f32", g, (inter, patches))
        if i == tap and stage == "silu":
            _copy(lg, a2, (inter, patches), patches)
            return lg
        mlp = _gemm(lg, a2, f"l{i}.mlp.w2", hidden)
        if i == tap and stage == "mlp":
            _copy(lg, _round(lg, mlp, hidden, patches), (hidden, patches), patches)
            return lg
        x = _add(lg, x, mlp, hidden, patches)
        if i == tap and stage == "block0":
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
    m9 = lg.tensor((hidden * 9, merged), BF16)
    lg.node("rg_merge9_b16_f32", [x], [m9], struct.pack("iii", n_w, n_h, cells_w))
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
    a = _node1(lg, "rg_gelu_tanh_b16_f32", a, (out_hidden, merged))
    y = _gemm(lg, a, "aligner.w2", out_hidden)
    out = lg.input("outb", (out_hidden, merged), BF16)
    lg.node(
        "rg_bias_b16_f32", [y, lg.input("aligner.w2.bias", (out_hidden,), BF16)], [out]
    )
    lg.out = out
    return lg
