"""The CP4 combine's ROW ORDERS, on one card: GREEN on the sigma-order routed product, RED on a natural one.

`cp4_moe_add_graph` adds the reduce-scattered routed product (BF16) to the shared expert's product (`cp4_sh`,
BF16, in `even_odd_rows` order -- `fp8_gemm_bf16` writes tensor row j to output row j over a row-permuted
`sh_w2`). `rg_ds_xsum_b16_f32` loads BOTH through the bf16 widening, and that widening has ONE mapping: it
takes the even lanes of a bf16 load into v1 and the odd ones into v2 (`convert.bf16 all_lanes` -- the same
instruction for `convert_bfloat128_to_float128(x, SW_LINEAR)`, checked in the asm). It is therefore the
inverse of a SIGMA store (`pack_sigma`: stored[2i] = row i, stored[2i+1] = row 64+i), not of a natural one.

`ds_xcomb`'s BF16_OUT stores `pack_sigma`, and the bf16 reduce-scatter preserves the element order, so
`moe_recv` arrives in sigma order and the Y16 widening un-sigmas it into natural row order -- exactly like the
shared expert. A NATURAL-order bf16 routed product read through the same widening is un-permuted a second
time: the two terms keep their norms and lose only their cross term (the cos -0.0135 failure of the first CP4
combine). This test feeds both layouts and checks the graph's own source.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from test_ds41_kernels import Run, bf16_round


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


H, E, T, SEED = 5120, 384, 64, 20240611


def _natural_arm(device, dims, tokens):
    """The RED control: `cp4_moe_add_graph`'s kernel fed a NATURAL-order bf16 routed product.

    Same node, same recipe -- only the buffer's row order differs, which is exactly what the gate must see.
    """
    import struct

    from resin_models_gaudi.deepseek_v41.layers import LayerGraph
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32

    d, T = dims, tokens
    lg = LayerGraph(device, f"cp4_moe_add_natural_T{T}", d, T)
    H = d.hidden
    lg.node(
        "rg_ds_xsum_b16_f32",
        [
            lg.view(lg.input("cp4_moe_recv", (H, T), BF16), (H, 1, T)),
            lg.input("cp4_one_c", (H, d.experts), F32),
            lg.input("cp4_one_s", (1, T), F32),
            lg.input("cp4_identity", (64, T), I32),
            lg.input("cp4_one_w", (64, T), F32),
            lg.input("cp4_sh", (H, T), BF16),
            lg.input("cp4_sh_s", (1, T), F32),
        ],
        [lg.p_out()],
        struct.pack("i", 1),
    )
    return lg.g


def test_cp4_combine_row_orders(device, recipes):
    from resin_models_gaudi.deepseek_v41 import layers as L
    from resin_models_gaudi.deepseek_v41.weights import even_odd_rows

    rng = np.random.default_rng(SEED)
    eo = even_odd_rows(H)
    iv = np.argsort(eo)
    # SIGMA ORDER, BF16: `ds_xcomb`'s BF16_OUT stores `pack_sigma(a0, a1)` (stored[2i] = row i,
    # stored[2i+1] = row 64+i) and the bf16 reduce-scatter preserves the element order
    recv_nat = bf16_round(rng.standard_normal((H, T)).astype(np.float32))
    recv = bf16_round(recv_nat[eo])  # the buffer's layout, like `sh_raw`
    sh_nat = (0.5 * rng.standard_normal((H, T))).astype(np.float32)
    sh_raw = bf16_round(sh_nat[eo])  # the buffer's layout: stored row j holds natural row eo[j]
    shs = np.abs(rng.standard_normal((1, T))).astype(np.float32) * 0.01 + 0.01
    c = np.ones((H, E), np.float32)
    one_s = np.ones((1, T), np.float32)
    # A (64, T) TABLE IS DIM-0-CONTIGUOUS: route 0 of token t is at flat index 64*t, so `ident[0] = arange(T)`
    # writes flat 0..T-1, i.e. route 0 of token 0 and routes 0..T-2 of nothing. Built (T, 64) in numpy and let
    # `Run` hand over the same bytes, exactly as `_cp4_buffers` builds `moe_identity`/`moe_one_w`.
    ident = np.full((T, 64), -1, np.int32)
    ident[:, 0] = np.arange(T)
    one_w = np.zeros((T, 64), np.float32)
    one_w[:, 0] = 1.0

    dims = L.Dims(hidden=H, heads=64, head_dim=512, q_lora=1536, o_lora=1024, groups=8, expert=576,
                  experts=E, top=6, vocab=16160, eps=1e-20, hc_iters=20, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=4, gather_tokens=0)
    # THE UPLOAD CONVENTION, and it is the same one the (T, 64) tables above already follow: `Run` hands a
    # numpy array over as raw bytes, and a recipe tensor is DIM-0-CONTIGUOUS (flat index i + rows*t for a
    # (rows, T) tensor). So a (H, T) tensor takes a (T, H) numpy array -- the TRANSPOSE of the tensor's own
    # (row, col) view. Passing (H, T) scrambled every input: a permutation of a random matrix has exact norms
    # and cos ~0, i.e. the rel sqrt(2) / cos 0.00 every arm was showing (and the page-size gate too, whose
    # scramble changes with T). `got` comes back (T, H) from `Run` for the same reason, hence `got.T`.
    recv16 = (recv.view(np.uint32) >> 16).astype(np.uint16)
    sh16 = (sh_raw.view(np.uint32) >> 16).astype(np.uint16)
    inputs = {"cp4_moe_recv": np.ascontiguousarray(recv16.T),
              "cp4_sh": np.ascontiguousarray(sh16.T),
              "cp4_sh_s": shs, "cp4_one_c": c, "cp4_one_s": one_s, "cp4_identity": ident,
              "cp4_one_w": one_w}
    want = (recv_nat + bf16_round(sh_raw[iv]) * shs).astype(np.float64)

    # THE TWO TERMS ALONE, to name which one the kernel mishandles
    zero_sh = dict(inputs, cp4_sh=np.zeros((T, H), np.uint16))
    zero_y = dict(inputs, cp4_moe_recv=np.zeros((T, H), np.uint16))
    out = {}
    for name, graph in (("natural", _natural_arm(device, dims, T)),
                        ("sigma", L.cp4_moe_add_graph(device, dims, T)),
                        ("sigma/routed_only", L.cp4_moe_add_graph(device, dims, T)),
                        ("sigma/shared_only", L.cp4_moe_add_graph(device, dims, T)),
                        ("sigma/ones", L.cp4_moe_add_graph(device, dims, T))):
        run = Run(device, recipes, graph)
        ins = inputs
        if name == "natural":
            # the same routed product in NATURAL order: what the widening cannot read
            ins = dict(inputs, cp4_moe_recv=np.ascontiguousarray(
                (recv_nat.view(np.uint32) >> 16).astype(np.uint16).T))
        elif name.endswith("routed_only"):
            ins = zero_sh
        elif name.endswith("shared_only"):
            ins = zero_y
        elif name.endswith("ones"):
            ins = dict(inputs, cp4_moe_recv=np.full((T, H), 0x3F80, np.uint16),
                       cp4_sh=np.zeros((T, H), np.uint16))
        outs = [n for n in ("p_out", "X_out", "c_out") if n in run.recipe.persistent]
        got = run({k: v for k, v in ins.items() if k in run.recipe.persistent}, outs)["p_out"]
        # `Run` returns persistent tensors shape-reversed: p_out comes back (T, H)
        got = got.T.astype(np.float64)
        graph.destroy()
        ref = want
        if name.endswith("ones"):
            ref = np.ones((H, T), np.float64)
        elif name.endswith("routed_only"):
            ref = recv_nat.astype(np.float64)
        elif name.endswith("shared_only"):
            ref = (bf16_round(sh_raw[iv]) * shs).astype(np.float64)
        a, b = got.ravel(), ref.ravel()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        rel = float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))
        out[name] = (cos, rel)
        per_col = np.linalg.norm(got, axis=0)[:6]
        if name.endswith("ones"):
            print(f"    ones: sum {got.sum():.1f} (want {H * T}) uniq {np.unique(np.round(got, 4))[:6].tolist()} "
                  f"corner {np.round(got[:3, :3], 4).tolist()}")
        print(f"  {name:7s} |p_out| {np.linalg.norm(a):.4f} |want| {np.linalg.norm(b):.4f} "
              f"rel {rel:.3e} cos {cos:+.6f} col_norms {np.round(per_col, 2).tolist()}")

    assert out["natural"][0] < 0.9, (
        "a NATURAL-order bf16 routed product must scramble through the widening -- otherwise this gate "
        f"cannot see a row-order error (cos {out['natural'][0]:+.6f})"
    )
    # THE REGRESSION GATE, on the graph's own source: the routed product is stored in sigma order by
    # `ds_xcomb`'s BF16_OUT, so the combine is the ordinary Y16 arm and there is no natural-order bf16 kernel.
    import inspect

    src = inspect.getsource(L.cp4_moe_add_graph)
    assert "rg_ds_xsum_b16_f32" in src, "cp4_moe_add_graph must read the routed product with the Y16 widening"
    assert "xsum_b16n" not in src, (
        "there is no natural-order bf16 read: the widening has one mapping, so the product is stored in sigma "
        "order instead"
    )
    assert "cast_f32_to_bf16" not in src and "ds_cast" not in src
    assert out["sigma"][0] > 0.9999 and out["sigma"][1] < 1e-3, (
        f"the combine must reproduce routed + sh*shs: cos {out['sigma'][0]:+.6f} rel {out['sigma'][1]:.3e}"
    )
    for part in ("routed_only", "shared_only"):
        cos, rel = out[f"sigma/{part}"]
        assert cos > 0.9999 and rel < 1e-3, f"{part}: cos {cos:+.6f} rel {rel:.3e}"
    assert out["sigma/ones"][0] > 0.9999, "a constant routed product must come back as 1.0 everywhere"
