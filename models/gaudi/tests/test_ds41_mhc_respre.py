"""mhc_respre8_p2 (the residual update + collapse in one kernel) == mhc_res + mhc_pre8_p2, byte for byte.

The decode step runs the mHC cluster at 80 sites (res -> pre8_p2 for the collapse; mixp/coef1 for the next
site's coefficients). `mhc_respre8_p2` fuses the first pair: it computes Xo_j = post_j*y + sum_i comb[i][j]*X_i
(mhc_res's arithmetic and summation order, y summed over NR rank slices), writes Xo, and collapses from those
Xo values with mhc_pre8_p2's own association. This gate is the differential one: same inputs through the two
separate kernels and through the fused one; every output byte must match (Xo, h16, h32, q, qs).
"""
from __future__ import annotations

import os
import struct

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.path.exists("/usr/include/habanalabs/synapse_api.h"), reason="needs SDK")

H = 512  # H % 256 == 0 (mhc_pre's Q8 quantize writes 256-element blocks)
EPS = 1e-20


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as e:
        pytest.skip(f"no card: {e}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def _up(device, a):
    addr = device.malloc(max(a.nbytes, 256))
    device.h2d(addr, np.ascontiguousarray(a))
    return addr


def _launch(device, recipes, g, bind):
    rec = recipes.compile(g)
    for n in rec.persistent:
        rec.bind(n, bind[n])
    rec.launch()
    device.sync()


def _case(device, recipes, T: int, NR: int, seed: int):
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F8, F32, I32

    rng = np.random.default_rng(seed + T * 13 + NR)
    X = rng.standard_normal((4 * H, T)).astype(np.float32)
    y = rng.standard_normal((H, T, NR)).astype(np.float32)
    coef = rng.standard_normal((T, 24)).astype(np.float32)
    w = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)

    b = {"X": _up(device, X), "y": _up(device, y), "c": _up(device, coef), "w": _up(device, w)}
    outs = {}
    for tag, shape, dt, npdt in (
        ("Xo", (4 * H, T), F32, np.float32),
        ("h16", (H, T), BF16, np.uint16),
        ("h32", (H, T), F32, np.float32),
        ("q", (H, T), F8, np.uint8),
        ("qs", (1, T), F32, np.float32),
    ):
        outs[tag] = (_up(device, np.zeros(shape, npdt)), shape, npdt)

    # the two separate kernels in one graph
    g1 = Graph(device, f"t_mhc_sep_{T}_{NR}")
    X_i, y_i = g1.input("X", (4 * H, T), F32), g1.input("p", (H, T, NR), F32)
    c_i, w_i = g1.input("c", (T, 24), F32), g1.input("w", (H,), F32)
    Xo1 = g1.input("X_out", (4 * H, T), F32)
    g1.node("rg_mhc_res_f32", [X_i, y_i, c_i], [Xo1])
    h16_1, h32_1 = g1.input("h16", (H, T), BF16), g1.input("h32", (H, T), F32)
    q_1, qs_1 = g1.input("q", (H, T), F8), g1.input("qs", (1, T), F32)
    g1.node("rg_mhc_pre8_p2_f32", [Xo1, c_i, w_i], [h16_1, h32_1, q_1, qs_1], struct.pack("fi", EPS, 0))
    b1 = {"X": b["X"], "p": b["y"], "c": b["c"], "w": b["w"],
          "X_out": outs["Xo"][0], "h16": outs["h16"][0], "h32": outs["h32"][0],
          "q": outs["q"][0], "qs": outs["qs"][0]}
    _launch(device, recipes, g1, b1)
    want = {k: device.d2h(v[0], v[1], v[2]).copy() for k, v in outs.items()}

    # the fused kernel (fresh output buffers)
    outs2 = {}
    for tag, shape, dt, npdt in (
        ("Xo", (4 * H, T), F32, np.float32),
        ("h16", (H, T), BF16, np.uint16),
        ("h32", (H, T), F32, np.float32),
        ("q", (H, T), F8, np.uint8),
        ("qs", (1, T), F32, np.float32),
    ):
        outs2[tag] = (_up(device, np.zeros(shape, npdt)), shape, npdt)
    g2 = Graph(device, f"t_mhc_fused_{T}_{NR}")
    X_i, y_i = g2.input("X", (4 * H, T), F32), g2.input("p", (H, T, NR), F32)
    c_i, w_i = g2.input("c", (T, 24), F32), g2.input("w", (H,), F32)
    Xo2 = g2.input("X_out", (4 * H, T), F32)
    h16_2, h32_2 = g2.input("h16", (H, T), BF16), g2.input("h32", (H, T), F32)
    q_2, qs_2 = g2.input("q", (H, T), F8), g2.input("qs", (1, T), F32)
    # THE OUTPUT ORDER IS THE KERNEL'S (h16, h32, q, qs, Xo): the residual is the LAST output. Declaring
    # [Xo, h16, ...] writes the residual into qs and the collapse into Xo -- the graph compiles and every
    # value is garbage, which is exactly how this test first failed.
    g2.node("rg_mhc_respre8_p2_f32", [X_i, y_i, c_i, w_i], [h16_2, h32_2, q_2, qs_2, Xo2],
            struct.pack("fi", EPS, 0))
    b2 = {"X": b["X"], "p": b["y"], "c": b["c"], "w": b["w"],
          "X_out": outs2["Xo"][0], "h16": outs2["h16"][0], "h32": outs2["h32"][0],
          "q": outs2["q"][0], "qs": outs2["qs"][0]}
    _launch(device, recipes, g2, b2)
    got = {k: device.d2h(v[0], v[1], v[2]).copy() for k, v in outs2.items()}
    for k in ("Xo", "h16", "h32", "q", "qs"):
        assert got[k].tobytes() == want[k].tobytes(), (
            k, "differs at", int(np.argmax(got[k].ravel() != want[k].ravel())),
            "got", got[k].ravel()[:6], "want", want[k].ravel()[:6])
    for g in (g1, g2):
        g.destroy()
    for a in set([*b.values(), *(v[0] for v in outs.values()), *(v[0] for v in outs2.values())]):
        device.free(a)


@pytest.mark.parametrize("T,NR", [(1, 1), (4, 1), (4, 4)], ids=["T1", "T4", "T4_NR4"])
def test_mhc_respre8_matches_the_two_kernels(device, recipes, T, NR):
    _case(device, recipes, T, NR, seed=7)


def test_mhc_respre8_final_head_mode(device, recipes):
    """mode = 1 (pre_s = 1/4, the final head mean) must match too."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F8, F32

    T, NR = 1, 1
    rng = np.random.default_rng(21)
    X = rng.standard_normal((4 * H, T)).astype(np.float32)
    y = rng.standard_normal((H, T, NR)).astype(np.float32)
    coef = rng.standard_normal((T, 24)).astype(np.float32)
    w = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    b = {"X": _up(device, X), "p": _up(device, y), "c": _up(device, coef), "w": _up(device, w)}
    res = []
    for mode, guid, ins_names in ((1, "sep", None), (1, "fused", None)):
        outs = {k: (_up(device, np.zeros(s, d)), s, d) for k, s, d in (
            ("Xo", (4 * H, T), np.float32), ("h16", (H, T), np.uint16), ("h32", (H, T), np.float32),
            ("q", (H, T), np.uint8), ("qs", (1, T), np.float32))}
        g = Graph(device, f"t_mhc_mode1_{guid}")
        X_i, y_i = g.input("X", (4 * H, T), F32), g.input("p", (H, T, NR), F32)
        c_i, w_i = g.input("c", (T, 24), F32), g.input("w", (H,), F32)
        Xo_i = g.input("X_out", (4 * H, T), F32)
        h16_i, h32_i = g.input("h16", (H, T), BF16), g.input("h32", (H, T), F32)
        q_i, qs_i = g.input("q", (H, T), F8), g.input("qs", (1, T), F32)
        if guid == "sep":
            g.node("rg_mhc_res_f32", [X_i, y_i, c_i], [Xo_i])
            g.node("rg_mhc_pre8_p2_f32", [Xo_i, c_i, w_i], [h16_i, h32_i, q_i, qs_i],
                   struct.pack("fi", EPS, 1))
        else:
            g.node("rg_mhc_respre8_p2_f32", [X_i, y_i, c_i, w_i], [h16_i, h32_i, q_i, qs_i, Xo_i],
                   struct.pack("fi", EPS, 1))
        bind = {"X": b["X"], "p": b["p"], "c": b["c"], "w": b["w"], "X_out": outs["Xo"][0],
                "h16": outs["h16"][0], "h32": outs["h32"][0], "q": outs["q"][0], "qs": outs["qs"][0]}
        _launch(device, recipes, g, bind)
        res.append({k: device.d2h(v[0], v[1], v[2]).copy() for k, v in outs.items()})
        g.destroy()
        for a in set([*outs.values()]):
            device.free(a[0])
    for k in ("Xo", "h16", "h32", "q", "qs"):
        assert res[0][k].tobytes() == res[1][k].tobytes(), k
    for a in b.values():
        device.free(a)
