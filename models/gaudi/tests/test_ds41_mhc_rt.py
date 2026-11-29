"""Gate for the mHC `rt` producer: bit-exact `mix` and `rt` against the TPC branch, plus a RED arm.

The change: `site()` currently takes the TPC `rg_mhc_mix_f32` at `residual=False` sites ONLY because that
kernel produces `rt` as a side output. With a standalone `rg_mhc_rt_f32`, those sites can take the `gemm`
branch that already runs on the `_rt is not None` sites, moving `mixT = fn . X` from the TPC (~1 TFLOP/s) to
the MME. Worth ~74 ms of a 1 464 ms union (5.1 %).

THREE ARMS, and the third one is where this gate had to be redesigned:

  1. `mix` bit-exact: TPC (`rg_mhc_mix_f32`) vs MME (`gemm`) on the same `fn`, `X`.
  2. `rt` bit-exact: TPC's side output vs the new `rg_mhc_rt_f32` on the same `X`.
  3. RED. **The obvious form -- "perturb rt and require mix to change" -- CANNOT FAIL**, because in the new
     path `mix = fn . X` and `rt` is not an input to it. A gate that cannot fail is decoration (manual ch 9).
     The detector that can fail is one node downstream: `rt` is consumed by `rg_mhc_coef_f32` alongside
     `mix`, so perturbing `rt` must change `coef`. That is the arm written here, and it catches the failure
     this change can actually have -- a wrong `rt` silently shifting every mHC coefficient.

Needs a card; skips without one. Run with the kernel in `kernels/` (it is validated out-of-tree first).
"""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.synapse.runtime import F32

T, NS, H = 256, 4, 128          # tokens, streams, hidden (small: the gate is arithmetic, not throughput)
K = NS * H


def _dims():
    return L.Dims(hidden=H, heads=2, head_dim=512, q_lora=64, o_lora=64, groups=1, expert=64,
                  experts=4, top=2, vocab=1024, eps=1e-20, hc_iters=2, hc_eps=1e-6, limit=10.0,
                  route_scale=1.5, ranks=1)


@pytest.fixture(scope="module")
def dev():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def cache(dev, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(dev, tmp_path_factory.mktemp("recipes"))


def _up(device, a):
    a = np.ascontiguousarray(a)
    addr = device.malloc(max(int(a.nbytes), 256))
    device.h2d(addr, a)
    return addr


def _run(device, cache, graph, binds):
    rc = cache.compile(graph)
    for n in rc.persistent:
        rc.bind(n, binds[n])
    rc.launch()
    device.sync()


def _tpc_graph(device, eps):
    """The shipping branch: one node producing both mix and rt."""
    lg = L.LayerGraph(device, f"tpc_eps{eps:.0e}", _dims(), T)
    lg.g.node(
        "rg_mhc_mix_f32",
        [lg.input("fn", (K, 32), F32), lg.input("X", (K, T), F32)],
        [lg.input("mix", (T, 32), F32), lg.input("rt", (64, T), F32)],
        struct.pack("f", eps),
    )
    return lg.g


def _new_graph(device):
    """The proposed branch: rt from its own kernel, mix from the MME gemm."""
    lg = L.LayerGraph(device, "rt_then_gemm", _dims(), T)
    fn, X = lg.input("fn", (K, 32), F32), lg.input("X", (K, T), F32)
    rt = lg.input("rt", (64, T), F32)
    lg.g.node("rg_mhc_rt_f32", [X], [rt], struct.pack("f", 1e-6))
    mix = lg.input("mix", (T, 32), F32)
    lg.g.node("gemm", [fn, X], [mix], L.GEMM_NT)
    return lg.g


def _coef_graph(device):
    """One node downstream of both, so the RED arm has something that CAN move when rt moves."""
    lg = L.LayerGraph(device, "coef", _dims(), T)
    lg.g.node(
        "rg_mhc_coef_f32",
        [lg.input("mix", (T, 32), F32), lg.input("rt", (64, T), F32),
         lg.input("base", (24,), F32), lg.input("scale", (3,), F32)],
        [lg.input("coef", (T, 24), F32)],
        struct.pack("if", 2, 1e-6),
    )
    return lg.g


def test_mix_and_rt_are_bit_exact_against_the_tpc_branch(dev, cache):
    rng = np.random.default_rng(7)
    X = (rng.standard_normal((K, T)) * 1.5).astype(np.float32)
    fn = (rng.standard_normal((K, 32)) * 0.05).astype(np.float32)
    aX, afn = _up(dev, X), _up(dev, fn)
    eps = 1e-6

    m_t, r_t = _up(dev, np.zeros((T, 32), np.float32)), _up(dev, np.zeros((64, T), np.float32))
    _run(dev, cache, _tpc_graph(dev, eps), {"fn": afn, "X": aX, "mix": m_t, "rt": r_t})
    m_n, r_n = _up(dev, np.zeros((T, 32), np.float32)), _up(dev, np.zeros((64, T), np.float32))
    _run(dev, cache, _new_graph(dev), {"fn": afn, "X": aX, "mix": m_n, "rt": r_n})

    mix_t = dev.d2h(m_t, (T, 32), np.float32)
    mix_n = dev.d2h(m_n, (T, 32), np.float32)
    rt_t = dev.d2h(r_t, (64, T), np.float32)
    rt_n = dev.d2h(r_n, (64, T), np.float32)

    # the two products are the same arithmetic on the same operands, so the gate is exact
    assert np.array_equal(mix_t, mix_n), (
        f"mix is not bit-exact: {(mix_t != mix_n).sum()} of {mix_t.size} differ, "
        f"max |d| {np.abs(mix_t - mix_n).max():.3e}"
    )
    assert np.array_equal(rt_t, rt_n), (
        f"rt is not bit-exact: {(rt_t != rt_n).sum()} of {rt_t.size} differ, "
        f"max |d| {np.abs(rt_t - rt_n).max():.3e}"
    )
    # every lane of a column carries the same value (mhc_coef reads lane t of a 64-lane row)
    assert np.all(rt_n == rt_n[0:1, :]), "rt lanes within a column are not identical"


def test_the_gate_can_fail(dev, cache):
    """RED. `mix` is rt-independent by construction, so the perturbed-rt arm MUST be taken on `coef` -- the
    first node that reads both. If a wrong rt leaves coef unchanged, this gate cannot see the bug the change
    can actually have, and the change would be ungated."""
    rng = np.random.default_rng(11)
    X = (rng.standard_normal((K, T)) * 1.5).astype(np.float32)
    fn = (rng.standard_normal((K, 32)) * 0.05).astype(np.float32)
    aX, afn = _up(dev, X), _up(dev, fn)
    m, r = _up(dev, np.zeros((T, 32), np.float32)), _up(dev, np.zeros((64, T), np.float32))
    _run(dev, cache, _new_graph(dev), {"fn": afn, "X": aX, "mix": m, "rt": r})
    rt_ok = dev.d2h(r, (64, T), np.float32)

    base = _up(dev, np.zeros(24, np.float32))
    scale = _up(dev, np.ones(3, np.float32))
    c1 = _up(dev, np.zeros((T, 24), np.float32))
    _run(dev, cache, _coef_graph(dev), {"mix": m, "rt": r, "base": base, "scale": scale, "coef": c1})
    coef_ok = dev.d2h(c1, (T, 24), np.float32)

    # perturb rt by one part in a thousand: a wrong rms is exactly the failure mode being guarded
    r_bad = _up(dev, (rt_ok * np.float32(1.001)).astype(np.float32))
    c2 = _up(dev, np.zeros((T, 24), np.float32))
    _run(dev, cache, _coef_graph(dev), {"mix": m, "rt": r_bad, "base": base, "scale": scale, "coef": c2})
    coef_bad = dev.d2h(c2, (T, 24), np.float32)

    assert not np.array_equal(coef_ok, coef_bad), (
        "the gate cannot fail: a 0.1 % perturbation of rt left coef bit-identical, so no rt error downstream "
        "would ever be detected and this gate is decoration"
    )
