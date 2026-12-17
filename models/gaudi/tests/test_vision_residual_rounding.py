"""The residual nodes make the reference's bf16 store: the GEMM's f32 output is rounded to bf16
**before** the add.

The reference is `x + attn` where `attn = Linear(o, wo, bias)` - a bf16 `Linear`, whose f32
accumulator is stored as bf16 - and the add is bf16. Feeding the f32 accumulator straight into the
add skips that rounding, 64 times an image. These tests pin it: over random values the two
candidates differ on many columns, and the kernel must match the rounding-first one.

RED on the unrounded version: `add_b16.c` used to add the f32 `b` directly, and
`resid_bias_b16.c` added `acc + bias` in f32 before one rounding.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

N, T = 128, 64


def bf16(x):
    from resin_models_gaudi.loading.convert import bf16_rne, bf16_to_f32

    return bf16_to_f32(bf16_rne(np.asarray(x, np.float32)))


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    try:
        opened = open_device(None)
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


def node(device, guid, inputs, out_shape, out_dtype, params=b""):
    """inputs: list of (name, shape, dtype, f32 logical values). Returns the output as f32."""
    from resin_models_gaudi.loading.convert import bf16_rne, bf16_to_f32
    from resin_models_gaudi.synapse.graph import Graph, RecipeCache
    from resin_models_gaudi.synapse.runtime import BF16, NUMPY_DTYPE

    graph = Graph(device, f"test_{guid}")
    for name, shape, dt, _ in inputs:
        graph.input(name, shape, dt)
    graph.input("y", out_shape, out_dtype)
    graph.node(guid, [graph.tensors[i[0]] for i in inputs], [graph.tensors["y"]], params)
    recipe = RecipeCache(device, tempfile.mkdtemp(prefix="vision-round-")).compile(graph)

    blocks, bind = [], {}
    try:

        def alloc(nbytes):
            base = device.malloc(max(nbytes, 256) + 4096)
            blocks.append(base)
            return base + (-base % 4096)

        for name, shape, dt, value in inputs:
            if dt == BF16:
                host = np.ascontiguousarray(bf16_rne(np.asarray(value, np.float32)).T)
            else:
                host = np.ascontiguousarray(np.asarray(value, np.float32).T)
            bind[name] = alloc(host.nbytes)
            device.h2d(bind[name], host)
        out = recipe.persistent["y"]
        bind["y"] = alloc(out.nbytes)
        recipe.bind_all(bind)
        recipe.launch()
        device.sync()
        got = device.d2h(bind["y"], (T, N), NUMPY_DTYPE[out.dtype])
        return (bf16_to_f32(got) if out.dtype == BF16 else got).T
    finally:
        for address in blocks:
            device.free(address)
        graph.destroy()


def test_add_b16_rounds_the_gemm_output_before_the_add(device):
    from resin_models_gaudi.synapse.runtime import BF16, F32

    rng = np.random.default_rng(3)
    a = bf16(rng.standard_normal((N, T)) * 2)
    b = (rng.standard_normal((N, T)) * 2).astype(np.float32)  # full mantissa: bf16(b) != b
    got = bf16(
        node(
            device,
            "rg_add_b16_f32",
            [("a", (N, T), BF16, a), ("b", (N, T), F32, b)],
            (N, T),
            BF16,
        )
    )
    round_first = bf16(a + bf16(b))
    no_round = bf16(a + b)
    assert np.abs(round_first - no_round).max() > 0, "the case cannot distinguish the two"
    assert np.array_equal(got, round_first), (
        f"the kernel does not round b first: {(got != round_first).sum()} elements differ"
    )


def test_resid_bias_b16_rounds_the_linear_output_before_the_residual(device):
    from resin_models_gaudi.synapse.runtime import BF16, F32

    rng = np.random.default_rng(4)
    x = bf16(rng.standard_normal((N, T)) * 2)
    m = (rng.standard_normal((N, T)) * 2).astype(np.float32)
    bias = bf16(rng.standard_normal(N) * 0.5)
    got = bf16(
        node(
            device,
            "rg_resid_bias_b16_f32",
            [("x", (N, T), BF16, x), ("m", (N, T), F32, m), ("b", (N,), BF16, bias)],
            (N, T),
            BF16,
        )
    )
    # the reference: bf16(x + bf16(acc + bias)) - the Linear's store, then the bf16 residual add
    round_first = bf16(x + bf16(m + bias[:, None]))
    no_round = bf16(x + m + bias[:, None])
    assert np.abs(round_first - no_round).max() > 0, "the case cannot distinguish the two"
    assert np.array_equal(got, round_first), (
        f"the kernel does not store the Linear's output first: "
        f"{(got != round_first).sum()} elements differ"
    )
