"""`rg_softmax_rows_n_f32`: softmax over a ragged key count, against numpy - and RED on the
plain `rg_softmax_rows_f32`, whose 64-lane loads let the phantom keys past the last real one into
the denominator. The 2-D form both vision towers use: (keys, queries) f32 in and out.
"""

from __future__ import annotations

import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

T = 37  # queries: ragged too, so the tail store's neighbour is another column


def compile_softmax(device, tmp_path, guid):
    from resin_models_gaudi.synapse.graph import Graph, RecipeCache
    from resin_models_gaudi.synapse.runtime import F32

    graph = Graph(device, f"test_{guid}_{T}")
    graph.input("x", (T, T), F32)
    graph.input("y", (T, T), F32)
    graph.node(guid, [graph.tensors["x"]], [graph.tensors["y"]], struct.pack("i", T))
    return RecipeCache(device, tmp_path).compile(graph)


def run(device, recipe, x):
    bx = device.malloc(x.nbytes + 256)
    by = device.malloc(x.nbytes + 256)
    try:
        device.h2d(bx, np.ascontiguousarray(x.T, np.float32))  # device (n, T) takes (T, n)
        recipe.bind_all({"x": bx, "y": by})
        recipe.launch()
        device.sync()
        return device.d2h(by, (T, T), np.float32).T
    finally:
        device.free(bx)
        device.free(by)


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    try:
        opened = open_device(None)
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


def test_ragged_key_count_matches_numpy(device, tmp_path):
    recipe = compile_softmax(device, tmp_path, "rg_softmax_rows_n_f32")
    rng = np.random.default_rng(9)
    # a column with all-negative logits: the phantom lanes' exp(0 - max) would dominate the
    # denominator, which is the case the plain kernel gets wrong
    x = rng.standard_normal((T, T)).astype(np.float32) - 3.0
    got = run(device, recipe, x)
    want = np.exp(x - x.max(0, keepdims=True))
    want /= want.sum(0, keepdims=True)
    assert np.abs(got - want).max() / np.abs(want).max() < 1e-5
    assert np.allclose(got.sum(0), 1.0, atol=1e-5)


def test_the_plain_kernel_is_wrong_on_a_ragged_count(device, tmp_path):
    """The RED control: `rg_softmax_rows_f32` on 37 keys is off by the phantom lanes' mass, and
    a neighbouring column's tail store corrupts it further. If this ever passes, the warning on
    `softmax_rows.c` is stale."""
    recipe = compile_softmax(device, tmp_path, "rg_softmax_rows_f32")
    rng = np.random.default_rng(9)
    x = rng.standard_normal((T, T)).astype(np.float32) - 3.0
    got = run(device, recipe, x)
    want = np.exp(x - x.max(0, keepdims=True))
    want /= want.sum(0, keepdims=True)
    assert np.abs(got - want).max() / np.abs(want).max() > 1e-2
