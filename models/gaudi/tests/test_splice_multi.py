"""`rg_splice_f32`: several image spans in one chunk, packed features, the span table.

The kernel takes a flat (3 * (S_MAX + 1),) table - [nspans, 0, 0], then [first, count, off] per
span - and a packed (hidden, T) feature block, and writes each spliced column from `img[:, off + t -
first]`, every other column from `x`. Two images with text between them, a span at the chunk's
edge, and a one-column span are the cases that break a one-span kernel or a mis-packed offset.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

H, T = 128, 64


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    try:
        opened = open_device(None)
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


def compile_splice(device, tmp_path):
    from resin_models_gaudi.deepseek_v41.layers import MAX_SPANS
    from resin_models_gaudi.synapse.graph import Graph, RecipeCache
    from resin_models_gaudi.synapse.runtime import F32, I32

    graph = Graph(device, "test_splice_multi")
    graph.input("x", (H, T), F32)
    graph.input("img", (H, T), F32)
    graph.input("span", (3 * (MAX_SPANS + 1),), I32)
    graph.input("y", (H, T), F32)
    graph.node(
        "rg_splice_f32",
        [graph.tensors[n] for n in ("x", "img", "span")],
        [graph.tensors["y"]],
    )
    return RecipeCache(device, tmp_path).compile(graph)


def run(device, recipe, x, img, spans):
    """x, img as logical (H, T); spans as [(first, count, off)]; returns y as (H, T)."""

    bufs = {}
    arrays = {
        "x": np.ascontiguousarray(x.T, np.float32),  # device (H, T) takes (T, H)
        "img": np.ascontiguousarray(img.T, np.float32),
        "span": np.ascontiguousarray(spans, np.int32),
    }
    try:
        for name, array in arrays.items():
            bufs[name] = device.malloc(max(array.nbytes, 256))
            device.h2d(bufs[name], array)
        bufs["y"] = device.malloc(H * T * 4)
        recipe.bind_all(bufs)
        recipe.launch()
        device.sync()
        return device.d2h(bufs["y"], (T, H), np.float32).T
    finally:
        for address in bufs.values():
            device.free(address)


def table(spans):
    from resin_models_gaudi.deepseek_v41.layers import MAX_SPANS

    out = np.zeros(3 * (MAX_SPANS + 1), np.int32)
    out[0] = len(spans)
    for i, span in enumerate(spans):
        out[3 * (i + 1) : 3 * (i + 2)] = span
    return out


def test_two_images_with_text_between(device, tmp_path):
    recipe = compile_splice(device, tmp_path)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((H, T), np.float32)
    img = np.zeros((H, T), np.float32)
    a, b = (
        rng.standard_normal((H, 10), np.float32),
        rng.standard_normal((H, 7), np.float32),
    )
    img[:, :10] = a  # packed: span 0 at off 0
    img[:, 10:17] = b  # span 1 at off 10
    spans = [(3, 10, 0), (40, 7, 10)]
    y = run(device, recipe, x, img, table(spans))
    want = x.copy()
    want[:, 3:13] = a
    want[:, 40:47] = b
    assert np.array_equal(y[:, 3:13], a)
    assert np.array_equal(y[:, 40:47], b)
    untouched = np.ones(T, bool)
    untouched[3:13] = untouched[40:47] = False
    assert np.array_equal(y[:, untouched], x[:, untouched])


def test_span_at_the_chunk_edge_and_a_single_column(device, tmp_path):
    recipe = compile_splice(device, tmp_path)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((H, T), np.float32)
    img = np.zeros((H, T), np.float32)
    tail, one = (
        rng.standard_normal((H, 5), np.float32),
        rng.standard_normal((H, 1), np.float32),
    )
    img[:, :5] = tail
    img[:, 5:6] = one
    y = run(device, recipe, x, img, table([(T - 5, 5, 0), (0, 1, 5)]))
    assert np.array_equal(y[:, T - 5 :], tail)
    assert np.array_equal(y[:, 0], one[:, 0])
    assert np.array_equal(y[:, 1 : T - 5], x[:, 1 : T - 5])


def test_no_splices_copies(device, tmp_path):
    recipe = compile_splice(device, tmp_path)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((H, T), np.float32)
    y = run(device, recipe, x, np.zeros((H, T), np.float32), table([]))
    assert np.array_equal(y, x)
