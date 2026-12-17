"""`rg_splice_f32` at the REAL serving shape and binding: the graph is compiled for T=512 (the
bucket a 198-token prefill row runs), but `img` is BOUND to the model's (H, 2048) buffer, and a
multi-row step packs its rows' features at offsets 0/184/368/552 - i.e. past the compiled T.

Every column is checked: if the kernel leaves span columns unwritten when `off + count > T`,
that is the 4-row bug.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

H = 5120
T = 512  # the compiled shape (the prefill bucket)
IMG_T = 2048  # the model's `img` buffer, which serving binds to the (H, T) tensor
COUNT, FIRST = 184, 2


def compile_splice(device, tmp_path):
    from resin_models_gaudi.deepseek_v41.layers import MAX_SPANS
    from resin_models_gaudi.synapse.graph import Graph, RecipeCache
    from resin_models_gaudi.synapse.runtime import F32, I32

    graph = Graph(device, "test_splice_real")
    graph.input("x", (H, T), F32)
    # the real graph declares `img` at the model buffer's width, not the bucket's
    graph.input("img", (H, IMG_T), F32)
    graph.input("span", (3 * (MAX_SPANS + 1),), I32)
    graph.input("y", (H, T), F32)
    graph.node(
        "rg_splice_f32",
        [graph.tensors[n] for n in ("x", "img", "span")],
        [graph.tensors["y"]],
    )
    return RecipeCache(device, tmp_path).compile(graph)


def run(device, recipe, x, img, spans):
    bufs = {}
    arrays = {
        "x": np.ascontiguousarray(x.T, np.float32),
        "img": np.ascontiguousarray(img.T, np.float32),  # (IMG_T, H) on the host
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


@pytest.mark.parametrize("off", [0, 184, 368, 552])
def test_the_real_shape_writes_every_span_column(device, tmp_path, off):
    recipe = compile_splice(device, tmp_path)
    rng = np.random.default_rng(11)
    x = rng.standard_normal((H, T), np.float32)
    img = np.zeros((H, IMG_T), np.float32)
    block = rng.standard_normal((H, COUNT), np.float32)
    img[:, off : off + COUNT] = block
    y = run(device, recipe, x, img, table([(FIRST, COUNT, off)]))
    want = x.copy()
    want[:, FIRST : FIRST + COUNT] = block
    bad = [t for t in range(T) if not np.array_equal(y[:, t], want[:, t])]
    print(f"off {off} (span needs columns {off}..{off + COUNT} of a {T}-column tensor): "
          f"{len(bad)} wrong of {T}, first {bad[:8]}", flush=True)
    assert not bad, f"off {off}: {len(bad)} columns wrong, first {bad[:8]}"
