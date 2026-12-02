"""DeepSeek-V4.1 fp4 store: both of `ds_store_f4`'s scale bytes must stay finite on the device.

One file, two bytes, one defect class -- a scale byte the device decodes as inf/NaN, written into a page
of the **shared** arena that every later request reusing the block decodes. #8's spread had exactly that
shape: a poisoned page, and every request that landed on it collapsing to token 0.

**Index (E8M0).** The index scale is `ee + 127` and it was not clamped, while the latent's E4M3 scale
right above it was. The two bytes are not interchangeable: an inf or NaN row max has exponent byte 255,
so `ee = 128` and the store wrote **255**, the E8M0 NaN code. 253 and 254 are no better -- multiplied by
the largest e2m1 code (6) they decode to 5.1e38 and 1.0e39, past f32's 3.4e38 -- so the clamp is 252,
where 6 * 2^(252-127) = 2.55e38 still decodes finite.

**Latent (E4M3).** `e4m3_scale_byte` clamped at `0x7E`, which is 448 by the OCP reading -- but the
device's e4m3fn decodes the whole E=15 bin (**0x78..0x7E** and 0xF8..0xFE) as +/-inf/NaN (manual ch3
SS3.4, MEASURED), so an inf row max wrote a NaN scale byte into the shared fp4 arena. The clamp is now
**0x77** (240, the largest byte that is finite on the device), which is also what the latent gather's
contract assumes.

The latent scale is read back as one byte here on purpose: it IS one byte on the device (a 32-group
e2m1 scale), so unlike an f32 scale word there is no byte-0 dead zone to trip over.

usage: pytest models/gaudi/tests/test_ds41_store_scales.py -q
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

PR, NB, T = 1024, 16, 1
CMP_PAGE_ROWS = 80  # ds_store_f4.c: the index page starts 80 rows above the latent page


def store(device, recipes, *, lat=None, ix=None, rows=None):
    """One launch of the fp4 store; returns the whole arena as (NB, PR, 512) bytes."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F32, I32, U8

    g = Graph(device, "t_ds41_store_scales")
    at = g.input("arena", (512, PR, NB), U8)
    g.node(
        "rg_ds_store_f4_f32",
        [
            at,
            g.input("rows", (8, T), I32),
            g.input("lat", (512, T), F32),
            g.input("ix", (128, T), F32),
        ],
        [g.input("sink", (64, 1), I32)],
    )
    arrays = {
        "arena": np.zeros((NB, PR, 512), np.uint8),
        "sink": np.zeros((1, 64), np.int32),
        "rows": np.zeros((T, 8), np.int32) if rows is None else rows,
        "lat": np.zeros((T, 512), np.float32) if lat is None else lat,
        "ix": np.zeros((T, 128), np.float32) if ix is None else ix,
    }
    addr = {}
    recipe = recipes.compile(g)
    try:
        for name, a in arrays.items():
            addr[name] = device.malloc(max(a.nbytes, 256))
            device.h2d(addr[name], np.ascontiguousarray(a))
            recipe.bind(name, addr[name])
        recipe.launch()
        device.sync()
        arena = device.d2h(addr["arena"], (NB, PR, 512), np.uint8)
    finally:
        for a in addr.values():
            device.free(a)
        g.destroy()
    return arena


@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_index_scale_is_never_a_nan_byte(device, recipes, bad):
    """A non-finite index key must not write an E8M0 0xFF (NaN) scale byte into the arena."""
    e = 0
    ix = np.zeros((T, 128), np.float32)
    ix[0, 0] = bad
    arena = store(device, recipes, ix=ix, rows=np.array([[0, e] + [0] * 6], np.int32))
    ix0 = CMP_PAGE_ROWS  # lat row 0 -> the index page 80 rows above it
    got = [int(arena[0, ix0 + 16, 4 * e + 2 * b]) for b in (0, 1)]
    print(f"\nindex key {bad!r}: scale bytes {got}", flush=True)
    assert 255 not in got, (
        f"an index key of {bad} wrote an E8M0 0xFF (NaN) scale byte into the arena: {got}"
    )
    assert all(b <= 252 for b in got), (
        f"an index key of {bad} wrote a scale byte above 252, whose decode (code 6 x 2^(b-127)) "
        f"overflows f32: {got}"
    )


@pytest.mark.parametrize("bad", [np.inf, np.nan], ids=["inf", "nan"])
def test_latent_scale_stays_finite_for_a_non_finite_row(device, recipes, bad):
    """The latent path's E4M3 scale must land on a byte the device decodes as finite (<= 0x77)."""
    lat = np.zeros((T, 512), np.float32)
    lat[0, 0] = bad
    # lat row 0, entry 0: its 512 codes go to row 0 and its 32 group scale bytes to row 64
    # (ds_store_f4.c: `sc = {(e & 7) * 32, ROW(lat0 + 64 + (e >> 3))}`), so the first group's scale byte
    # is (row 64, byte 0)
    arena = store(device, recipes, lat=lat, rows=np.array([[0, 0, 0, 1, 0, 0, 0, 0]], np.int32))
    byte = int(arena[0, 64, 0])
    print(f"\nlatent row max {bad!r}: scale byte {byte:#04x}", flush=True)
    assert not (0x78 <= byte <= 0x7E) and byte != 0xFF, (
        f"a latent row max of {bad} wrote scale byte {byte:#04x}, which the device decodes as "
        f"inf/NaN (the E=15 bin is 0x78..0x7E)"
    )
    assert byte <= 0x77, f"a latent row max of {bad} wrote scale byte {byte:#04x}, above 0x77"
