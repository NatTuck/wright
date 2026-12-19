"""One-card RED->GREEN gate for CP4 per-slice window publication (the 16-BOS / `id 0` collapse).

CP4 stages each slice's window KV in `win_lin` and reuses that ONE five-page buffer for every slice on the
rank. Before the fix, only the round's final page was published to the arena (`publish_copies` from
`win_src`), so the first decode step's 128-key sliding window (`rg_ds_gather_win_blk_f32`) read `128 - n`
keys from the PREVIOUS, unwritten arena page. A recycled page carrying `0x7F` device-NaN codes or NaN f32
scales poisons attention -> all-NaN logits -> sampler tie-breaks to token 0 (BOS) on every step.

This gate drives the REAL production pieces on one card in seconds:
  * `DeepSeekV41GaudiRunner._cp4_bind_window_page` + `cp4.round_registers` (non-uniform slab/slot table),
  * `native._window_publish_ops` + `GaudiProgram.run` (the exact `copy_multi` emission `cp4_program` makes),
  * `rg_ds_gather_win_blk_f32` over decode step 1's window straddling two pages.

RED control: without the per-slice publication run, the gather over the poisoned arena returns NaN.
GREEN: with the per-slice publication run, every gathered key is finite and bit-exact against the `win_lin`
oracle, and a later non-4096-aligned `window_prior` reads the published page bit-for-bit.
"""

from __future__ import annotations

import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import cp4 as C4


@pytest.fixture(scope="module")
def device():
    import resin._resin as native
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    if not hasattr(native, "GaudiProgram"):
        pytest.skip("resin built without the gaudi feature")
    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened
    opened.close()


def _e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
    """Exact OCP e4m3fn (bias 7, max finite 240; 0x78..0x7E / 0xF8..0xFE are NaN/Inf on the device)."""
    b = codes.astype(np.uint32)
    sign = np.where(b & 0x80, -1.0, 1.0).astype(np.float32)
    exp = (b >> 3) & 0xF
    man = b & 0x7
    mag = np.where(
        exp == 0,
        man.astype(np.float32) * (2.0**-9),
        (1.0 + man.astype(np.float32) / 8.0) * np.exp2(exp.astype(np.float32) - 7.0),
    )
    mag = np.where((b & 0x7F) >= 0x78, np.nan, mag)
    return sign * mag


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    u = values.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _staging_bytes(seed: int = 7) -> np.ndarray:
    """A full 5-page `win_lin` image: page p's 128 latent rows hold random device-finite e4m3 bytes
    (0x00..0x77, with the sign bit set on odd rows) and its 129th row holds exact power-of-two f32
    scales (`2^-12..2^-5`) so `bf16(fp8) * bf16(scale)` is exact."""
    rng = np.random.default_rng(seed)
    img = np.zeros((C4.WIN_STAGE_ROWS, C4.KV_ROW_BYTES), np.uint8)
    for p in range(C4.WIN_STAGE_PAGES):
        codes = rng.integers(0, 0x78, (C4.WINDOW, C4.KV_ROW_BYTES), dtype=np.uint8)
        codes |= (np.arange(C4.WINDOW, dtype=np.uint8)[:, None] & 1) << 7
        img[C4.stage_row(p * 128) : C4.stage_row(p * 128) + 128] = codes
        scales = np.exp2(rng.integers(-12, -4, (C4.WINDOW,)).astype(np.float32))
        img[C4.stage_scale_row(p)] = np.frombuffer(scales.tobytes(), np.uint8)
    return img


def _decode_window(
    device,
    recipes,
    arena_addr: int,
    arena_nb: int,
    lat_pages: np.ndarray,
    pos0: int,
    klen: int,
    pr: int = 1024,
):
    """Run the REAL `rg_ds_gather_win_blk_f32` for ONE query column at `pos0` (T = 1)."""
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import BF16, F32, I32, U8

    wp = len(lat_pages)
    g = Graph(device, "cp4_win_gate")
    out0 = g.input("out0", (512, 64, 1), BF16)
    out1 = g.input("out1", (512, 64, 1), BF16)
    idx0 = g.input("idx0", (64, 1), I32)
    idx1 = g.input("idx1", (64, 1), I32)
    inputs = [
        g.input("arena", (512, pr, arena_nb), U8),
        g.input("win_pages", (wp,), I32),
        g.input("tile_off", (1,), I32),
        g.input("wslots", (8, 1), I32),
        g.input("meta", (4,), I32),
        g.input("dep", (64,), F32),
    ]
    for b0, kw, ki in ((0, out0, idx0), (1, out1, idx1)):
        g.node(
            "rg_ds_gather_win_blk_f32",
            inputs,
            [kw, ki],
            struct.pack("iii", b0, 64, 1),
        )
    r = recipes.compile(g)
    bufs = {}
    try:
        for name, tensor in r.persistent.items():
            if name == "arena":
                r.bind(name, arena_addr)
                continue
            bufs[name] = device.malloc(max(tensor.nbytes, 256))
            r.bind(name, bufs[name])

        def put(name, arr):
            a = np.ascontiguousarray(arr)
            device.h2d(bufs[name], a)

        put("win_pages", lat_pages.astype(np.int32))
        put("tile_off", np.zeros(1, np.int32))
        ws = np.zeros((1, 8), np.int32)
        ws[0, 4] = klen
        put("wslots", ws)
        put("meta", np.array([pos0, 1, 0, 0], np.int32))
        put("dep", np.zeros(64, np.float32))
        r.launch()
        device.sync()
        keys = np.concatenate(
            [
                np.asarray(device.d2h(bufs["out0"], (64, 512), np.uint16)).T,
                np.asarray(device.d2h(bufs["out1"], (64, 512), np.uint16)).T,
            ],
            axis=1,
        )
        idx = np.concatenate(
            [
                np.asarray(device.d2h(bufs["idx0"], (64, 1), np.int32))[:, 0],
                np.asarray(device.d2h(bufs["idx1"], (64, 1), np.int32))[:, 0],
            ]
        )
        return keys.view(np.uint16), idx
    finally:
        for addr in bufs.values():
            device.free(addr)


def test_per_slice_window_publication_gates_decode_and_window_prior(device, tmp_path):
    from resin._resin import GaudiProgram

    # Real CacheGeometry at 2 layers -> window_block_rows = 384 (ceil(2 * 129 / 128) * 128).
    from resin_models_gaudi.deepseek_v41.cache import CacheGeometry
    from resin_models_gaudi.deepseek_v41.native import _window_publish_ops
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as R
    from resin_models_gaudi.synapse.graph import RecipeCache

    cfg = SimpleNamespace(
        num_hidden_layers=2, kv_source_layers=(0, 1), compress_ratios=(2, 1), sliding_window=128
    )
    geo = CacheGeometry.from_config(cfg, layers=2, max_write=4096, draft_layers=0)
    assert geo.window_block_rows == 384  # ceil(2 * 129 / 128) * 128
    # One padded owner-slice round: rank 3, slice 1, 282 real rows (2 full pages + 26-row tail).
    start_pos = 256 * 288  # 73728, as in 00b5
    rnd = C4.Round(1024, start_pos, 3866, 4)
    rank, sl = 3, 1
    first_page = (start_pos + rank * rnd.tp + sl * C4.R) // 128  # logical page 604
    # Logical table holds pages 575..609 (including `start_pos - 1`'s page 575, which `_cp4_bind_window_page`
    # resolves on every rank); map them to distinct (slab, slot) pairs inside a 4-slab arena (slab_rows =
    # 1024 holds two 384-row window blocks per slab).
    t_start = (start_pos // 128) - 1  # 575
    width = 35  # 575..609
    slabs = (np.arange(width, dtype=np.uint32) % 3) + 1
    slots = (np.arange(width, dtype=np.uint32) // 3) % 2
    nb_blocks = 8
    geo = geo.with_slab_rows(1024)
    group = SimpleNamespace(
        block_indptr=np.array([0, width], np.uint32),
        block_slab_ids=slabs,
        block_slotnums=slots,
        block_table_start_indices=np.array([t_start], np.uint32),
    )
    arena_rows = nb_blocks * 1024
    arena_bytes = arena_rows * C4.KV_ROW_BYTES
    win_lin_bytes = C4.WIN_STAGE_ROWS * C4.KV_ROW_BYTES

    arena_addr = device.malloc(arena_bytes)
    lin_addr = device.malloc(win_lin_bytes)
    try:
        # Poison EVERY arena row: latent rows 0x7F (device NaN), and f32 NaN at every 128-aligned row
        # (each block base is a multiple of 128, so every layer's page scale row `base + 128` is hit).
        poison = np.full((arena_rows, C4.KV_ROW_BYTES), 0x7F, np.uint8)
        for row in range(128, arena_rows, 128):
            poison[row] = np.full(128, 0x7FC00000, np.uint32).view(np.uint8)
        device.h2d(arena_addr, poison)

        staging = _staging_bytes()
        device.h2d(lin_addr, staging)

        model = SimpleNamespace(
            arena=arena_addr,
            cp4=C4.Cp4(tp=1024, arena=arena_addr, layers=2, bytes=0, bindings=None),
            _layer_rows=[0, 129],
            geo=geo,
        )
        model.cp4.buf["win_lin"] = lin_addr
        hist_width = 320
        hist_group = SimpleNamespace(
            block_indptr=np.array([0, hist_width], np.uint32),
            block_slab_ids=(np.arange(hist_width, dtype=np.uint32) % 4) + 1,
            block_slotnums=(np.arange(hist_width, dtype=np.uint32) // 4) % 2,
            block_table_start_indices=np.array([0], np.uint32),
        )
        R._cp4_bind_window_page(
            SimpleNamespace(model=model, geometry=geo, rank=rank),
            rnd,
            SimpleNamespace(cache_groups=(group, hist_group)),
        )
        regs = np.asarray(C4.round_registers(model, rnd, rank, (0, 0)), np.uint64)
        entries = C4.window_page_copies(rnd, rank, sl)
        assert len(entries) == 2  # pages j = 0, 1; the 26-row tail stays with publish_copies

        # RED control: gather WITHOUT running the per-slice publication -> poisoned page 604 yields NaN.
        win_pages = np.full(1024, -1, np.int32)
        for logical in range(t_start, t_start + width):
            off = logical - t_start
            win_pages[logical] = (
                int(slabs[off]) * geo.slab_rows + int(slots[off]) * geo.window_block_rows
            )
        pos_in_p1 = start_pos + rank * rnd.tp + sl * C4.R + 254  # page 605, row 126
        recipes = RecipeCache(device, tmp_path / "recipes")
        keys_red, idx_red = _decode_window(
            device, recipes, arena_addr, nb_blocks, win_pages, pos_in_p1, pos_in_p1 + 1
        )
        assert ((keys_red & 0x7FFF) >= 0x7F80).any(), (
            "RED control did not read the poisoned unwritten page"
        )
        assert (idx_red >= 0).all()

        # GREEN: run the REAL production emission through GaudiProgram on the card.
        prog = GaudiProgram(C4.CP4_REGISTERS)
        prog.section("win_publish")
        prog.copy_multi(*_window_publish_ops(model, 0, entries))
        prog.finish()
        prog.run(device.glue, regs, ["win_publish"])
        device.sync()

        keys_got, idx_got = _decode_window(
            device, recipes, arena_addr, nb_blocks, win_pages, pos_in_p1, pos_in_p1 + 1
        )
        assert (idx_got == idx_red).all()
        # Host oracle for positions [pos_in_p1 - 127 .. pos_in_p1], all inside slice 1's pages 0..1.
        oracle_codes = np.zeros((128, 512), np.uint8)
        oracle_scales = np.zeros((128, 1), np.float32)
        for k, pos in enumerate(range(pos_in_p1 - 127, pos_in_p1 + 1)):
            local = pos - (start_pos + rank * rnd.tp + sl * C4.R)
            j, within = divmod(local, 128)
            # slice-local row r lives in staging page 1 + r // 128 (page 0 is the seam's prior window)
            oracle_codes[k] = staging[C4.stage_row(128 + j * 128 + within)]
            sc_row = C4.stage_scale_row(1 + j)
            oracle_scales[k] = np.frombuffer(
                staging[sc_row, 4 * within : 4 * within + 4].tobytes(), np.float32
            )[0]
        # ks_blk is (D, B) = (512, 128), natural channel order (SW_LINEAR keeps arena window rows natural).
        want = _bf16_bits(_e4m3fn_to_f32(oracle_codes) * oracle_scales).T
        want = np.where((want & 0x7FFF) == 0, 0, want)  # device flushes -0.0 codes to +0.0
        assert not (want & 0x7FFF >= 0x7F80).any()
        np.testing.assert_array_equal(keys_got, want)

        # A later non-4096-aligned prefix hit at a 256-aligned start_pos' whose prior page is one of
        # this slice's published pages: copy it back via `window_prior`'s own descriptor and compare
        # bit-for-bit against the staging page it came from.
        prior_pos = (first_page + 2) * 128  # 256-aligned, first_page + 2 is NOT a multiple of 16
        assert prior_pos % 256 == 0 and prior_pos % 4096 != 0
        prior_copy = C4.window_prior(prior_pos)
        run = prior_copy.contiguous_rows()
        assert run is not None
        src0, _dst0, rows = run
        base_row = (
            int(slabs[prior_pos // 128 - 1 - t_start]) * geo.slab_rows
            + int(slots[prior_pos // 128 - 1 - t_start]) * geo.window_block_rows
        )
        back = np.asarray(
            device.d2h(
                arena_addr + (base_row + src0) * C4.KV_ROW_BYTES,
                (rows, C4.KV_ROW_BYTES),
                np.uint8,
            )
        )
        # `window_prior` reads page (prior_pos // 128 - 1) = first_page + 1 = slice 1's staging page 2
        # (rows 2*129 .. 3*129-1 of win_lin).
        expected_page = staging[2 * 129 : 3 * 129]
        np.testing.assert_array_equal(back, expected_page)
    finally:
        device.free(arena_addr)
        device.free(lin_addr)
