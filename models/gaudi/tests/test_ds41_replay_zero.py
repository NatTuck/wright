"""Issue #8's device gate: a replayed chunk zeroes its skipped span's upper-layer window rows on the card.

The bounded replay runs the layers after the cut over a chunk's KEPT columns only, so the WINDOW latent pages
of those layers for the skipped positions ``[pos0, floor)`` are never written -- while every kept column's
sliding window reaches back 127 positions and reads them (``ds_gather_win_blk``: ``lat0 = win_pos[pos >> 7]``,
the token's 512 fp8 codes in page row ``pos & 127``, its f32 scale in the page's 129th row at byte
``4 * (pos & 127)``). After the first block reuse those rows hold a previous owner's bytes; one reused row
holding e4m3 NaN codes collapsed a request to token 0 (a BOS storm). Fix B: every replayed chunk zeroes the
skipped span's code rows AND their scale words (``0.0 * NaN`` is NaN) with ``rg_memset32``, the startup
memset's own primitive.

This runs the exact program the executor runs -- ``Ds41Fill.zero_win`` builds it from the same rows with the
same function ``Ds41Executor::replay_chunk`` calls -- on a real-geometry arena region, pre-poisoned with a
sentinel. RED control: the unfixed build has no ``zero_win``; with the program skipped (``FIXED = False``) the
sentinel must SURVIVE, which is the hole. A gate that passes on a fresh zeroed pool is not a gate.

usage: pytest models/gaudi/tests/test_ds41_replay_zero.py -q
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41.cache import PAGE_ROWS
from resin_models_gaudi.deepseek_v41.model import _R_ZERO, _REGISTERS, _native_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

ROW = 512  # bytes per arena row
CUT = 20  # the first ratio-1 layer (``_replay_cut``) of DeepSeek-V4.1-Flash
SENTINEL = np.uint32(0xDEADBEEF)


@pytest.fixture(scope="module")
def fill():
    """The real model's native fill (its `layer_rows`: 40 layers + 3 DSpark stages, 129 rows each)."""
    from test_deepseek_v41_native_fill import model

    if not os.environ.get("DS41_CHECKPOINT"):
        pytest.skip("DS41_CHECKPOINT is not set")
    return model()._native


def _block(fill) -> tuple[int, int, int]:
    """(arena rows, the WINDOW block's first row, its rows): one block of the real geometry, in a small arena.
    A block is every layer's 129-row page, rounded up to a multiple of 128 (``window_block_rows``)."""
    block = -(-len(fill.layer_rows) * PAGE_ROWS // 128) * 128
    return block * 4, block, block


def test_zero_win_of_the_fill_is_the_executors_program(fill):
    """The fill exposes the builder the executor uses, with the model's own layer offsets: the cut layer's
    page is 129 rows per layer from the block's first row."""
    assert fill.zero_win is not None
    assert len(fill.layer_rows) > CUT and fill.layer_rows[CUT] == CUT * PAGE_ROWS


@pytest.mark.parametrize("fixed", [False, True], ids=["unfixed_RED", "fixed"])
def test_a_replayed_chunk_zeroes_the_skipped_spans_window_rows(device, fill, fixed):
    """``fixed=False`` is the unfixed executor: the kept pass runs and the memsets are never taken. The
    sentinel must SURVIVE there -- that is the hole -- and must be gone with ``fixed=True``."""
    """The issue's own chunk: 296 columns from 1,536, the floor at 1,576 -> positions 1,536..1,575 skipped."""
    from resin_models_gaudi.deepseek_v41.model import Row

    arena_rows, block_rows, _ = _block(fill)
    arena = device.malloc(arena_rows * ROW)
    try:
        # logical page 12 is the row's window block, at arena row `block_rows` (slab 1's first block)
        base = block_rows
        pos0, n, floor = 1536, 296, 1576
        row = Row(0, pos0, n, np.array([base]), np.array([1]), 12, np.zeros(0, np.int64), np.zeros(0, np.int64))
        positions = np.arange(pos0, pos0 + n, dtype=np.int64)
        built = fill.zero_win(*_native_rows([row]), positions, floor, CUT, arena, arena_rows, _REGISTERS, _R_ZERO)
        assert built is not None, "the chunk skips 40 positions: there are runs"
        program, section, count = built
        layers = len(fill.layer_rows) - CUT
        assert count == layers * 41, (count, layers, "one 40-row run + one 40-word scale run per layer >= cut")

        # the whole arena is a fresh zero, EXCEPT the skipped span's rows of every layer >= cut and the
        # page's scale row: those carry the sentinel (a previous owner's bytes)
        device.memset32(arena, 0, arena_rows * ROW // 4)
        layer_rows = np.asarray(fill.layer_rows, np.int64)
        poison_rows = [base + off + r for off in layer_rows[CUT:] for r in range(40)]
        poison_rows += [base + off + 128 for off in layer_rows[CUT:]]
        for r in poison_rows:
            device.memset32(arena + r * ROW, int(SENTINEL), ROW // 4)
        # the scale row is shared with 127 neighbours: poison ONLY the skipped tokens' 40 words in it
        for off in layer_rows[CUT:]:
            device.memset32(arena + (base + off + 128) * ROW, 0, ROW // 4)  # the neighbours: zeros
            device.memset32(arena + (base + off + 128) * ROW, int(SENTINEL), 40)

        # every page's other rows -- the kept columns' own first row and the page's tail -- are another
        # owner's live bytes and must come through untouched, in every layer from the cut on
        for off in layer_rows[CUT:]:
            device.memset32(arena + (base + off + 40) * ROW, 0x5A5A5A5A, ROW // 4)  # first kept row
            device.memset32(arena + (base + off + 100) * ROW, 0xA5A5A5A5, ROW // 4)  # page tail

        # PRECONDITION: the poison must be ON THE CARD before the program runs. Without this readback a poison
        # memset that never landed reads exactly like a row the fix zeroed, and the gate blames the fix for a
        # write that did not happen. A precondition failure is INCONCLUSIVE, never a negative.
        device.sync()
        poisoned = device.d2h(arena, (arena_rows * ROW,), np.uint8)
        before = poisoned.view(np.uint32).reshape(arena_rows, ROW // 4)
        for off in layer_rows[CUT:]:
            page = base + off
            assert (before[page] == SENTINEL).all() and (before[page + 39] == SENTINEL).all(), (
                f"precondition: layer at {off}: the sentinel is not on the card's skipped rows"
            )
            assert (before[page + 128][:40] == SENTINEL).all(), (
                f"precondition: layer at {off}: the sentinel is not on the card's skipped scales"
            )
            assert (before[page + 40] == 0x5A5A5A5A).all(), (
                f"precondition: layer at {off}: the sentinel is not on the card's first kept row"
            )
            assert (before[page + 100] == 0xA5A5A5A5).all(), (
                f"precondition: layer at {off}: the sentinel is not on the card's page tail"
            )

        # and the program's calls must name only rows it is allowed to: never a kept row, never a page tail,
        # never a row below the cut. This is the same walk the executor runs (``Program::calls``), so a run
        # that named the wrong row fails here, naming the address, instead of on the card as a mystery.
        registers = np.zeros(_REGISTERS, np.uint64)
        registers[_R_ZERO] = count if fixed else 0  # RED control: the unfixed chunk takes no runs
        forbidden = set()
        for off in layer_rows[CUT:]:
            forbidden.add(base + off + 40)
            forbidden.add(base + off + 100)
        forbidden.update(base + off for off in layer_rows[:CUT])
        for kind, args in program.calls(registers, [section]):
            dst, value, words = args
            assert kind == "memset" and value == 0
            row = (dst - arena) // ROW
            assert (dst - arena) % ROW == 0 and words <= ROW // 4, "a run is not one row's words"
            assert row not in forbidden, f"a run names row {row}, which it may not touch"

        program.run(device.glue, registers, [section])
        device.sync()

        got = device.d2h(arena, (arena_rows * ROW,), np.uint8)
        words = got.view(np.uint32).reshape(arena_rows, ROW // 4)
        if not fixed:
            # RED: the previous owner's bytes are still there, in every layer from the cut on
            for off in layer_rows[CUT:]:
                page = base + off
                for r in (0, 39):
                    assert (words[page + r] == SENTINEL).all(), f"layer at {off} row {r}: the sentinel did not survive"
                assert (words[page + 128][:40] == SENTINEL).all(), f"layer at {off}: the scale sentinel did not survive"
                assert (words[page + 40] == 0x5A5A5A5A).all() and (words[page + 100] == 0xA5A5A5A5).all()
            print(f"\nRED: the sentinel SURVIVED in {len(layer_rows) - CUT} layers x 40 rows + 40 scales (the hole)")
            return
        # (a) each skipped code row is byte-equal to a never-written row of the same page (cold-equivalent)
        for off in layer_rows[CUT:]:
            page = base + off
            never = words[page + 127]  # the page's last row: never written by anyone
            assert not never.any(), "the oracle row must itself be zero"
            for r in range(40):
                assert np.array_equal(words[page + r], never), (
                    f"layer at {off}: skipped row {r} survived -- {[hex(x) for x in words[page + r][:4]]}"
                )
            # (b) the scale row: the 40 skipped words are zero, the 88 neighbours are UNCHANGED (zero here)
            scales = words[page + 128]
            assert not scales[:40].any(), f"layer at {off}: skipped scales survived: {scales[:4]}"
            assert not scales[40:].any(), f"layer at {off}: a neighbour's scale was touched"
            # (c) the first KEPT code row and the page's tail are UNCHANGED
            assert (words[page + 40] == 0x5A5A5A5A).all(), f"layer at {off}: the first kept row was overwritten"
            assert (words[page + 100] == 0xA5A5A5A5).all(), f"layer at {off}: the page's tail was overwritten"
        # nothing below the cut is touched
        for off in layer_rows[:CUT]:
            assert not words[base + off: base + off + PAGE_ROWS].any(), f"layer at {off} (below cut) touched"
    finally:
        device.free(arena)


def test_a_chunk_that_skips_nothing_runs_no_memset_and_changes_nothing(device, fill):
    """(d) a non-replayed chunk: no runs, no program, so nothing on the card changes."""
    from resin_models_gaudi.deepseek_v41.model import Row

    arena_rows, block_rows, _ = _block(fill)
    arena = device.malloc(arena_rows * ROW)
    try:
        device.memset32(arena, int(SENTINEL), arena_rows * ROW // 4)
        base = block_rows
        # the floor at the chunk's start: nothing skipped (a chunk within the replay span runs whole)
        row = Row(0, 1536, 296, np.array([base]), np.array([1]), 12, np.zeros(0, np.int64), np.zeros(0, np.int64))
        positions = np.arange(1536, 1536 + 296, dtype=np.int64)
        assert fill.zero_win(*_native_rows([row]), positions, 1536, CUT, arena, arena_rows, _REGISTERS, _R_ZERO) is None
        got = device.d2h(arena, (arena_rows * ROW,), np.uint8)
        assert (got.view(np.uint32) == SENTINEL).all(), "a non-replayed chunk changed the arena"
    finally:
        device.free(arena)


def test_no_run_ever_names_a_null_row(fill):
    """(e) a page the row does not hold is skipped exactly as the gather skips it (win_pos == -1): never a
    run at row 0 (the null slab) and never a -1 address."""
    from resin_models_gaudi.deepseek_v41.model import Row

    arena_rows, block_rows, _ = _block(fill)
    base = block_rows
    # the chunk starts inside page 11, the row's blocks start at page 12: page 11 is nobody's
    row = Row(0, 1508, 192, np.array([base]), np.array([1]), 12, np.zeros(0, np.int64), np.zeros(0, np.int64))
    positions = np.arange(1508, 1700, dtype=np.int64)
    built = fill.zero_win(*_native_rows([row]), positions, 1600, CUT, 0x1_0000_0000, arena_rows, _REGISTERS, _R_ZERO)
    assert built is not None
    program, section, count = built
    assert count == (len(fill.layer_rows) - CUT) * 65, "page 12's rows 0..63 only: 64 rows + 1 scale run"
    calls = program.calls(np.zeros(_REGISTERS, np.uint64), [section])
    assert calls == [], "a chunk that takes no runs makes no call"
    registers = np.zeros(_REGISTERS, np.uint64)
    registers[_R_ZERO] = count
    arena = 0x1_0000_0000
    for kind, args in program.calls(registers, [section]):
        dst, value, words = args
        assert kind == "memset" and value == 0
        assert dst >= arena + block_rows * ROW, f"a run named a row before the block: {dst - arena:#x}"
        assert dst + 4 * words <= arena + 2 * block_rows * ROW, "a run past the block"
    # and a page entirely before the row's blocks is no runs at all
    row = Row(0, 1508, 192, np.array([base]), np.array([1]), 13, np.zeros(0, np.int64), np.zeros(0, np.int64))
    assert fill.zero_win(*_native_rows([row]), np.array([1508], np.int64), 1509, CUT, arena, arena_rows, _REGISTERS, _R_ZERO) is None
