"""The window gather's two page tables: the tiled stream's is GLOBAL and absolute, the CP4 staging's is
per-slot and window-relative. One word, two tables -- and that collision was a night of work.

`ds_gather_win_blk.c` computes

    pos = pos0 + s - 127 + kbase + k        // absolute window position
    if (pos >= 0 && pos < klen) {            // bounds the POSITION
        lat0 = lat_pages[pos >> 7];          // indexes by the ABSOLUTE page number
    }

and its table is `win_pages` -- **1-D and GLOBAL** (`_stream_window_block`, `layers.py:2357-2360`), `-1` for
every page that is not resident, so the absolute index is safe by the sentinel. That is the ordinary prefill's
tiled stream (`attention_out_tile_graph`), and its arithmetic is asserted below.

The CP4 staging binds a table to a **different kernel**: `b["win_lat"]` goes to `lat_pages` on
`rg_mla_gather_f32`, declared `(C // PAGE, S)` (`layers.py:420`, `:1066`, `:2172`), and `mla_gather.c` reads
`lat_pages[page, s]` with `page = j / (128 / 32)` -- the page of the WINDOW, **per slot**. Five staging pages,
eight query slots, the same five pages for every slot (`cp4.win_lat_pages`). The buffer used to be named
`win_pages`, and that name alone produced a defect statement, a RED gate, and three agents inheriting it from
each other: manual rule 3, *never infer a mechanism from an identifier*, applied to a Python dict key.

This file is arithmetic: no card, no recipe, no device.
"""
from __future__ import annotations

import numpy as np
import pytest

PAGE = 128
WINDOW = 128
STAGE_PAGES = 5  # cp4.WIN_STAGE_PAGES
STAGE_SLOTS = 8  # cp4.WIN_STAGE_SLOTS


def index_range(pos0: int, real: int) -> tuple[int, int]:
    """The `pos >> 7` indices the tiled stream's kernel computes for a row of `real` columns at absolute
    `pos0`.

    `pos = pos0 + s - 127 + kbase + k` for s in [0, real) and the 128-key window, so the low end is
    `pos0 - 127` and the high end is `pos0 + real - 1`.
    """
    low = max(0, pos0 - (WINDOW - 1))
    high = pos0 + real - 1
    return low >> 7, high >> 7


def test_the_ordinary_path_is_global_and_safe():
    """The ordinary binding is `lg.input("win_pages", (win_pages,), I32)` -- 1-D and GLOBAL
    (`layers.py:2357-2360`), and the builder's own docstring states the contract: `win_pages[pos>>7]` = the
    first latent arena row of the layer's page, **-1 = zeros**. So `pos >> 7` is legitimate for the contract,
    every unpublished page is `-1`, and `if (lat0 >= 0)` skips it.

    THIS PASSES TODAY, and it is here so the suite does not carry the wrong assertion: an earlier version of
    this file asserted a per-step row for the ordinary path, which was an inference from a table NAME
    (`lat.{layer}`, a different table for a different op) rather than from the binding. The ordinary path is
    safe by the `-1` sentinel.
    """
    win_pages = 4096  # model.pages = kmax // 128 at 512k, the GLOBAL positional space
    for pos0 in (0, 2048, 8192, 100_000):
        low, high = index_range(pos0, 2048)
        assert high < win_pages, (
            f"pos0={pos0} indexes pages {low}..{high} of a {win_pages}-entry GLOBAL row: in range, and every "
            f"unpublished page is -1 and skipped"
        )


@pytest.mark.parametrize("pos0,real", [(0, 512), (8192, 512), (100_000, 512), (100_000, 4096)])
def test_the_tiled_stream_index_is_in_range_against_the_global_row(pos0, real):
    """Why the tiled stream needs no rebase: the index is ABSOLUTE and the row is GLOBAL, so the pair is in
    range by construction for any chunk, and every non-resident page is `-1` and skipped.

    This replaces the CP4 half of an earlier version of this file, which asserted that the CP4 staging's
    window-sized table was "short" for the same index. It is not: that table is not this kernel's argument.
    A rebase was never needed here and a guard would be wrong -- a guard turns an out-of-bounds read into a
    silently skipped page, making the window empty at every slice start.
    """
    contract = 4096  # model.pages at 512k: the width the kernel's contract requires
    low, high = index_range(pos0, real)
    assert high < contract, (
        f"pos0={pos0} real={real} indexes pages {low}..{high} of a {contract}-entry contract-width row: in "
        f"range by construction, with -1 for every unpublished page"
    )


def _staging_table_violations(flat: list[int]) -> list[str]:
    """Every way a flat `lat_pages` table can be wrong for the CP4 staging.

    The table's contract: slot `s`'s window page `p` is the first latent row of that page in the staging,
    `129 * p` (128 latent rows plus the scale row, `cp4.stage_rows`), and every slot reads the SAME five
    pages (`cp4.win_slots`: `key0 = 0`, `klen = WINDOW + real` -- a slot differs only in its query columns).
    The runtime's dim0 (the page) is contiguous, so (page p, slot s) is the flat index `s * PAGES + p`.
    """
    bad: list[str] = []
    if len(flat) != STAGE_SLOTS * STAGE_PAGES:
        bad.append(
            f"{len(flat)} entries, not {STAGE_SLOTS * STAGE_PAGES} "
            f"({STAGE_SLOTS} slots x {STAGE_PAGES} pages)"
        )
    for s in range(STAGE_SLOTS):
        for p in range(STAGE_PAGES):
            i = s * STAGE_PAGES + p
            got = flat[i] if i < len(flat) else None
            if got != 129 * p:
                bad.append(f"slot {s} page {p} is {got}, not {129 * p}")
    return bad


def test_the_cp4_staging_table_is_slot_major_and_every_slot_reads_the_same_five_pages():
    """The gate on the table `model.py` binds: `cp4.win_lat_pages()`, read the way `mla_gather.c` reads it.

    A REGRESSION GATE, NOT A RED-THEN-GREEN ONE, and the distinction is the honest part of this file. The
    retired expression (`np.tile(a, (5, 8))`, 200 entries, shape (5, 40)) had a flat content that was already
    correct -- `flat[s*5+p] == 129*p` -- because `np.tile` repeats the array in flat order. So no assertion
    about content can distinguish the old code from the new. What this gate catches is the LENGTH (200 vs 40,
    i.e. the shape that invited the misreading) and any permuted mapping; it was never RED on c5c444a and does
    not claim to have been.
    """
    from resin_models_gaudi.deepseek_v41 import cp4

    flat = cp4.win_lat_pages()
    assert _staging_table_violations(flat) == []
    assert len(flat) == cp4.WIN_STAGE_SLOTS * cp4.WIN_STAGE_PAGES
    # and it is the staging's own layout, not the arena's: page p starts at row 129 * p
    assert flat[: cp4.WIN_STAGE_PAGES] == [129 * p for p in range(cp4.WIN_STAGE_PAGES)]


def test_the_gate_fails_on_the_shape_that_seeded_the_defect():
    """NEGATIVE CONTROL. If this passes, the gate above is decoration: a checker that accepts everything
    reports the same verdict as a checker that is never run.

    Both rejected inputs are real: the first is the retired `(5, 40)` expression (rejected by length), the
    second is what a table looks like if the page index is computed from an absolute position (the tiled
    stream's keying) instead of the window's -- `129 * ((3p + s) % 5)`, the mapping a `(5, 40)` buffer yields
    when it is read as a 2-D `(5, 8)` array rather than as the flat slot-major run.
    """
    old = np.tile(np.arange(STAGE_PAGES, dtype=np.int32) * 129, (STAGE_PAGES, 8)).ravel().tolist()
    assert _staging_table_violations(old), "the (5, 40) tile must be rejected by its length"
    permuted = [129 * ((3 * p + s) % STAGE_PAGES) for s in range(STAGE_SLOTS) for p in range(STAGE_PAGES)]
    assert _staging_table_violations(permuted), "a permuted table must be rejected"
    # and the control itself is not vacuous: the right table passes the same checker
    assert _staging_table_violations([129 * p for _ in range(STAGE_SLOTS) for p in range(STAGE_PAGES)]) == []
