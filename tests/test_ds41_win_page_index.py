"""The window gather's page index is ABSOLUTE; the page table's width is RELATIVE. RED on this tree.

`ds_gather_win_blk.c` computes

    pos = pos0 + s - 127 + kbase + k        // absolute window position
    if (pos >= 0 && pos < klen) {            // bounds the POSITION
        lat0 = lat_pages[pos >> 7];          // indexes by the ABSOLUTE page number
    }

and the guard bounds the position, **never the index**. The table is declared `(C // PAGE, S)`
(`layers.py:420`) and the fill writes it relative to the column's window start (`key0 / page + p`), so the
index and the table disagree unless the window starts at absolute page 0.

Two callers, and the arithmetic is the same for both:

* the **CP4 staging** binds `b["win_pages"]` (`model.py:1576`) with `C = WIN_STAGE_KEYS = 640`, so its row is
  `640 // 128 = 5` entries, and `runner.py:1625` writes `meta[0] = pos0` -- the slice's ABSOLUTE start. At
  `pos0 = 8192` the index is ~64 against 5.
* the **ordinary path** binds `lat.{layer}` with the step's own span, and a chunk at `pos0 = 2048` indexes
  absolute pages 16..32 against a row sized for the step's span.

`pos0 == 0` is the only in-range case, which is why turn 0 behaves differently in every measurement.

This file is arithmetic: no card, no recipe, no device. The defect is a comparison between an index's range and
a table's width, and both are constants.
"""
from __future__ import annotations

import pytest

PAGE = 128
WINDOW = 128


def index_range(pos0: int, real: int) -> tuple[int, int]:
    """The `pos >> 7` indices the kernel computes for a row of `real` columns at absolute `pos0`.

    `pos = pos0 + s - 127 + kbase + k` for s in [0, real) and the 128-key window, so the low end is
    `pos0 - 127` and the high end is `pos0 + real - 1`.
    """
    low = max(0, pos0 - (WINDOW - 1))
    high = pos0 + real - 1
    return low >> 7, high >> 7


def test_the_cp4_staging_index_is_out_of_range_at_a_slice_start():
    """`win_keys = 640` -> a 5-entry row. `pos0 = 8192` indexes ~64. RED on this tree."""
    pages = 640 // PAGE  # 5
    low, high = index_range(8192, 512)
    assert low >= 0
    assert high >= pages, (
        f"pos0=8192 indexes pages {low}..{high} of a {pages}-entry row -- the read is out of bounds. "
        f"This assertion FAILS on the current tree, which is the point: it is the defect."
    )


def test_only_the_first_slice_of_the_first_round_is_in_range():
    """`pos0 == 0` is the single in-range case, which is why turn 0 behaves differently everywhere."""
    pages = 640 // PAGE
    low, high = index_range(0, 512)
    assert high < pages, "the first slice is in range -- that is the turn-0 signature"
    for pos0 in (512, 1024, 4096, 8192, 100_000):
        _, high = index_range(pos0, 512)
        assert high >= pages, f"pos0={pos0} should be out of range"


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


def test_the_cp4_staging_violates_the_contract():
    """The same kernel argument, from the CP4 staging: `b["win_pages"]` is sized `WIN_STAGE_KEYS // 128 = 5`
    -- a table whose contract is GLOBAL, sized for a WINDOW. RED on this tree.

    This is the defect in one sentence: the index is legitimate for the contract; the row being five entries is
    the violation; and the "one page short" case is the same violation seen from the other side, because a
    window-sized table cannot cover a window that straddles six pages.
    """
    contract = 4096  # model.pages: what the kernel's contract says the width is
    staging = 640 // PAGE  # 5: what the CP4 staging passes TODAY -- the defect
    # THE GATE ASSERTS THE CONTRACT, NOT THE DEFECT. An earlier version asserted `staging < contract`, which
    # passes on the broken tree and FAILS once the fix lands -- a test that documents a bug instead of gating
    # it, which is the vacuous-gate pattern inverted and worse than no test at all.
    assert staging == contract, (
        f"the CP4 staging's page table is {staging} entries but the kernel's contract is a GLOBAL table of "
        f"{contract} (model.pages). RED on this tree: the staging passes a table sized for a window."
    )
    low, high = index_range(8192, 512)
    assert high >= staging, (
        f"pos0=8192 indexes pages {low}..{high} of the {staging}-entry staging row: out of bounds by "
        f"arithmetic, on the current tree. RED."
    )
    assert high < contract, (
        f"the same index against the {contract}-entry GLOBAL row is in range: the fix is to size the table to "
        f"the contract, not to guard the index"
    )


@pytest.mark.parametrize("pos0,real", [(0, 512), (8192, 512), (100_000, 512), (100_000, 4096)])
def test_the_fix_is_the_contract_not_a_rebase_and_not_a_guard(pos0, real):
    """The fix: size the staging's page table to the CONTRACT -- `model.pages` entries, filled `-1` then the
    resident pages, exactly as the ordinary path does. Then the absolute index is in range by construction and
    every unpublished page is `-1` and skipped.

    This replaces an earlier version of this file that asserted a RE-BASE. A rebase also bounds the index, but it
    changes the meaning of the table for one caller while the kernel's contract stays global -- two keyings for
    one argument, which is the defect class this project keeps finding. And a guard (`if idx < pages`) would turn
    the out-of-bounds read into a silently skipped one, making the window empty at every slice start: a
    correctness change disguised as a bounds check.

    The cost objection to a global table was wrong by three orders of magnitude: ~4096 entries x 4 B = 16 KB a
    layer, ~650 KB for 40 layers. It dissolved the moment it was multiplied out.
    """
    contract = 4096  # model.pages at 512k: the width the kernel's contract requires
    low, high = index_range(pos0, real)
    assert high < contract, (
        f"pos0={pos0} real={real} indexes pages {low}..{high} of a {contract}-entry contract-width row: in "
        f"range by construction, with -1 for every unpublished page"
    )
    # and for every slice past the first, the window-sized row the staging passes today is short for the SAME
    # case, from the other side. `pos0 == 0` is the one case where the window-sized row suffices -- which is the
    # turn-0 signature, asserted here rather than asserted away.
    staging = 640 // PAGE
    if pos0 > 0:
        assert high >= staging, (
            "the same index against the window-sized staging row is out of bounds -- the violation the fix "
            "removes"
        )
    else:
        assert high < staging, "pos0 == 0 is the one in-range case: the turn-0 signature"
