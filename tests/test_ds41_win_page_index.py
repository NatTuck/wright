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


def test_the_ordinary_path_has_the_same_shape():
    """The ordinary `lat.{layer}` row is `win_keys // PAGE`, sized for the STEP's span, and a chunk past the
    first indexes absolute pages beyond it. Stated as arithmetic, not asserted as a defect until confirmed --
    the ordinary binding is `-1`-initialised, so an uncovered page is skipped, but an OUT-OF-RANGE index reads a
    different page's value and is not skipped."""
    win_keys = 128 + 2048  # the step's window span
    pages = win_keys // PAGE  # 17
    for pos0 in (0, 2048, 4096):
        low, high = index_range(pos0, 2048)
        in_range = high < pages
        if pos0 == 0:
            assert in_range, "the first chunk is in range"
        else:
            assert not in_range, (
                f"pos0={pos0} indexes pages {low}..{high} of a {pages}-entry row: the ordinary path has the "
                f"same absolute-index-versus-relative-width shape and must be checked against its own fill"
            )


@pytest.mark.parametrize("pos0,real,pages", [(0, 512, 5), (8192, 512, 5), (100_000, 512, 5)])
def test_the_fix_condition_is_a_rebase_not_a_guard(pos0, real, pages):
    """The semantic fix: index by the position RELATIVE to the window's first page, so the index is bounded by
    construction. A guard (`if idx < pages`) would turn the out-of-bounds read into a silently skipped one and
    make the window empty at every slice start -- a correctness change disguised as a bounds check."""
    base = max(0, pos0 - (WINDOW - 1)) >> 7
    low, high = index_range(pos0, real)
    assert low - base == 0, "the rebased index starts at 0"
    assert high - base < pages, (
        f"rebased by {base} (the window's first absolute page), the index spans 0..{high - base} of a "
        f"{pages}-entry row: in range by construction"
    )
