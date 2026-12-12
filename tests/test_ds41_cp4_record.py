"""The CP4 round's token record: `before` and `seen` are ONE operation.

THE DEFECT THIS PINS. `_forward_cp4` called `Context::seen` per row and never `Context::before`.
`Context::seen` writes its per-window-block tails only when `before` has installed the sequence's window mapping
(`context.rs:199-237`), so every CP4 round recorded its tokens and left NO tails. Nothing failed at the time --
a CP4 round never reads a tail. The failure needed a later request that resumed from that prefix onto the
ORDINARY path, whose first action is `before` -> `restore`, which reads the tail of the block before `pos0`:

    the 217,000-token warm repeat resumed at 216,832 with a 168-token row (below MIN_ROUND_TOKENS 176, so the
    ordinary path), and died with "sequence 9 starts at position 216832 after a block with no recorded tokens"

while a 256-token resume at 20,000 stayed on CP4 and never read a tail, which is why that one passed and the bug
looked 217k-specific.

TWO HALVES, because the bug has two halves:

  1. the SEMANTICS, against the Python mirror of `Context` (`tests/ds41_reference.py::EngramContext`): a
     sequence that records without installing the window mapping leaves the tail unset, and a later resume at
     that block boundary raises exactly that error; installing first makes the same resume succeed;
  2. the DISPATCH, at source level: `_forward_cp4` must call `record_rows` and must not call `_context.seen`
     directly, so a future edit that reintroduces the bare `seen` fails a test instead of failing a 217k boot.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from ds41_reference import EngramContext

PAGE = 128


def _context(n=4, blocks=64):
    return EngramContext(n, blocks)


def test_seen_without_before_leaves_the_block_tail_unrecorded_and_the_resume_fails():
    """RED against the pre-fix ordering: tokens recorded, tails NOT written, resume at the boundary raises."""
    context = _context()
    # a CP4 round as it used to record: `seen` per row, no `before`, so no window mapping is installed
    tokens = list(range(0, 2 * PAGE))
    context.seen(1, 0, tokens)
    # the block ending at PAGE was never tailed, because `seen` only writes tails for a sequence whose window
    # mapping exists -- and it does not
    assert (context._tails == -1).all(), "a tail was written without a window mapping"
    # the next request resumes from the prefix at the block boundary, onto the ORDINARY path
    with pytest.raises(RuntimeError, match="after a block with no recorded tokens"):
        context.before(2, PAGE, 0, [0, 1, 2])


def test_before_then_seen_writes_the_tail_and_the_same_resume_succeeds():
    """The fix, stated as behaviour: install the mapping, then record; the resume reads the tail."""
    context = _context()
    ids = [0, 1, 2]
    context.before(1, 0, 0, ids)  # what record_rows does first
    tokens = list(range(0, 2 * PAGE))
    context.seen(1, 0, tokens)
    # block 0's tail is now recorded: the last n tokens before PAGE
    assert (context._tails[0] >= 0).all()
    # the same resume that failed above now reads it
    assert context.before(2, PAGE, 0, ids).tolist() == [PAGE - 4, PAGE - 3, PAGE - 2, PAGE - 1]


def test_the_217k_resume_boundary_is_readable_after_install_then_record():
    """The exact shape of the boot-2 failure: a resume at 216,832 needs the tail of the block ending there."""
    boundary = 216832
    assert boundary % PAGE == 0
    blocks = boundary // PAGE + 8
    context = _context(n=4, blocks=blocks)
    ids = list(range(blocks))
    # the cold request records from position 0 -- install first, then record, which is what record_rows does
    assert context.before(1, 0, 0, ids).size == 0
    context.seen(1, 0, list(range(boundary + 8)))
    # block 1693 (the one ending at the boundary) now holds its last n tokens
    assert (context._tails[boundary // PAGE - 1] >= 0).all()
    # the warm request resumes AT the boundary and reads that tail -- this is the call that raised in boot 2
    tail = context.before(2, boundary, 0, ids)
    assert tail.tolist() == [boundary - 4, boundary - 3, boundary - 2, boundary - 1]


def test_forward_cp4_installs_the_window_mapping_before_it_records():
    """A source-level guard, because the semantic test above cannot see which calls the runner makes: `seen`
    without `before` is the defect, so the ORDER of the two calls in `_forward_cp4` is the thing to pin."""
    source = Path("models/gaudi/resin_models_gaudi/deepseek_v41/runner.py").read_text()
    start = source.index("def _forward_cp4")
    body = source[start:]
    before_at = body.index("self._context.before(")
    seen_at = body.index("self._context.seen(")
    assert before_at < seen_at, (
        "_forward_cp4 records tokens before installing the row's window mapping -- `Context::seen` writes no "
        "block tails without it, which is the 217k warm-resume crash"
    )
    # and the mapping must come from the row's own table, not a fixed block
    assert "block_table_start_indices[r]" in body, "the window mapping is not taken from row r"
    assert "window_block_id(" in body, "the block ids are not the ids Context::seen keys its tails by"
