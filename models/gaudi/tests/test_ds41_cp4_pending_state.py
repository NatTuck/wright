"""The odd round's pending state: written, carried, and the fallback that hid it is gone.

An odd `n_real` leaves a ratio-2 group half-done. The record is written only on the rank that owns the last
real position, while the DECODE that completes the group runs on every rank -- so it has to be broadcast.
Until it was, an odd round delegated to the ordinary path, which was correct and slow AND kept the mechanism
unexecuted: three comments in this package disagreed about whether the broadcast was needed, impossible or
harmful, and none had ever been tested because nothing ever ran the path.

These are static gates, because `_cp4_program` needs the real cache geometry and no host test constructs it.
Each one fails on the tree before the fix -- a gate that passes either way is decoration.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3] / "models" / "gaudi" / "resin_models_gaudi" / "deepseek_v41"
RUNNER = ROOT / "runner.py"
MODEL = ROOT / "model.py"
CP4 = ROOT / "cp4.py"


def _squash(text: str) -> str:
    """source with runs of whitespace collapsed, so a pin does not depend on formatting"""
    return re.sub(r"[ \t]+", " ", text)


def test_the_pending_row_carries_the_owner_so_two_owners_cannot_collide():
    """THE PROPERTY THAT MAKES THE BROADCAST SAFE, and nothing pinned it before.

    `cache.pending_row` is `(block_id * n_owners + owner_index) * PENDING_SLOTS + slot`. The owner index and
    the block id are both IN the row number, so broadcasting one owner's record cannot land on a row another
    owner owns -- which is what the old `model.py` warning feared and what the reference's root-owner
    broadcast relies on.
    """
    from resin_models_gaudi.deepseek_v41.cache import CacheGeometry

    class G:  # the two fields pending_row reads
        pending_owners = (2, 8, 14)
        pass

    g = G()
    for block in (0, 7, 12345):
        for pos in (0, 2, 4094):
            rows = [int(CacheGeometry.pending_row(g, block, i, pos)) for i in range(len(g.pending_owners))]
            assert len(set(rows)) == len(rows), (
                f"block {block} pos {pos}: two owners share a pending row {rows} -- a broadcast would "
                "overwrite another owner's record"
            )
        # and different blocks never collide either, which is what makes the row a complete address
        assert int(CacheGeometry.pending_row(g, block, 0, 0)) != int(
            CacheGeometry.pending_row(g, block + 1, 0, 0)
        )


def test_the_record_is_1024_f32_which_is_what_COMP_STATE_LEN_now_says():
    """A record is [kv 512 | score 512] f32 = 1024 f32 = 8 x (KV_ROW_BYTES/4).

    It was 64 -- eight records -- and the only consumer broadcast that count from offset 0. Both the count
    and the offset were wrong and nothing noticed, because the handler had never been emitted.
    """
    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    assert C4.KV_ROW_BYTES == 512
    assert C4.COMP_STATE_LEN * C4.KV_ROW_BYTES // 4 == 1024, (
        f"COMP_STATE_LEN {C4.COMP_STATE_LEN} x KV_ROW_BYTES/4 is "
        f"{C4.COMP_STATE_LEN * C4.KV_ROW_BYTES // 4} f32, not one 1024-f32 record"
    )


def test_the_round_emits_the_pending_record_broadcast():
    """The broadcast must be EMITTED after each ratio-2 KV source, not merely handled.

    Asserting only that `cmp_rows` names a row would pass with three ranks still wrong: the writer can be
    perfectly correct and the other ranks still read their own unwritten rows.
    """
    src = _squash(MODEL.read_text())
    assert "broadcast:compressor_state" in src, (
        "the round's program never emits the pending-record broadcast; an odd round's record is written on "
        "the owner and read by every rank's decode"
    )
    # and it must be in the owner branch, after the compressor's gather
    at = src.index("broadcast:compressor_state")
    window = src[max(0, at - 4000) : at]
    assert "if owner:" in window, "the broadcast is not inside the KV-owner branch"
    assert "allgather:compressed" in window, "the broadcast does not follow the compressor's gather"
    # it must be gated on there being a pending record at all, or an even round would broadcast a stale row
    assert "pending_block is not None" in src, (
        "the broadcast is not gated on `pending_block`, so an even round (which leaves nothing pending) "
        "would broadcast a stale record"
    )


def test_an_odd_round_takes_the_round_and_the_delegation_is_gone():
    """The fallback must be DELETED, not gated or disabled.

    It was correct and slow, and it was also what kept this mechanism unexecuted: three comments disagreed
    about the broadcast because nothing ever ran the path. A fallback that comes back hides the bug again.
    """
    src = _squash(RUNNER.read_text())
    start = src.index("def _forward_cp4")
    body = src[start : src.index("self._cp4_bind_window_page(rnd, plan)", start)]
    assert "rnd.n_real % 2" not in body, (
        "`_forward_cp4` still branches on an odd n_real -- the delegation is back, and with it the untested "
        "path"
    )
    # and the ordinary path must not be reachable once the round is established. The anchor is the odd-round
    # block, which starts after the routing: before it sit the TWO deliberate ordinary-path outcomes (a decode
    # step, which is a different phase, and `plan_route`'s selection / allowed-tail cases, which are the
    # policy and not a fallback); after it, nothing may return to the ordinary path.
    tail = body.split("AN ODD ROUND TAKES THE ROUND")[-1]
    assert "self.executor.forward" not in tail, (
        "the round still delegates to the ordinary path after it is established"
    )
    # and the routing is the one derivation: `plan_route` decides, and a refusal raises
    assert "C4.plan_route(" in body, (
        "`_forward_cp4` does not ask `plan_route`, so a prefill it cannot carry would fall through"
    )
    assert "if rnd is None:" in body, (
        "`_forward_cp4` has no ordinary-path branch for selection and an allowed tail"
    )


def test_the_upload_names_a_pending_row_per_owner():
    """Per OWNER, because `state_row` carries the owner's index: one shared table cannot name three rows."""
    src = _squash(RUNNER.read_text())
    assert "for oi, owner_layer in enumerate(m.geo.pending_owners)" in src, (
        "the pending rows are not uploaded per ratio-2 owner"
    )
    assert "m.geo.state_row(m.cp4.pending_block, owner_layer, rnd.real_end - 1)" in src, (
        "the upload does not compute the owner's pending row"
    )
    # the table must be sized and indexed per owner, or the three uploads overwrite each other
    msrc = _squash(MODEL.read_text())
    assert "4 * C4.R * nsl * len(self.geo.pending_owners)" in msrc, "cp4_cmp_rows is not sized per owner"
    assert "len(self.geo.pending_owners) * slice_ + oi" in msrc, "cp4_cmp_rows is not bound per owner"
