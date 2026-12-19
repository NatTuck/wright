"""CP4 prefill's plan, on the host, with expectations written from the design rather than from the code.

The reference's structure is ``refs/Gaudi2-dsv41/csrc/engine/dsv41_cp4_prefill.cpp``; every expectation below
is derived in *position space* (which absolute token a row may see, which rank owns which token, how many
rows an expert's run needs) so that it is independent of the offsets and index arithmetic the module uses.
No card is needed and nothing here runs a recipe.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41 import cp4

# the checkpoint's own numbers (DeepSeek-V4.1-Flash-1017 config.json), so the byte ledger is the real one
CFG = SimpleNamespace(
    hidden_size=5120,
    num_attention_heads=64,
    head_dim=512,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    sliding_window=128,
    num_routed_experts=384,
    num_experts_per_token=6,
    moe_intermediate_size=2304,
    n_shared_experts=1,
    hc_mult=4,
    num_hidden_layers=40,
    compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3,
    kv_source_layers=(2, 8, 14, 20),
    index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
    engram_layer_ids=(1, 14),
    dspark_target_layer_ids=(37, 38, 39),
)


def round_of(tp=1024, start_pos=0, n_real=None):
    return cp4.Round(tp, start_pos, n_real if n_real is not None else 4 * tp)


# ------------------------------------------------------------------ the round and its owner
def test_a_round_is_four_ranks_of_contiguous_owned_tokens():
    r = round_of()
    assert r.round_tokens == 4096 and r.n_slices == 2
    owned = [r.span(rank) for rank in range(4)]
    assert owned == [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096)]
    # contiguous and disjoint: every global token of the round belongs to exactly one rank
    flat = [g for a, b in owned for g in range(a, b)]
    assert flat == list(range(r.round_tokens))


def test_the_owner_is_the_rank_holding_the_last_real_token():
    full = round_of()
    assert full.owner == cp4.Owner(rank=3, local=1023, slice=1, slice_real=512)
    assert not full.is_padded and not full.tail_spans_slices
    # one token short of a whole round: the last token is rank 3's local 1022, still in slice 1
    tail = round_of(n_real=4095)
    assert tail.owner == cp4.Owner(rank=3, local=1022, slice=1, slice_real=511)
    # exactly one round's worth of rank 0..2 and two rows of rank 3: rank 3 owns the tail
    short = round_of(n_real=3074)
    assert short.owner == cp4.Owner(rank=3, local=1, slice=0, slice_real=2)
    # a round that ends inside rank 1
    mid = round_of(n_real=1500)
    assert mid.owner == cp4.Owner(rank=1, local=475, slice=0, slice_real=476)


def test_a_padded_round_shorter_than_the_window_ring_is_refused():
    with pytest.raises(cp4.Cp4GeometryError, match="window ring"):
        round_of(n_real=100)
    # the boundary itself is allowed
    assert round_of(n_real=cp4.WIN_RING).n_real == cp4.WIN_RING


def test_a_round_starts_on_an_even_position_because_the_compressor_groups_are_pairs():
    with pytest.raises(cp4.Cp4GeometryError, match="even position"):
        round_of(start_pos=3)
    assert round_of(start_pos=4).start_pos == 4


def test_only_the_implemented_tp_values_are_accepted():
    for tp in (512, 1024, 2048, 4096):
        assert round_of(tp).n_slices == tp // 512
    for tp in (256, 1536, 8192):
        with pytest.raises(cp4.Cp4GeometryError):
            round_of(tp)


def test_a_round_s_tail_never_reaches_into_the_slice_before_the_owners():
    """The predicate that gates the cross-slice pad: `n > owner.slice_real`, CONSTANT FALSE.

    It used to be `owner.slice_real < WIN_RING` (176 rows), which is true for some padded rounds and made the
    pad path (`tail_pad_copies`, `win_pad_tail`, a program `pad` section) look live. The real condition cannot
    hold: `n = (real_end-1) % 128 + 1` and `slice_real = (n_real-1) % 512 + 1` share the residue
    `(n_real-1) % 128`, and a round starts on a multiple of 256, so `slice_real >= n` for every admitted round.
    Held over every tp, start and real length the geometry admits."""
    cases = 0
    for tp in cp4.TP_CHOICES:
        for start in (0, 256, 1024, 4096, 8192):
            for n_real in range(cp4.MIN_ROUND_TOKENS, 4 * tp + 1):
                try:
                    r = cp4.Round(tp, start, n_real, 4)
                except cp4.Cp4GeometryError:
                    continue
                cases += 1
                assert not r.tail_spans_slices, (tp, start, n_real)
                # and the publication, which is what the pad would have fed, is total
                assert r.publishable, (tp, start, n_real)
                assert cp4.tail_pad_copies(r, r.owner.slice - 1, r.owner.slice_real) == []
                assert {c[0] for c in cp4.publish_copies(r)} == {"src"}
    assert cases > 10000, cases


def test_a_short_owner_slice_still_holds_its_whole_tail():
    """The case the old 176-row predicate called a cross-slice tail: rank 3's slice 0 holding 40 real rows.

    Its LAST PAGE is the 40 positions that exist, `n = (real_end-1) % 128 + 1 = 40`, so the owner's slice
    holds all of them -- the tail never needs the slice before it, whatever the reference's 176-row ring
    depth says.
    """
    r = round_of(n_real=3 * 1024 + 40)
    assert r.owner == cp4.Owner(rank=3, local=39, slice=0, slice_real=40)
    assert (r.real_end - 1) % cp4.WINDOW + 1 == 40
    assert not r.tail_spans_slices
    assert cp4.tail_pad_copies(r, r.owner.slice - 1, r.owner.slice_real) == []
    # and it publishes: one latent run of 40 rows plus their scales
    copies = cp4.publish_copies(r)
    assert [c[3] for c in copies] == [40 * cp4.KV_ROW_BYTES, 40 * 4]
    # 176 real rows in the owner's slice is likewise no cross-slice tail
    r = round_of(n_real=3 * 1024 + cp4.WIN_RING)
    assert r.owner.slice_real == cp4.WIN_RING and not r.tail_spans_slices


def test_a_tail_that_splits_a_ratio_two_group_is_the_owners_tail_not_the_ranks():
    """A round of an odd number of real tokens ends a ratio-2 group half-done, and the half-done group
    belongs to the rank that owns the odd token — not to rank 3 by construction."""
    for n_real in (4095, 4093, 3073, 2049):
        r = round_of(n_real=n_real)
        assert r.n_real % 2 == 1
        owner = r.owner
        # the last real token's position is start + n_real - 1, and it is the group's first token
        assert owner.rank * r.tp + owner.local == n_real - 1
        # the state's root would be that rank, not rank 3 -- and no broadcast is made at all, because the
        # geometry proves no group straddles a rank (groups_span_ranks)
        assert cp4.comp_seam(r, 2, 2).state_root == owner.rank
        assert not cp4.groups_span_ranks(r, 2)
    r = round_of(n_real=4094)
    assert cp4.comp_seam(r, 2, 2).state_root == r.owner.rank == 3


def test_no_ratio_two_group_ever_straddles_a_rank_boundary():
    """The proof the dropped broadcast rests on, checked over every admitted geometry: each rank's range
    starts on a group boundary and holds whole groups, so the pending state one rank leaves is its own."""
    for tp in cp4.TP_CHOICES:
        for start in (0, 2, 4096, 8192, 131072):
            for n_real in (cp4.MIN_ROUND_TOKENS, 4 * tp - 1, 4 * tp, 3 * tp + 40, 1500):
                if n_real > 4 * tp:
                    continue
                r = cp4.Round(tp, start, n_real)
                for ratio in (1, 2):
                    assert not cp4.groups_span_ranks(r, ratio)
                    # each rank's first position is a group boundary
                    for rank in range(4):
                        first = r.my_start(rank)
                        assert first % ratio == 0
                        assert first % 2 == 0


# ------------------------------------------------------------------ the window seam
def test_rank_zero_slice_zero_takes_the_previous_round_out_of_its_own_ring():
    """The prior copy reads the ARENA window page the ring publication writes, page-relative, and it carries
    the page's SCALE row.

    Two defects this pins: the source used to be the per-layer ring as `position % 176` read out of the
    *linear staging* (a different buffer -- the staging holds the current layer's slices), and the copy took
    only the 128 latent rows, so staging page 0's scale row kept the previous layer's scales. The window
    gather reads every key's scale from `lat0 + 128` (`ds_gather_win_blk.c`) and `kmin` is 0 for every
    continuation round, so nothing masked either fault.
    """
    empty = cp4.window_prior(0)
    assert empty.count == 0  # nothing before position 0, not even a scale row
    at = cp4.window_prior(200)
    # the page holds positions [200-128, 200) at rows 0..127 of a 129-row page; the scale row is row 128
    assert at.count == 129
    assert at.src == tuple(range(128)) + (128,)
    assert at.dst == tuple(cp4.stage_row(r) for r in range(128)) + (cp4.stage_scale_row(0),)
    assert at.base == "win_arena"
    # a short prefix fills only the rows it has, right-aligned, and still carries the scale row
    short = cp4.window_prior(50)
    assert short.count == 51
    assert short.dst == tuple(cp4.stage_row(r) for r in range(128 - 50, 128)) + (
        cp4.stage_scale_row(0),
    )
    assert short.src == tuple(range(78, 128)) + (128,)


def test_a_later_rank_takes_its_predecessors_last_page_out_of_the_gather():
    prev = cp4.window_prev()
    # the gathered block holds the whole staging (`SEAM_PAGES = 4` pages, 516 rows) per rank, so a
    # predecessor's slice ends with the block's LAST page
    assert cp4.SEAM_PAGES == 4 and cp4.SEAM_ROWS == 516
    assert prev.src == tuple(range(3 * 129, 4 * 129))
    assert prev.dst == tuple(range(129))
    # a slice's own last page is page 4 (local rows 384..511); page 3 holds rows 256..383, 128 positions
    # early -- the shift was one page short and handed the slice's first column the wrong keys
    assert cp4.window_shift().src == tuple(range(4 * 129, 5 * 129))
    seam = cp4.window_seam(round_of(), rank=2)
    assert seam.copies[0] == prev and seam.copies[1] == cp4.window_shift()
    assert seam.ring_slot == 3  # every rank publishes rank 3's tail
    # rank 0 at position 0 has no predecessor and no prior round
    assert cp4.window_seam(round_of(), rank=0).copies[0] is None
    assert cp4.stage_row(0) == 0 and cp4.stage_row(127) == 127
    assert cp4.stage_row(128) == 129 and cp4.stage_row(639) == 4 * 129 + 127


def test_the_128_row_boundary_is_where_the_seam_switches_source():
    """127/128/129 positions: a round starting at 127 does not exist (odd), so the boundary is checked on
    the copies themselves and on the window a row may see."""
    for start in (126, 128, 130):
        prior = cp4.window_prior(start)
        assert prior.count == min(start, 128) + 1  # the latent rows and the page's scale row
        assert prior.dst[-2] == 127  # always the slot next to the current slice
        assert prior.dst[-1] == cp4.stage_scale_row(0)
    assert cp4.window_prior(127).count == 128
    assert cp4.window_prior(128).count == 129
    assert cp4.window_prior(129).count == 129


def test_every_window_copy_is_one_contiguous_run():
    """Every window copy is ONE descriptor: both sides are contiguous runs of 512-byte rows, so the per-row
    form (129 single-row descriptors a slice, 10,320 a round) collapses to one `copy_multi` descriptor that
    covers exactly the same bytes. `native.cp4_program` emits the coalesced form when `contiguous_rows`
    returns a run and falls back to the per-row form otherwise."""
    copies = [
        cp4.window_prior(0),
        cp4.window_prior(50),
        cp4.window_prior(128),
        cp4.window_prior(4096),
        cp4.window_prev(),
        cp4.window_shift(),
        cp4.window_ring_store(4096),
    ]
    for copy in copies:
        run = copy.contiguous_rows()
        if copy.count == 0:
            assert run is None
            continue
        assert run is not None, copy
        src0, dst0, rows = run
        assert rows == len(copy.src) == copy.count
        # the run covers exactly the per-row byte set
        old = set(zip(copy.src, copy.dst, strict=True))
        new = {(src0 + k, dst0 + k) for k in range(rows)}
        assert new == old, (copy.base, src0, dst0, rows)
    # a copy with a `-1` row (no row) or a gap is not coalesced: the per-row form handles it
    assert cp4.IndexCopy((1, -1, 3), (0, 1, 2)).contiguous_rows() is None
    assert cp4.IndexCopy((1, 2, 4), (0, 1, 2)).contiguous_rows() is None


def test_the_round_ending_tail_is_one_whole_window_page():
    """Wright's arena page is 128 keys plus their scale row, and its window is 128 positions, so the round
    publishes the owner's last page: 129 rows, in place."""
    ring = cp4.window_ring_store(4096)
    assert ring.count == 129
    assert ring.src == tuple(range(129)) and ring.dst == tuple(range(129))
    # the seam gathers the WHOLE staging (every page, contiguous), so the published page's every column has
    # a source: with two pages, a tail that starts before column 256 had none
    seam = cp4.window_seam(round_of(), rank=2)
    assert seam.send_rows == cp4.SEAM_ROWS == 4 * 129
    assert cp4.SEAM_ROWS % 129 == 0
    assert cp4.SEAM_ROWS == cp4.WIN_STAGE_ROWS - 129  # every page but page 0 (the 128 before the slice)


# ------------------------------------------------------------------ the masks, in position space
def _visible_positions(rnd, rank, sl, row):
    """The absolute positions a row may see, read out of the mask in position space.

    A mask index ``c`` of query tile ``qt`` addresses linear-window slot ``qt*64 + c``; that slot holds
    absolute position ``slice_start - 128 + slot``. So the mask's visible set *is* a set of absolute
    positions and can be compared with the window invariant directly.
    """
    mask = cp4.window_mask(rnd, rank)
    g = rank * rnd.tp + sl * cp4.R + row
    qt, _ = divmod(row, 64)
    slice_start = rnd.my_start(rank) + sl * cp4.R
    base = (sl * cp4.R + row) * cp4.WIN_BUF_CAP
    out = []
    for c in range(cp4.WIN_BUF_CAP):
        if mask[base + c] == cp4.BF16_ZERO:
            out.append(slice_start - cp4.WINDOW + qt * 64 + c)
    return out, g, slice_start


@pytest.mark.parametrize("tp", [1024])
def test_every_real_row_sees_exactly_its_window(tp):
    r = round_of(tp=tp)
    for rank in range(4):
        for sl in range(r.n_slices):
            for row in range(0, cp4.R, 7):
                visible, g, slice_start = _visible_positions(r, rank, sl, row)
                p = slice_start + row
                expected = list(range(max(0, p - (cp4.WINDOW - 1)), p + 1))
                assert visible == expected, (rank, sl, row, p)


@pytest.mark.parametrize("start_pos", [0, 2, 126, 128, 1024])
def test_the_window_is_clipped_at_position_zero_and_at_a_later_start(start_pos):
    r = round_of(start_pos=start_pos)
    visible, _, slice_start = _visible_positions(r, 0, 0, 0)
    p = slice_start
    assert visible == list(range(max(0, p - 127), p + 1))
    if start_pos >= cp4.WINDOW:
        assert len(visible) == cp4.WINDOW
    else:
        assert len(visible) == min(start_pos + 1, cp4.WINDOW)


def test_the_position_127_128_129_boundary_is_exact():
    """The first rows of a round at 128: row 0 sees 128 positions, row 1 the same, and the row before the
    boundary sees one fewer only when the absolute position is small."""
    r = round_of(start_pos=128)
    for row, expected_len in ((0, 128), (1, 128), (2, 128)):
        visible, _, _ = _visible_positions(r, 0, 0, row)
        assert len(visible) == expected_len
    r = round_of(start_pos=0)
    assert [len(_visible_positions(r, 0, 0, row)[0]) for row in (0, 1, 2)] == [1, 2, 3]
    assert [len(_visible_positions(r, 0, 0, row)[0]) for row in (126, 127, 128)] == [127, 128, 128]


def test_the_padded_rows_admit_one_finite_column_and_no_linear_slot():
    r = round_of(n_real=3 * 1024 + 40)
    mask = cp4.window_mask(r, 3)
    for row in range(40, cp4.R):
        base = row * cp4.WIN_BUF_CAP
        assert mask[base] == cp4.BF16_ZERO
        assert all(v == cp4.BF16_NEG_INF for v in mask[base + 1 : base + cp4.WIN_BUF_CAP])
        assert cp4.window_linear_slots(r, 3, 0, row) == (-1, -1)
    # a real row does have its linear slot
    assert cp4.window_linear_slots(r, 3, 0, 39) == (cp4.WINDOW + 39, 0)


def test_the_compressed_mask_shows_exactly_the_completed_groups():
    for ratio, tp in ((2, 1024), (1, 1024)):
        r = round_of(tp=tp)
        mask = cp4.compressed_mask(r, 1, ratio)
        for sl in range(r.n_slices):
            for row in (0, 1, 63, 64, 127, 128, 511):
                p = r.position(1, sl, row)
                base = (sl * cp4.R + row) * cp4.COMP_TILE_W
                visible = [c for c in range(cp4.COMP_TILE_W) if mask[base + c] == cp4.BF16_ZERO]
                assert visible == list(range(min((p + 1) // ratio, cp4.COMP_TILE_W)))


def test_the_ratio_two_state_position_is_the_groups_first_token():
    r = round_of()
    pos = cp4.ratio2_group_positions(r, 0)
    assert pos[0] == 0 and pos[1] == 0 and pos[2] == 1 and pos[3] == 2
    assert pos[:6] == [max(0, p - 1) for p in range(6)]


def test_comp_positions_are_minus_one_only_for_padding():
    r = round_of(n_real=1500)
    for rank in range(4):
        pos = cp4.compressed_positions(r, rank)
        real = r.real_positions(rank)
        assert pos[:real] == [r.my_start(rank) + i for i in range(real)]
        assert all(p == -1 for p in pos[real:])


# ------------------------------------------------------------------ the compressed seams
def test_only_the_four_kv_source_layers_pay_a_compressed_seam():
    assert cp4.kv_source_layers(CFG) == (2, 8, 14, 20)
    r = round_of()
    seam = cp4.comp_seam(r, 2, 2)
    # 1024 tokens at ratio 2 = 512 entries = four 128-entry pages of 97 rows each
    assert seam.entries_per_rank == 512 and seam.pages_per_rank == 4
    assert seam.rows_per_rank == 4 * cp4.PAIR_ROWS == 388 and seam.dst_page == 0
    assert not seam.broadcast_state and seam.state_root == 3
    seam = cp4.comp_seam(r, 20, 1)
    assert seam.entries_per_rank == 1024 and seam.pages_per_rank == 8
    assert not seam.broadcast_state
    # a later round starts where the previous one stopped, in whole pool pages
    seam = cp4.comp_seam(round_of(start_pos=4096), 8, 2)
    assert seam.dst_page == 4096 // 2 // 128 == 16
    assert seam.dst_row == 16 * cp4.PAIR_ROWS
    with pytest.raises(cp4.Cp4GeometryError):
        cp4.comp_seam(r, 0, 0)


def test_a_compressed_seam_needs_whole_groups_per_rank():
    with pytest.raises(cp4.Cp4GeometryError):
        cp4.comp_seam(round_of(tp=1024), 2, 3)


# ------------------------------------------------------------------ the global routed MoE
def test_the_tiles_cover_every_experts_rows_exactly_once():
    counts = [0, 1, 32, 33, 128, 129, 512, 513, 640, 641, 1024, 1025, 2048]
    tiles = cp4.moe_tiles(counts)
    assert cp4.moe_tile_coverage(tiles, counts) == counts
    # no tile is over capacity, and every tile but the last of a run is full
    for t in tiles:
        assert 0 < t.count <= t.cap


def test_the_tile_capacities_are_the_smallest_that_hold_the_tail():
    tiles = {t.expert: t for t in cp4.moe_tiles([0, 5, 40, 100, 200, 300, 400, 700])}
    assert tiles[1].cap == 32
    assert tiles[2].cap == 64
    assert tiles[3].cap == 128
    assert tiles[4].cap == 256
    assert tiles[5].cap == 384
    assert tiles[6].cap == 512
    # 600 rows: one 512 tile and an 88-row tail in the 128 tile
    assert [(t.cap, t.count, t.base) for t in cp4.moe_tiles([600])] == [
        (512, 512, 0),
        (128, 88, 512),
    ]


def test_a_same_expert_pair_needs_more_than_128_rows_in_its_second_tile():
    # 641 rows: the pair is taken (512 + 129 > 128 in the second tile)
    assert [t.cap for t in cp4.moe_tiles([641])] == [1024]
    # 640 rows: exactly at the threshold, so a 512 tile and a 128 tail instead
    assert [t.cap for t in cp4.moe_tiles([640])] == [512, 128]
    pair = cp4.moe_tiles([641])[0]
    assert pair.count == 641 and pair.cap == 1024 and pair.pair == 0


def test_a_capacity_the_configuration_lacks_falls_through_to_the_next():
    caps = cp4.MoeCaps.without(32, 64, 384)
    got = {t.expert: t.cap for t in cp4.moe_tiles([0, 5, 40, 300, 380], caps)}
    assert got[1] == 128  # no 32 or 64 template: the 128 tile holds 5 rows
    assert got[2] == 128
    assert got[3] == 512  # no 384 template: the 256 tile cannot hold 300
    assert got[4] == 512


def test_the_launch_slots_are_one_per_tile_and_one_per_pair():
    tiles = cp4.moe_tiles([0, 20, 200, 600, 600, 700])
    slots = cp4.moe_launch_slots(tiles)
    assert slots[32] == 1 and slots[256] == 1 and slots[512] == 2
    assert slots[128] == 2 and slots[1024] == 1


def test_the_pack_and_the_tiles_agree_on_every_row():
    experts, top, tokens = 4, 2, 6
    ids = [0, 1, 1, 2, 2, 3, 3, 0, 0, 0, 3, 3]
    wts = [0.5] * 12
    flat_tokens, flat_weights, counts = cp4.moe_pack(ids, wts, experts, top, tokens)
    assert counts == [4, 2, 2, 4]
    assert flat_tokens[0] == [0, 3, 4, 4]
    tiles = cp4.moe_tiles(counts)
    rows = cp4.moe_tile_rows(tiles, flat_tokens, flat_weights)
    seen = []
    for t, (toks, ws) in zip(tiles, rows):
        assert len(toks) == t.cap and len(ws) == t.cap
        assert toks[: t.count] == flat_tokens[t.expert][t.base : t.base + t.count]
        assert all(x == -1 for x in toks[t.count :])
        seen.extend((t.expert, x) for x in toks[: t.count])
    assert sorted(seen) == sorted(
        (e, t) for e in range(experts) for t in flat_tokens[e]
    )


def test_the_global_moe_sees_every_global_token_once_per_route():
    """The MoE runs over all 4*tp global tokens: the pack's row count is exactly n_real * top."""
    r = round_of(n_real=4000)
    ids = [i % 384 for i in range(r.n_real * 6)]
    _, _, counts = cp4.moe_pack(ids, [1.0] * len(ids), 384, 6, r.n_real)
    assert sum(counts) == r.n_real * 6


# ------------------------------------------------------------------ the replicated arena
def test_the_gather_shard_sizes_are_the_references():
    """The reference's own constants (``init_cp4_prefill_runtime``): 10 MiB of wq_b rows, 4 MiB a wo_a
    group, 10 MiB of wo_b columns, 2.8125 MiB a shared-expert half, 2.8125 MiB of sh_w2 columns and 64 B of
    attention sink, per layer per rank."""
    sizes = {s.name: s.shard_bytes for s in cp4.arena_slots(CFG, 0) if s.gather}
    assert sizes == {
        "wq_b": 10 << 20,
        "wq_b.s": 32 << 10,
        "wo_a.0": 4 << 20,
        "wo_a.1": 4 << 20,
        "wo_a.0.s": 4 << 10,
        "wo_a.1.s": 4 << 10,
        "wo_b": 10 << 20,
        "wo_b.s": 20 << 10,
        "sh_w13.w1": 2949120,
        "sh_w13.w3": 2949120,
        "sh_w13.s1": 2304,
        "sh_w13.s3": 2304,
        "attn_sink": 64,
    }
    # `sh_w2` and `sh_w2.s` are NOT in the schedule: a rank's TP4 `sh_w2` is `w2[:, r*576:(r+1)*576]` and 576
    # is not a multiple of 256, so `mx8_rows` pads it to 768 columns before permuting K into tau order -- the
    # shard is (5120, 768) = 3,932,160 B, and the old 2,949,120-byte gather truncated 25% of it. Four such
    # permutations also concatenate to (5120, 3072) where the graph binds (5120, 2304), because the unsharded
    # permutation's 256-column blocks straddle the 576-column shard boundaries. So it is uploaded unsharded.
    assert "sh_w2" not in sizes and "sh_w2.s" not in sizes
    # ... but both are still RESERVED in the layout, at their full size
    reserved = {s.name: s for s in cp4.arena_slots(CFG, 0)}
    assert reserved["sh_w2"].shard_bytes == 5120 * 2304
    assert reserved["sh_w2.s"].shard_bytes == 5120 * 4
    assert reserved["sh_w2"].block == 5120 * 2304  # ONE replica: the whole unsharded tensor
    # the totals are the reference's: qb_main+scales 1.5674 GiB, wo_a+wo_b+sink 2.8169 GiB, shared 1.3221 GiB
    lay = cp4.layer_layout(CFG)
    qb = 4 * (sizes["wq_b"] + sizes["wq_b.s"])
    attn = 4 * (
        sizes["wo_a.0"]
        + sizes["wo_a.1"]
        + sizes["wo_a.0.s"]
        + sizes["wo_a.1.s"]
        + sizes["wo_b"]
        + sizes["wo_b.s"]
        + sizes["attn_sink"]
    )
    shared = 4 * (
        sizes["sh_w13.w1"]
        + sizes["sh_w13.w3"]
        + sizes["sh_w13.s1"]
        + sizes["sh_w13.s3"]
        # the shared expert's w2 is still replicated, just not gathered: the same 2,949,120 B and 20 KB slots
        # exist in the layout (filled by a direct upload), so the reference totals are unchanged
        + 2949120
        + (20 << 10)
    )
    gib = 1 << 30
    assert abs(40 * qb / gib - 1.5674) < 1e-3
    assert abs(40 * attn / gib - 2.8169) < 1e-3
    assert abs(40 * shared / gib - 1.3221) < 1e-3
    assert abs((40 * qb + 40 * attn + 40 * shared) / gib - 5.7064) < 1e-3
    assert lay.layer_bytes == 153178368


def test_the_replicated_arena_is_the_references_5_7064_gib():
    # 5.70634 GiB: the reference's 5.7064 less the bytes 256-alignment of the scale tables saves
    assert abs(cp4.arena_bytes(CFG, 40) / 2**30 - 5.7064) < 1e-3


def test_every_slot_block_is_4096_aligned_and_disjoint():
    slots = cp4.arena_slots(CFG, 0)
    spans = sorted((s.dst, s.dst + s.block) for s in slots)
    for slot in slots:
        assert slot.dst % slot.align == 0
    for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
        assert b0 <= a1, (a0, b0, a1, b1)
    assert spans[-1][1] <= cp4.layer_layout(CFG).layer_bytes


def test_the_gather_schedule_moves_each_shard_byte_for_byte():
    """An all-gather writes rank r's shard at ``dst + r * count``. The schedule must land every rank's shard
    in its own block of four and move nothing anywhere else, so the arena is a pure copy of the TP4 weights.
    The oracle is built from the config directly, not from the slot list."""
    lay = cp4.layer_layout(CFG)
    calls = cp4.gather_calls(CFG, 40)
    # 13 gathered slots: the two `sh_w2` ones are uploaded directly (see the size test)
    assert len(calls) == 40 * len([x for x in cp4.arena_slots(CFG, 0) if x.gather]) == 40 * 13
    arena = np.zeros(40 * lay.layer_bytes, np.uint8)
    expect = {}
    for layer, name, dst, shard, width in calls:
        for r in range(4):
            base = dst + r * shard
            assert dst % 256 == 0 and dst >= layer * lay.layer_bytes
            expect[(layer, name, r)] = (base, shard)
            arena[base : base + shard] = r + 1  # rank r's tag
    # every byte of every shard block carries exactly its own rank's tag: no repacking, no gaps
    for (layer, name, r), (base, shard) in expect.items():
        assert (arena[base : base + shard] == r + 1).all()
    # the four blocks of a slot are consecutive: what a graph reads as one tensor
    for layer in range(2):
        for slot in cp4.arena_slots(CFG, layer):
            if not slot.gather:
                continue  # uploaded directly, not gathered: no four blocks to land
            base = layer * lay.layer_bytes + slot.dst
            for r in range(4):
                assert expect[(layer, slot.name, r)][0] == base + r * slot.shard_bytes


def test_a_rank_holds_whole_output_groups_so_the_graph_binds_them_by_address():
    """``wo_a`` splits by output group, not by rows: rank r holds groups 2r and 2r+1. The arena's four blocks
    per slot are groups g, g+4 — all valid — and global group g is bound at its own block."""
    lay = cp4.layer_layout(CFG)
    group_bytes = lay.offsets["wo_a.group_bytes"]
    assert group_bytes == 4 << 20
    # rank r holds groups 2r and 2r+1: slot "wo_a.0" is every rank's FIRST group (0, 2, 4, 6) and slot
    # "wo_a.1" its second (1, 3, 5, 7), each block one group apart
    assert [lay.wo_a(g) for g in (0, 2, 4, 6)] == [
        lay.offsets["wo_a.0"] + r * group_bytes for r in range(4)
    ]
    assert [lay.wo_a(g) for g in (1, 3, 5, 7)] == [
        lay.offsets["wo_a.1"] + r * group_bytes for r in range(4)
    ]
    # and every one of the eight lands inside the two slots' blocks, each distinct
    seen = {lay.wo_a(g) for g in range(8)}
    assert len(seen) == 8
    for g in range(8):
        assert lay.offsets["wo_a.0"] <= lay.wo_a(g) < lay.offsets["wo_a.0"] + 2 * 4 * group_bytes


def test_the_shared_expert_halves_land_in_the_canonical_layout():
    """Wright's shard is ``[w1 rows | w3 rows]``; the unsharded tensor is ``[w1 all | w3 all]``. Two gathers
    per shard put each half where the unsharded GEMM wants it, with no copy in between."""
    slots = {s.name: s for s in cp4.arena_slots(CFG, 0)}
    w1, w3 = slots["sh_w13.w1"], slots["sh_w13.w3"]
    # w1's four rank blocks are consecutive, then w3's four: one contiguous (4608, 5120) tensor
    assert w3.dst == w1.dst + w1.block
    assert w1.src_off == 0 and w3.src_off == w1.shard_bytes
    assert w1.elems == 576 * 5120
    s1, s3 = slots["sh_w13.s1"], slots["sh_w13.s3"]
    assert s3.dst == s1.dst + s1.block
    assert s1.src_off == 0 and s3.src_off == 4 * 576
    # the graph-level offsets present the two halves as the one tensor the shared-expert GEMM binds
    lay = cp4.layer_layout(CFG)
    assert lay.offsets["sh_w13"] == w1.dst and lay.offsets["sh_w13.s"] == s1.dst


# ------------------------------------------------------------------ the memory ledger and admission
def test_the_ledger_records_the_four_points_the_design_names():
    ledger = cp4.Ledger()
    for name in ("attach", "recipes", "cp4 weights", "cp4 recipes"):
        ledger.record(cp4.Reading(name, 10 << 30))
    assert [r.name for r in ledger.readings] == [
        "attach",
        "recipes",
        "cp4 weights",
        "cp4 recipes",
    ]
    assert "CP4" in ledger.by_name("cp4 weights").line()


def test_the_admission_refuses_by_name_and_never_shrinks_the_pool():
    gib = 1 << 30
    a = cp4.admission(
        free=3 * gib,
        reclaimed=int(3.6914 * gib),
        cfg=CFG,
        layers=40,
        tp=1024,
        workspace=int(4.1 * gib),
        vision_grid=int(6.69 * gib),
    )
    assert not a.fits
    text = a.refusal()
    assert "refused by name" in text
    assert "DEBUG_DISABLE_RESIN_DS41_CP4" in text
    # the refusal names the KV pool, the context and the batch as things it does not touch
    assert "not reduced" in text
    # enough free memory and it passes
    b = cp4.admission(
        free=int(9 * gib), reclaimed=0, cfg=CFG, layers=40, tp=1024, workspace=int(4.1 * gib)
    )
    assert b.fits and "fits" in b.line()


def test_the_vision_workspace_is_charged_only_above_the_recipe_slot():
    gib = 1 << 30
    assert cp4.vision_over(int(4.1 * gib), int(6.69 * gib)) == int(6.69 * gib) - int(4.1 * gib)
    assert cp4.vision_over(int(6.69 * gib), int(4.1 * gib)) == 0


def test_the_admission_terms_are_the_measured_weights_plus_activations():
    gib = 1 << 30
    a = cp4.admission(
        free=0, reclaimed=0, cfg=CFG, layers=40, tp=1024, workspace=0
    )
    assert a.weights == cp4.arena_bytes(CFG, 40)
    assert a.activations == cp4.activations_bytes(CFG, 1024)
    assert a.needed == a.weights + a.activations + a.slice_state + a.margin
    # the reference budgets 700 MiB of activations; Wright's f32 residual makes it a little more
    assert 0.6 * gib < a.activations < 1.0 * gib


def test_a_wider_round_costs_more_activations_than_a_narrow_one():
    small = cp4.activations_bytes(CFG, 1024)
    large = cp4.activations_bytes(CFG, 4096)
    assert large > small
    # the global MoE and the per-slice residual dominate: four times the tokens, roughly four times the
    # terms that scale with tokens
    assert large < 6 * small


# ------------------------------------------------------------------ the section plan
def test_the_section_order_is_layer_outer_and_slice_inner():
    r = round_of()
    sections = cp4.round_sections(r, CFG, 40)
    kinds = [s.kind for s in sections]
    assert kinds[0] == "embed" and kinds[-1] == "head"
    # layer 0: two slices of seam/attn/route, then the three global MoE sections, then the two combines
    layer0 = [s for s in sections if s.layer == 0]
    assert [(s.kind, s.slice) for s in layer0] == [
        ("seam", -1),
        ("win_copy", 0),
        ("attn", 0),
        ("route", 0),
        ("win_copy", 1),
        ("attn", 1),
        ("route", 1),
        ("moe_ag", -1),
        ("moe", -1),
        ("moe_rs", -1),
        ("combine", 0),
        ("combine", 1),
    ]


def test_attention_and_the_shared_expert_issue_no_collective():
    sections = cp4.round_sections(round_of(), CFG, 40)
    for s in sections:
        if s.kind in ("attn", "route", "combine", "embed", "engram", "moe", "win_copy"):
            assert s.collectives == (), s.name


def test_the_window_gather_precedes_the_attention_that_reads_it():
    sections = cp4.round_sections(round_of(), CFG, 40)
    for layer in range(40):
        seam = next(s for s in sections if s.layer == layer and s.kind == "seam")
        assert "allgather:window" in seam.collectives
        for sl in range(2):
            attn = next(
                s for s in sections if s.layer == layer and s.slice == sl and s.kind == "attn"
            )
            assert sections.index(seam) < sections.index(attn)


def test_only_the_kv_source_layers_gather_compressed_rows_and_only_ratio_two_broadcasts():
    sections = cp4.round_sections(round_of(), CFG, 40)
    for layer in range(40):
        seam = next(s for s in sections if s.layer == layer and s.kind == "seam")
        compressed = "allgather:compressed" in seam.collectives
        assert compressed == (layer in (2, 8, 14, 20))
        assert "allgather:index" not in seam.collectives
        assert "broadcast:compressor_state" not in seam.collectives


def test_the_reduce_scatter_follows_every_tile_and_precedes_the_combine():
    sections = cp4.round_sections(round_of(), CFG, 40)
    for layer in range(40):
        moe = next(s for s in sections if s.layer == layer and s.kind == "moe")
        rs = next(s for s in sections if s.layer == layer and s.kind == "moe_rs")
        combine = [s for s in sections if s.layer == layer and s.kind == "combine"]
        assert sections.index(moe) < sections.index(rs)
        for c in combine:
            assert sections.index(rs) < sections.index(c)
        # the global all-gathers come before the tiles that read them
        ag = next(s for s in sections if s.layer == layer and s.kind == "moe_ag")
        assert sections.index(ag) < sections.index(moe)


def test_the_collective_count_of_a_round_is_the_designs():
    sections = cp4.round_sections(round_of(), CFG, 40)
    collectives = cp4.section_collectives(sections)
    # Per layer: one 176-row window gather, four global MoE all-gathers and one reduce-scatter. The four KV
    # sources add one compressed gather each. NO state broadcast: a CP4 round's ratio-2 groups never
    # straddle a rank boundary, which the assertion below pins.
    kv = [2, 8, 14, 20]
    # 40 layers of one window gather + four MoE gathers + one reduce-scatter, the four KV sources' one
    # compressed gather each, and the head's three broadcasts and one logits gather
    expected = 40 * (1 + 1 + 1) + len(kv) * 1 + 4
    assert len(collectives) == expected == 128
    assert collectives.count("allgather:window") == 40
    # ONE packed global MoE gather a layer (the four tables share one payload), not four
    assert collectives.count("allgather:moe_all") == 40
    # ONE reduce-scatter of the round's whole accumulator: Wright's (features, tokens) tensors are TOKEN-major
    # (dim0 contiguous), so the scatter's chunks ARE the ranks' token ranges
    assert collectives.count("reduce_scatter:moe_out") == 40
    assert collectives.count("allgather:compressed") == 4
    # no state broadcast: a CP4 round's ratio-2 groups never straddle a rank boundary (groups_span_ranks)
    assert collectives.count("broadcast:compressor_state") == 0
    # one compressed gather a KV-source layer: Wright's history block interleaves the latent page and its
    # index page, so the same gather moves both (the reference keeps two pools and two gathers)
    assert "allgather:index" not in collectives


# ------------------------------------------------------------------ selection
def test_cp4_is_selected_only_by_its_switch_and_only_above_one_ordinary_row():
    assert not cp4.selected(False, 1024, 100000)
    # without the ordinary path's width the rule is one whole round
    assert cp4.selected(True, 1024, 4096)
    assert not cp4.selected(True, 1024, 4095)
    assert cp4.selected(True, 1024, 4097)
    # the strict switch lives on `debug_disabled`: anything that is not a spelling raises
    with pytest.raises(cp4.Cp4GeometryError, match="not a switch"):
        cp4.debug_disabled("2")
    # with it, the floor is the POLICY threshold CP4_MIN_TOKENS (2,048), not the ordinary path's capability
    # width (TMAX = 2048): two quantities, two names -- they coincide in value now, which is a fact about
    # the measurement, not about the derivation. Both sides of the boundary are asserted.
    assert cp4.CP4_MIN_TOKENS == 2048
    assert not cp4.selected(True, 1024, 2047, 4, 2048)
    assert cp4.selected(True, 1024, 2048, 4, 2048), "2,048 is CP4's (a padded round at start 0 is ~0.34 s)"
    assert cp4.selected(True, 1024, 2049, 4, 2048)
    assert cp4.selected(True, 1024, 4095, 4, 2048)
    assert cp4.selected(True, 1024, 8192, 4, 2048)
    assert cp4.min_prompt(None, 1024, 4, 2048) == 2048
    # a round is ranks * tp tokens, which is also the write span the cache layout must declare
    assert cp4.row_tokens(1024, 4) == 4096
    assert cp4.row_tokens(2048, 4) == 8192


def test_the_cp4_write_span_is_the_layout_s_window_group_max_write():
    """The Engine caps a prefill row at the window group's ``max_write_tokens`` (``planning_config``), so a
    layout that declares the ordinary bucket splits every CP4 round into two rows -- the two-2048-rows
    blocker. The geometry's ``max_write`` is the whole knob, and it must not grow the arena."""
    from resin_models_gaudi.deepseek_v41.cache import CacheGeometry

    geo = CacheGeometry(4, (0, 1), (1, 1), 128, cp4.row_tokens(1024))
    layout = geo.layout(64)
    window, history = layout.groups
    assert window.window_tokens - window.read_window_tokens + 1 == 4096
    # the arena's slab and its per-slab state are the geometry's, not the write span's: the round's span
    # costs pool retention (window blocks resident per sequence), never bytes
    plain = CacheGeometry(4, (0, 1), (1, 1), 128, 2048)
    assert (geo.slab_rows, geo.slab_bytes, geo.state_bytes(64)) == (
        plain.slab_rows,
        plain.slab_bytes,
        plain.state_bytes(64),
    )
    assert geo.arena_blocks(64) == plain.arena_blocks(64)
    # the retention it buys: a round's 4096 written tokens plus the 128-token read window
    assert -(-(window.window_tokens) // window.block_tokens) == 33
    assert -(-(plain.layout(64).groups[0].window_tokens) // plain.layout(64).groups[0].block_tokens) == 17


def _planner_rows(
    window_tokens: int, prompt: int, *, chunk: int = 4096, alignment: int = 1, round_rule: bool = False
):
    """The Engine's own plan rows for one prompt of ``prompt`` tokens, with a cache layout whose window group
    retains ``window_tokens``. The harness is ``tests/test_plan_metadata.py``'s: a runner that records plans."""
    from output_helpers import forward_output

    from resin import (
        BatchPhase,
        CacheGroupLayout,
        CacheLayout,
        CacheRetention,
        Engine,
        RunnerConfig,
        SamplingParams,
        SchedulerConfig,
    )

    layout = CacheLayout(
        parent_capacity=4096,
        groups=[
            CacheGroupLayout(
                128,
                retention=CacheRetention.WINDOW,
                read_window_tokens=128,
                window_tokens=window_tokens,
            ),
            CacheGroupLayout(256),
        ],
    )

    class Runner:
        runner_config = RunnerConfig(
            max_batch_tokens=chunk,
            prefill_chunk_size=chunk,
            continuation_prefill=True,
            cache_layout=layout,
            unrounded_single_chunk_prefill=round_rule,
        )

        def __init__(self):
            self.plans = []

        def bind_resources(self, binding):
            pass

        def forward(self, plan):
            self.plans.append(plan)
            return forward_output([9] * plan.num_sequences)

    runner = Runner()
    rows = []
    with Engine(
        runner,
        context_length=prompt + 64,
        prefix_cache=alignment > 1,
        scheduler_config=SchedulerConfig(max_batch_tokens=chunk, prefill_chunk_size=chunk),
    ) as engine:
        engine.submit(
            list(range(prompt)), sampling_params=SamplingParams(max_output_tokens=1)
        )
        while engine.has_work():
            engine.step()
    for plan in runner.plans:
        if plan.phase == BatchPhase.PREFILL:
            indptr = plan.token_indptr.tolist()
            rows.append(
                (
                    plan.context_lengths.tolist(),
                    [end - start for start, end in zip(indptr, indptr[1:])],
                )
            )
    return rows


def test_the_cp4_runner_takes_a_2048_token_prompt_as_one_plan_row():
    """`unrounded_single_chunk_prefill` (what the CP4 runner sets): a prompt that fits ONE chunk keeps its
    whole length, so a 2,048-token prompt is ONE padded round instead of [1792, 256] (a 1792-token round plus
    a 256-token ordinary tail row), and a 4,096-token prompt is ONE full round instead of [3840, 256]. The
    ordinary path keeps the rounding (a repeat's only hit)."""
    ordinary = _planner_rows(128 + 2048 - 1, 2048, alignment=256)
    assert ordinary == [([0], [1792]), ([1792], [256])]
    assert _planner_rows(128 + 2048 - 1, 2048, alignment=256, round_rule=True) == [([0], [2048])]
    assert _planner_rows(128 + 4096 - 1, 4096, alignment=256) == [([0], [3840]), ([3840], [256])]
    assert _planner_rows(128 + 4096 - 1, 4096, alignment=256, round_rule=True) == [([0], [4096])]
    # a prompt longer than one chunk is unchanged: the flag only drops the single-chunk rounding
    assert _planner_rows(128 + 4096 - 1, 8192, alignment=256, round_rule=True) == [
        ([0], [4096]),
        ([4096], [4096]),
    ]


def test_a_4096_token_prompt_is_one_plan_row_with_the_round_s_write_span():
    """Gate 2's blocker, as a host test: with the ordinary write span the planner splits a 4096-token prompt
    into two 2048-token rows (so the CP4 arm ran a continuation round instead of the single round), and with
    the round's span it is ONE row. The first case is RED on the pre-fix geometry."""
    ordinary = _planner_rows(128 + 2048 - 1, 4096)
    assert ordinary == [([0], [2048]), ([2048], [2048])]
    # the same prompt with the round's span: ONE row of 4096, which is exactly one round
    cp4_rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, 4096)
    assert cp4_rows == [([0], [4096])]
    # A 4096-TOKEN PROMPT IS ONE PLAN ROW AND ONE ROUND -- and since the policy threshold moved to 2,048 it is
    # also ROUTED to CP4 (4096 > 2048, and 4096 >= CP4_MIN_ROUND_TOKENS), so the row is one round on both
    # counts: the chunker's fact and the policy's agree here, and the two are asserted separately so a change
    # to either cannot silently move the other.
    assert cp4.selected(True, 1024, 4096, 4, 2048), "4096 is above the policy threshold"
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [0], [4096])
    assert reason is None and rnd is not None and rnd.n_real == 4096
    assert cp4.plan_round(1024, 0, 4096).n_real == 4096
    # a prompt above the threshold is a round, and the routing says so
    assert cp4.selected(True, 1024, 8192 + 4096, 4, 2048)
    assert cp4.plan_round(1024, 8192, 8192 + 4096).n_real == 4096


def test_a_row_below_the_policy_floor_is_an_allowed_tail_not_a_padded_round():
    """TWO FLOORS, TWO QUANTITIES: the geometric ring (176) and the policy floor on a round's row (2,048).

    A padded round is a full ``4 * Tp``-token round in SHAPE, so it costs ~0.8-1.0 s whatever its real length,
    while the ordinary path costs ~0.45 ms a token. The measured case is the prefix-cache tail: every aligned
    split ends in a 256-token row, which as a padded round cost 1.607 s (submit 839 + sample 667) for 1.25 %
    of a 20k prompt's tokens, and ~0.1 s as an ordinary row. A 2048-token prompt (or the 2048-token tail row
    of a longer prompt) is the other side of the floor: a padded round at start 0 is ~0.34 s against the
    ordinary path's ~1.0 s.

    What is pinned: the floor lives in `plan_route` (a row's ROUTE) and not in `plan_round` (the geometric
    question "can this row be a round at all"), so a padded 256-token round is still expressible and simply
    not chosen; the boundary is exact on both sides; and the geometric ring floor is untouched below it.
    """
    assert cp4.CP4_MIN_ROUND_TOKENS == 2048 and cp4.MIN_ROUND_TOKENS == cp4.WIN_RING == 176
    # the geometric question: a padded 256-token round is expressible (and a 175-token one is not)
    assert cp4.plan_round(1024, 20224, 20480).n_real == 256
    assert cp4.plan_round(1024, 20480 - 175, 20480) is None
    # the policy question, exact on both sides of the floor
    floor = cp4.CP4_MIN_ROUND_TOKENS
    assert cp4.plan_route(1024, 4, 2048, 1, [4096], [floor - 1]) == (None, None), "below the floor is a tail"
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [4096], [floor])
    assert reason is None and rnd is not None and rnd.n_real == floor and rnd.is_padded
    # the case this floor exists for: a prefix-cache 256-token tail of a 20k prompt stays ordinary
    assert cp4.plan_route(1024, 4, 2048, 1, [20224], [256]) == (None, None)
    # a 2048-token prompt is one padded round (the policy threshold admits 2,048), and so is a 2048 tail row
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [0], [2048])
    assert reason is None and rnd is not None and rnd.n_real == 2048 and rnd.is_padded
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [12288], [2048])
    assert reason is None and rnd is not None and rnd.n_real == 2048 and rnd.is_padded
    # and a 2560-token prompt is a round
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [0], [2560])
    assert reason is None and rnd is not None and rnd.n_real == 2560
    # a row LONGER than a round is still the one refusal (a chunking bug), floor or no floor
    _, reason = cp4.plan_route(1024, 4, 2048, 1, [0], [4096 + 1])
    assert reason is not None and "chunking bug" in reason


def test_the_short_round_is_the_geometry_a_2048_token_row_takes():
    """`ROUND_TPS` carries a 2,048-token round (`tp = 512`, one slice a rank) and `plan_route` picks it per
    ROW: a 2,048-token prompt is ONE unpadded 2,048-token round at start 0 instead of a padded 4,096 one,
    while every longer row keeps the 4,096-token round (the 20k/200k path is unchanged)."""
    assert cp4.TP_SMALL == 512 and cp4.ROUND_TPS == (512, 1024)
    assert cp4.row_tokens(cp4.TP_SMALL) == 2048
    tps = cp4.ROUND_TPS
    # the geometry a row takes: the smallest round that holds it
    assert [cp4.route_tp(n, tps) for n in (176, 2048, 2049, 4096, 4097)] == [512, 512, 1024, 1024, 1024]
    # THE 2,048-TOKEN PROMPT: one round, tp = 512, NO padding, one slice, owner rank 3 column 511
    rnd, reason = cp4.plan_route(tps, 4, 2048, 1, [0], [2048])
    assert reason is None and rnd == cp4.Round(512, 0, 2048, 4)
    assert rnd.tp == 512 and rnd.n_real == 2048 and not rnd.is_padded and rnd.n_slices == 1
    assert rnd.round_tokens == 2048 and rnd.owner == cp4.Owner(3, 511, 0, 512)
    # a 2,048-token TAIL ROW of a longer prompt takes the short round too (and is unpadded as well)
    rnd, reason = cp4.plan_route(tps, 4, 2048, 1, [12288], [2048])
    assert reason is None and rnd == cp4.Round(512, 12288, 2048, 4) and not rnd.is_padded
    # ... and a 2,048-token row at a PREFIX HIT's start (a multiple of 256) is the same unpadded round
    rnd, reason = cp4.plan_route(tps, 4, 2048, 1, [2048], [2048])
    assert reason is None and rnd == cp4.Round(512, 2048, 2048, 4)
    # a longer row keeps the 4,096-token round (padded below 4,096, exact at 4,096)
    for length, padded in ((2049, True), (3000, True), (4096, False)):
        rnd, reason = cp4.plan_route(tps, 4, 2048, 1, [0], [length])
        assert reason is None and rnd.tp == 1024 and rnd.n_real == length and rnd.is_padded is padded
    # the policy floor is the ROW's, whatever the geometry: 2,047 tokens is an allowed tail, not a padded
    # 2,048-token round (the 256-token prefix-cache tail of a long prompt stays ordinary)
    assert cp4.plan_route(tps, 4, 2048, 1, [4096], [2047]) == (None, None)
    assert cp4.plan_route(tps, 4, 2048, 1, [20224], [256]) == (None, None)
    # a row LONGER than every round is still the one refusal
    _, reason = cp4.plan_route(tps, 4, 2048, 1, [0], [4097])
    assert reason is not None and "chunking bug" in reason and "round span 4096" in reason
    # a single geometry passed as an INT keeps its single-geometry meaning: a 2,048 row is a PADDED 4,096
    # round (what the pre-short-round tree did, and the tests that pin it still ask that question)
    rnd, reason = cp4.plan_route(1024, 4, 2048, 1, [0], [2048])
    assert reason is None and rnd == cp4.Round(1024, 0, 2048, 4) and rnd.is_padded
    # and `round_tps` reads the model's geometries, falling back to its single `cp4_tp`
    assert cp4.round_tps(SimpleNamespace(cp4_tp=1024, nranks=4)) == (1024,)
    assert cp4.round_tps(SimpleNamespace(cp4_tp=1024, cp4_round_tps=(512, 1024))) == (512, 1024)


def test_the_short_round_s_geometry_is_one_slice_a_rank():
    """`n_slices == 1` at tp = 512: every per-slice derivation the round makes (the seam copies, the window
    store rows, the slot and stream tables, the index tables, the compressor pages and the history scatter)
    has one slice and the 512 columns of the rank's own tokens."""
    r = cp4.Round(512, 0, 2048, 4)
    # window seam: rank 0's slice 0 has no copy at position 0; rank r > 0 takes its predecessor's last page
    assert cp4.window_seam(r, 0).copies == (None,)
    for rank in (1, 2, 3):
        c = cp4.window_seam(r, rank).copies[0]
        assert c is not None and c.base == "win_src"
    assert cp4.window_seam(cp4.Round(512, 2048, 2048, 4), 0).copies[0].base == "win_arena"
    # publication: the round's tail page is the owner rank 3's last 128 columns (384..511 of its slice),
    # left-aligned into the arena page
    copies = cp4.publish_copies(r)
    assert [c[3] for c in copies] == [128 * cp4.KV_ROW_BYTES, 128 * 4]
    assert copies[0][0] == "src"
    # compressor seam: tp=512 is a whole number of ratio-1 (512) and ratio-2 (256) entries = whole pages
    for ratio, pages in ((1, 4), (2, 2)):
        seam = cp4.comp_seam(r, 2, ratio)
        assert seam.entries_per_rank == 512 // ratio and seam.pages_per_rank == pages
        assert seam.rows_per_rank == pages * cp4.PAIR_ROWS and seam.dst_page == 0
    # the window store rows: 512 real columns, pages 1..4 of the staging
    rows = cp4.stage_rows(r, 0, 0)
    assert rows[0] == 129 and rows[8 * 511] == 4 * 129 + 127 and rows[8 * 511 + 3] == 4 * 129 + 128
    assert cp4.stage_rows(r, 3, 0) == rows
    # the slot table: one slice (64 i32), klen = 128 + 512 and kmin 128 only at position 0
    slots = cp4.win_slots(r, 0)
    assert len(slots) == 64 and slots[4] == cp4.WINDOW + 512 and slots[6] == 128
    assert cp4.win_slots(r, 3)[6] == 0
    # the stream tables: one slice's pages, the five staging pages at the absolute pages of rank r's tokens
    st = cp4.stream_tables(r, 2, 512)
    assert len(st["win_pages"]) == 512 and len(st["wslots"]) == 8 * 512
    # rank 2's slice starts at 1024 -> page 8; page0 = 7 -> staging page q at absolute page 7 + q
    assert st["win_pages"][7] == 0 and st["win_pages"][8] == 129 and st["win_pages"][9] == 258
    assert st["wslots"][511 * 8 + 4] == 1024 + 511 + 1
    # the index tables: one slice of 512 columns, 4 query blocks of 128
    ix = cp4.index_tables(
        r, 3, heads=64, qb=cp4.QUERY_BLOCK, pages=16, kmax=2048, pair_rows=cp4.PAIR_ROWS
    )
    assert ix["ix_vis1"].shape == (512,) and ix["blk1"].shape == (1024,)
    assert ix["cmp_blocks1"].shape == (512 * 16,) and ix["ix_vis2"].shape == (512,)
    assert int(ix["ix_vis1"][0]) == 1537 and int(ix["ix_vis1"][511]) == 2048
    assert int(ix["ix_vis2"][0]) == 768 and int(ix["ix_vis2"][511]) == 1024
    # the compressor store rows: 512 entries at ratio 1 (4 pages) and 256 at ratio 2 (2 pages)
    r1 = cp4.comp_store_rows(r, 0, 1, 3)
    assert len(r1) == 8 * 512 and r1[0] == 0 and r1[8 * 511] == 3 * cp4.PAIR_ROWS
    r2 = cp4.comp_store_rows(r, 0, 2, 3)
    assert len(r2) == 8 * 256 and r2[8 * 255] == 1 * cp4.PAIR_ROWS
    # the history scatter: 8 ratio-2 pages, inside the 16-block register window
    geo = SimpleNamespace(owners=(2,), ratios=(2,), owner_pages=lambda o: 64, owner_offset=lambda o: 0)
    hist = cp4.history_copies(r, geo, 1 << 20)
    assert len(hist) == 8 and all(cp4.R_HIST_BASE <= h[3] < cp4.R_HIST_BASE + 16 for h in hist)
    # no ratio-2 group straddles a rank boundary and no tail crosses a slice
    assert not cp4.groups_span_ranks(r, 2) and not r.tail_spans_slices
    assert cp4.tail_pad_copies(r, 0, 512) == []


def test_the_short_round_s_program_has_one_slice_and_the_short_geometry_s_bindings():
    """The round PROGRAM at tp = 512: one slice a layer (so one attention op, one route, one combine and one
    window copy), the packed MoE gather at the 512-token payload, and the routed meta bound to the 2,048-token
    constant."""
    m = _prog_model()
    r = cp4.Round(512, 0, 2048, 4)
    p = m._cp4_program(r)
    assert len(p["embed"]) == 1, len(p["embed"])
    assert sorted(sl for (_l, sl) in p["attn"]) == [0] * m.n_layers
    assert sorted(sl for (_l, sl) in p["route"]) == [0] * m.n_layers
    assert p["combine"][(0, 0)] is not None and (0, 1) not in p["combine"]
    assert set(p["win_copy"]) == {(ly, 0) for ly in range(m.n_layers)}
    assert p["win_copy"][(0, 0)] is None, "a round at position 0 has no previous page to copy"
    assert all(
        len(p["seam"][ly]["kv"]) == 1 for ly in m.cfg.kv_source_layers if ly < m.n_layers
    )
    assert p["publish"][0] and all(p["publish"][ly] for ly in range(m.n_layers))
    assert [pl[3] for _, pl in p["head_bcast"]] == [3, 3, 3]
    assert p["hist_publish"] == []
    pack = cp4.MOE_AG_PACK_BYTES(512, m.cfg.hidden_size, m.nranks)
    assert p["moe_ag"][0][1][1][2] == pack // 4, "the MoE all-gather is not the 512-token payload"
    # rank 1's slice 0 reads its predecessor's page out of the window gather's receive block
    m.rank = 1
    p1 = m._cp4_program(r)
    assert p1["win_copy"][(0, 0)].base == "win_src"
    # a continuation short round takes the arena page the ring publication wrote
    m.rank = 0
    p2 = m._cp4_program(cp4.Round(512, 2048, 2048, 4))
    assert p2["win_copy"][(0, 0)].base == "win_arena"
    assert p2["seam"][2]["collectives"][0][1].dst_page == 2048 // 2 // 128


def test_the_logit_dump_column_is_the_sampled_column_on_both_arms():
    """`_logit_column` reads the full vocabulary of the SAMPLED column out of `logits_all`'s rank-major
    `(V_r, cols, ranks)` layout: column 0 for the ordinary compact prefill head (every column it computes is
    the row's last real column) and for a CP4 round's head (`cols=1`, the owner's column alone). The dump is
    off unless `RESIN_DS41_LOGIT_DUMP` names a path."""
    import os

    from resin_models_gaudi.deepseek_v41.runner import _logit_column, _logit_dump_path

    R, V, C = 4, 5, 3
    la = np.zeros((R, C, V), np.float32)
    for r in range(R):
        for c in range(C):
            la[r, c, :] = 100 * r + 10 * c + np.arange(V)
    full = _logit_column(la.reshape(-1), R, C, V)
    assert full.shape == (R * V,)
    # column 0, rank-major: global id r*V + v -> 100*r + v
    assert full.tolist() == [100 * r + v for r in range(R) for v in range(V)]
    # cols=1 (the CP4 round's head) is the same column with one column a rank
    assert _logit_column(la[:, :1, :].reshape(-1), R, 1, V).tolist() == full.tolist()
    saved = os.environ.pop("RESIN_DS41_LOGIT_DUMP", None)
    try:
        assert _logit_dump_path() is None
        os.environ["RESIN_DS41_LOGIT_DUMP"] = "/tmp/x"
        assert _logit_dump_path() == "/tmp/x"
        os.environ["RESIN_DS41_LOGIT_DUMP"] = "0"
        assert _logit_dump_path() is None
    finally:
        os.environ.pop("RESIN_DS41_LOGIT_DUMP", None)
        if saved is not None:
            os.environ["RESIN_DS41_LOGIT_DUMP"] = saved


def test_the_short_round_has_its_own_graphs_and_they_are_built_for_every_geometry():
    """HOST PIN on the device build: `_cp4_graphs` builds a `cp4/add` and a `cp4/routed` graph for EVERY round
    geometry in `cp4_round_tps` (the routed MoE over 4 * tp tokens, at PS = 128), `_cp4_buffers` sizes the
    debug buffers at the same page size, and the template binds the round's OWN meta constant."""
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as M

    src = inspect.getsource(M.DeepSeekV41Gaudi._cp4_graphs)
    assert "for _tp in self.cp4_round_tps:" in src
    assert 'graphs["cp4/add", _tp]' in src and 'graphs["cp4/routed", self.nranks * _tp]' in src
    assert "min_page=128" in src, "the routed MoE at G=2048 would pick PS=64 (decoded weights in DRAM)"
    assert "min_ps=128" in inspect.getsource(M.DeepSeekV41Gaudi._cp4_buffers)
    assert "self._cp4_moe_meta[tp]" in inspect.getsource(M.DeepSeekV41Gaudi._cp4_program_template)
    assert M.CP4_ROUND_TPS == (512, 1024)
    # THE WIDEST-BUFFER INVARIANT, BY NUMBERS: the debug/routed buffers are sized at the widest geometry's
    # `paged_shape` and a short round binds them, so the short round's pages and rows must not exceed it.
    from resin_models_gaudi.glm5_3_flash.layers import paged_shape

    short = paged_shape(2048, 6, 384, min_ps=128)
    wide = paged_shape(4096, 6, 384, min_ps=128)
    assert short[0] == wide[0] == 7 and 1 << short[0] == 128, (short, wide)
    assert short[1] <= wide[1] and short[2] <= wide[2], (short, wide)


def test_a_prefix_cached_prompt_s_last_row_carries_the_whole_remainder():
    """The chunker merges a ragged tail into the row that can carry it: a finishing row AFTER a previous row
    is not rounded down to a checkpoint, so 20,480 is [4096 x 5], 14,336 is [4096 x 3, 2048] and 200,000 is
    [48 x 4096, 3392], with no 256-token tail row. A prompt that fits ONE chunk keeps its rounded checkpoint
    (a repeat's only hit), so 4,096 is still [3840, 256]. A row that cannot finish rounds down (8193's middle
    row)."""
    rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, 4096, alignment=256)
    lengths = [length for _, row in rows for length in row]
    assert lengths == [3840, 256], "a one-chunk prompt must keep its rounded checkpoint"
    rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, 20480, alignment=256)
    assert [length for _, row in rows for length in row] == [4096] * 5
    # 14,336 and 200,000 too: full chunks and ONE remainder row
    for length, want in (
        (14336, [4096, 4096, 4096, 2048]),
        (200000, [4096] * 48 + [3392]),
    ):
        rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, length, alignment=256)
        assert [n for _, row in rows for n in row] == want, length
    # a row that cannot finish the prompt still rounds down to a checkpoint (the replay-256 layout only)
    rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, 8193, alignment=256)
    lengths = [length for _, row in rows for length in row]
    assert lengths == [4096, 4096, 1], lengths
    # every row of the 20,480 split is a full round, so the runner plans it from its end as an unpadded round
    rows = _planner_rows(128 + cp4.row_tokens(1024) - 1, 20480, alignment=256)
    for starts, lens in rows:
        rnd = cp4.plan_round(1024, starts[0], starts[0] + lens[0])
        assert rnd is not None and rnd.n_real == lens[0] and not rnd.is_padded


def test_a_multi_row_plan_is_refused_not_delegated():
    """ONE ROUND A STEP, and a round is ONE row. A multi-row plan cannot be a round: the round's program is
    built from one (start_pos, n_real) pair, so its tables, its owner column and its single sampled column are
    row 0's -- and the sampler would read that one column for every row. Two same-length prompts at start 0
    reach it (the Engine packs ready rows into one step), and row 1 would get row 0's token.

    IT USED TO TAKE THE ORDINARY FULL-LAYER PATH. That was a silent substitution of a different implementation:
    a batch 2..8 prefill measurement was a measurement of the ordinary path while the configuration said CP4,
    and nothing in the answer said so. CP4 mode has one prefill path, so this is now an immediate raise that
    names the rows. See `tests/test_ds41_cp4_no_fallback.py`.
    """
    from types import SimpleNamespace

    from resin import BatchPhase
    from resin_models_gaudi.deepseek_v41 import runner as R

    ordinary = SimpleNamespace(forward=lambda plan: ("ordinary", plan))
    runner = SimpleNamespace(
        model=SimpleNamespace(
            cp4_tp=1024,
            nranks=4,
            cp4_round=lambda end, start: cp4.Round(1024, start, end - start, 4),
        ),
        executor=ordinary,
        rank=0,
    )
    plan = SimpleNamespace(
        phase=BatchPhase.PREFILL,
        sequence_ids=[7, 8],
        token_indptr=[0, 4096, 8192],
        context_lengths=[cp4.CP4_MIN_TOKENS, cp4.CP4_MIN_TOKENS],
        token_ids=list(range(8192)),
    )
    # both rows are exactly one round at the same position, which is the case that used to run row 0 twice.
    # The start is at CP4_MIN_TOKENS (and the prompt end above it), so these rows are CP4's business and not
    # selection.
    deep = cp4.CP4_MIN_TOKENS
    assert runner.model.cp4_round(deep + 4096, deep) == cp4.Round(1024, deep, 4096, 4)
    with pytest.raises(RuntimeError) as caught:
        R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    assert "ONE row" in str(caught.value) and "has 2 rows" in str(caught.value)


def test_the_program_cache_key_carries_the_history_mapping(monkeypatch):
    """The round's program bakes the compressed-history SCATTER destinations, which come from the plan's block
    table. Two plans with the same round geometry and the same window pages but a different HISTORY table
    therefore bake different destinations; a key without the mapping reuses the first program and scatters the
    second request's pages into the first request's blocks."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import native as N
    from resin_models_gaudi.deepseek_v41 import runner as R

    built = []

    def _build(runner, rnd, **kwargs):
        built.append(rnd)
        return (f"program {len(built)}", [])

    monkeypatch.setattr(N, "cp4_program", _build)
    model = SimpleNamespace(
        cp4=SimpleNamespace(
            win_prior_row=None,
            win_pub_row=100,
            hist_block_rows=lambda b: 5000 + b,
            pending_block=None,
        ),
        geo=_history_geo(),
        score_groups=lambda r: [None] * 32,
        _span_of=lambda a: None,
    )
    runner = SimpleNamespace(model=model, _cp4_upload_programs={}, rank=0)
    runner._cp4_build_program = lambda rnd: R.DeepSeekV41GaudiRunner._cp4_build_program(runner, rnd)
    runner._cp4_registers = lambda rnd, ix: R.DeepSeekV41GaudiRunner._cp4_registers(runner, rnd, ix)
    runner._check_cp4_dyn = lambda dyn, regs: R.DeepSeekV41GaudiRunner._check_cp4_dyn(
        runner, dyn, regs
    )
    rnd = cp4.Round(1024, 4096, 4096, 4)
    first, _, regs = R.DeepSeekV41GaudiRunner._cp4_programs(runner, rnd)
    again, _, regs2 = R.DeepSeekV41GaudiRunner._cp4_programs(runner, rnd)
    assert again is first and len(built) == 1
    assert regs == regs2
    # the SAME geometry with a DIFFERENT history table: the program is REUSED and the register carries the
    # mapping, so the second request's pages scatter into its own blocks
    model.cp4.hist_block_rows = lambda b: 9000 + b
    second, _, regs3 = R.DeepSeekV41GaudiRunner._cp4_programs(runner, rnd)
    assert second is first, "a different history mapping rebuilt the program instead of using the register"
    assert len(built) == 1
    base = rnd.start_pos // cp4.HISTORY_TOKENS
    assert regs3[cp4.R_HIST_BASE] == 9000 + base
    assert regs[cp4.R_HIST_BASE] == 5000 + base


def test_plan_round_hands_a_short_row_to_the_ordinary_path():
    """``plan_round`` decides per Engine ROW, and ``selected`` decides per prompt. So a row shorter than a
    round is padded, not refused (a checkpoint-rounded row of a 4096-token prompt is exactly that case), and
    only a row shorter than the window ring falls back."""
    r = cp4.plan_round(1024, 0, 4096)
    assert r.n_real == 4096 and not r.is_padded
    r = cp4.plan_round(1024, 0, 5000)
    assert r.n_real == 4096
    # a row shorter than a whole round is padded, not refused
    r = cp4.plan_round(1024, 4096, 5000)
    assert r.n_real == 904 and r.is_padded
    # the checkpoint-rounded last row of a 4096-token prompt is still a round
    r = cp4.plan_round(1024, 0, 3840)
    assert r.n_real == 3840 and r.is_padded
    # but a tail shorter than the window ring cannot be a round at all
    assert cp4.plan_round(1024, 4096, 4170) is None
    assert cp4.plan_round(1024, 0, 175) is None


# ------------------------------------------------------------------ the round's native program
class _Stub:
    """A model stub whose recipes are counted handles: ``native.cp4_program`` walks the plan, so what this
    exercises is the section order and the collective sequence, not a kernel."""

    def __init__(self, cfg, layers, tp, ranks=4):
        import itertools
        from types import SimpleNamespace

        from resin_models_gaudi.deepseek_v41 import native as N

        self.cfg, self.n_layers = cfg, layers
        self.engram_layers = tuple(cfg.engram_layer_ids)
        self._handles = itertools.count(1)
        self._N = N
        buf = {name: 0x10000 + 0x1000 * i for i, name in enumerate(
            ("win_tail_send", "win_src", "comp_send", "idxk_send", "comp_pool", "idx_pool",
             "comp_state", "comp_stage", "win_lin", "moe_x", "moe_xs", "moe_ids", "moe_wts", "moe_acc",
             "moe_send", "moe_recv", "cp4_xq", "cp4_xs", "cp4_ids", "cp4_wts", "cp4_zero_b",
             "cp4_zero", "cp4_one_c", "cp4_one_s", "cp4_identity", "cp4_one_w", "sh", "sh_s",
             "x0", "x1", "x2", "pre_mix", "p_attn0", "p_attn1", "p_ffn0", "rt", "q_all",
             "o_out", "head_x", "head_p", "head_c", "win_lat", "win_slots"))}
        self.cp4 = SimpleNamespace(
            tp=tp,
            buf=buf,
            layer_rows=tuple(129 * i for i in range(layers)),
            win_page_row=lambda layer, publish=False: 5000 + layer,
        )
        self.arena = 0x40000000
        self.geo = SimpleNamespace(owners=tuple(cfg.kv_source_layers))
        buf["comp_pool_bytes"] = 0x1000
        self._rnd = cp4.Round(tp, 0, 4 * tp, ranks)

    def cp4_pool(self, layer):
        """the layer's KV owner's compressed pool (one pool a KV source, as the reference keeps)"""
        slot = self.geo.owners.index(self.cfg.kv_owner(layer))
        return self.cp4.buf["comp_pool"] + slot * self.cp4.buf["comp_pool_bytes"]

    def op(self, tag):
        from resin_models_gaudi.glm5_3_flash.model import _Op

        handle = next(self._handles)
        recipe = type("R", (), {"handle": handle, "name": tag, "persistent": {}})()
        return _Op(recipe, {})

    def _cp4_program(self, rnd):
        """The launches ``_cp4_program`` would produce, as bare ops: the plan's own shape."""
        prog = {"rnd": rnd, "embed": [self.op("embed") for _ in range(rnd.n_slices)],
                "engram": {}, "seam": {}, "win_copy": {}, "attn": {}, "route": {},
                "moe_ag": {}, "moe": {}, "moe_rs": {}, "combine": {}, "head": self.op("head")}
        for layer in range(self.n_layers):
            seam = {"kv": [], "tail": self.op("tail"), "collectives": []}
            if layer in cp4.kv_source_layers(self.cfg, self.n_layers):
                ratio = self.cfg.compress_ratios[layer]
                seam["collectives"].append(("allgather:compressed", cp4.comp_seam(rnd, layer, ratio)))
            seam["collectives"].append(("allgather:window", cp4.window_seam(rnd, 0)))
            if layer in self.engram_layers:
                # one launch a SLICE (each slice's engram reads its own residual band and writes x2)
                seam["engram_slices"] = {
                    sl: self.op("engram") for sl in range(rnd.n_slices)
                }
            prog["seam"][layer] = seam
            for slice_ in range(rnd.n_slices):
                # the copy, which carries its own SOURCE (`IndexCopy.base`): the linear staging for a later
                # slice, the window gather's receive block for rank r>0's slice 0, the ARENA ring page for
                # rank 0's slice 0 of a continuation round
                prog["win_copy"][(layer, slice_)] = cp4.window_seam(rnd, 0).copies[slice_]
                prog["attn"][(layer, slice_)] = [self.op("pre"), self.op("out_tile"),
                                                 self.op("out_wo")]  # fmt: skip
                prog["route"][(layer, slice_)] = self.op("route")
                prog["combine"][(layer, slice_)] = self.op("add")
            prog["moe_ag"][layer] = [
                ("copy_multi", "moe_ag_pack", ([0] * 4, [0] * 4, [0] * 4)),
                ("allgather:moe_all", (0, 0, 0)),
                ("copy_multi", "moe_ag_unpack", ([0] * 16, [0] * 16, [0] * 16)),
            ]
            prog["moe"][layer] = self.op("routed")
            prog["moe_rs"][layer] = ("reduce_scatter:moe_out", (0, 0, 0))
        prog["head_col"] = self.op("col")
        prog["head_bcast"] = [
            ("broadcast:last_x", (0, 0, 4 * 5120, 3)),
            ("broadcast:last_p", (0, 0, 5120, 3)),
            ("broadcast:last_c", (0, 0, 24, 3)),
        ]
        prog["head_gather"] = ("allgather:logits", (0, 0, 32320))
        self.cp4.win_page_rows = tuple(1000 + i for i in range(rnd.n_slices * (cp4.R // cp4.WINDOW)))
        prog["win_publish"] = {
            (layer, sl): cp4.window_page_copies(rnd, 0, sl)
            for layer in range(self.n_layers)
            for sl in range(rnd.n_slices)
        }
        # the debug capture, as `_cp4_program` builds it: a count in BYTES a source and a destination whose
        # per-layer stride is that same count. `native.cp4_program` must pass the count through unchanged.
        H = self.cfg.hidden_size
        heads, D = self.cfg.num_attention_heads, self.cfg.head_dim
        # the byte count of each probe, exactly as `_cp4_program` states them
        self.cap_sizes = {
            "x0": 4 * 4 * H, "x1": 4 * 4 * H,
            "pa": 4 * H, "pf": 4 * H, "o": 4 * H, "p0": 4 * H,
            "k": 128 * 512, "q": 2 * heads * D, "xq": H,
        }  # fmt: skip
        prog["embed_capture"] = [(0x5000, 4 * 4 * H, 0x6000)]
        prog["capture"] = [
            (
                layer,
                [(name, 0x7000 + size * layer, size) for name, size in self.cap_sizes.items()],
                [0x9000 + size * layer for size in self.cap_sizes.values()],
            )
            for layer in range(self.n_layers)
        ]
        return prog


def _program_calls(rnd, cfg, layers, tp=1024, *, allow_partial=True):
    from resin_models_gaudi.deepseek_v41 import native as N

    stub = _Stub(cfg, layers, tp)
    runner = SimpleNamespace(model=stub)
    prog, _dyn = N.cp4_program(runner, rnd, allow_partial=allow_partial)
    return stub, prog


def test_the_round_program_follows_the_plans_section_order():
    rnd = round_of()
    stub, prog = _program_calls(rnd, CFG, 40)
    plan = cp4.round_sections(rnd, CFG, 40, engram_layers=CFG.engram_layer_ids)
    assert prog.sections == [s.name for s in plan]
    # the sections that must make no collective at all
    for name in prog.sections:
        if name.endswith(("attn 0", "attn 1", "route 0", "route 1", "combine 0", "combine 1",
                          "win copy 0", "win copy 1")) or name == "embed":
            assert prog.collective_free(name), name


def test_cp4_program_emits_each_slices_window_publish_at_the_end_of_its_attention():
    """Pin the `native.cp4_program` hook itself (not just `_window_publish_ops`): every `layer L attn S`
    section ends with ONE `copy_multi` carrying that slice's full pages, resolved through `R_WIN_BASE`,
    and executes before the next slice's `win copy` / `attn` overwrites `win_lin`."""
    rnd = round_of(tp=1024, start_pos=73728, n_real=3866)
    stub, prog = _program_calls(rnd, CFG, 40)
    regs = [0] + [0x100 + i for i in range(1, cp4.CP4_REGISTERS)]
    for layer in range(40):
        for sl in (0, 1):
            entries = cp4.window_page_copies(rnd, 0, sl)
            calls = prog.calls(regs, [f"layer {layer} attn {sl}"])
            kind, args = calls[-1]
            assert kind == "copy_multi", (layer, sl, calls[-1])
            n = len(entries)
            assert n == args[0] == 4  # rank 0's two slices are both full (512 real rows)
            srcs = args[1 : 1 + n]
            sizes = args[1 + n : 1 + 2 * n]
            dsts = args[1 + 2 * n :]
            assert srcs == [stub.cp4.buf["win_lin"] + e[0] for e in entries]
            assert sizes == [e[3] for e in entries]
            assert dsts == [
                stub.arena + layer * 129 * cp4.KV_ROW_BYTES + regs[e[1]] * cp4.KV_ROW_BYTES
                for e in entries
            ]
    sections = prog.sections
    for layer in range(40):
        assert sections.index(f"layer {layer} attn 0") < sections.index(f"layer {layer} win copy 1")
        assert sections.index(f"layer {layer} attn 1") < sections.index(f"layer {layer} combine 0")


def test_the_capture_copies_are_their_count_in_bytes_not_four_times_it():
    """A capture entry's count is BYTES and its destination stride is that same count, so each copy exactly
    fills its slot. A copy's size IS bytes (`synMemCopyAsyncMultiple`).

    Two ways this went wrong. The counts were once 4-byte WORDS with byte strides (so `pa`/`pf`/`o`/`p0`
    filled a quarter of their slot), and when the counts were converted to bytes the program kept multiplying
    by four -- which wrote 4x every slot, so the layers overlapped three ways AND each probe's tail ran into
    the next allocation (layer 39 of `cap_x0` overwrote `cap_x1`'s layers 0..2: the "[cap] misaligned against
    the stride-free read at L0" reading, 11.26 vs 7.09).
    """
    rnd = round_of()
    stub, prog = _program_calls(rnd, CFG, 40)
    calls = prog.calls([0] * cp4.CP4_REGISTERS, prog.sections)
    sizes = stub.cap_sizes

    def copies():
        """`(srcs, bytes, dsts)` of every `copy_multi`, whose args are `[n, src..., bytes..., dst...]`."""
        for kind, args in calls:
            if kind != "copy_multi":
                continue
            n = args[0]
            yield args[1 : 1 + n], args[1 + n : 1 + 2 * n], args[1 + 2 * n :]

    # A CAPTURE probe is one copy a source whose count is that probe's byte size; a WINDOW copy is ONE
    # contiguous descriptor of whole 512-byte rows into the staging (it used to be 129 single-row descriptors,
    # so the descriptor count no longer tells the two kinds apart -- the byte count does: a probe's size is in
    # `cap_sizes`, a window copy's is `rows * KV_ROW_BYTES` for 129 rows, 66,048 bytes).
    all_copies = list(copies())
    caps = [(src, byt, dst) for src, byt, dst in all_copies if len(byt) == 1 and byt[0] in sizes.values()]
    # the embed capture: the owner's 4-stream column, one copy of `4 * 4 * H` bytes
    assert caps[0] == ([0x5000], [4 * 4 * stub.cfg.hidden_size], [0x6000])
    # one copy a probe, in the list's order: 9 probes x 40 layers
    per_layer = len(sizes)
    layers = caps[1:]
    assert len(layers) == per_layer * 40, len(layers)
    for layer in range(40):
        for i, (name, size) in enumerate(sizes.items()):
            src, byt, dst = layers[per_layer * layer + i]
            # the count is the probe's byte size and the stride is the same size, so no copy can overlap its
            # neighbour or run past the buffer
            assert byt == [size], (name, byt, size)
            assert src == [0x7000 + size * layer], (name, src)
            assert dst == [0x9000 + size * layer], (name, dst)
    # a window copy is the other kind: ONE descriptor moving a whole 129-row page into the staging. This round
    # starts at position 0, so rank 0's slice 0 has no copy and slice 1 shifts the staging's page 4 (rows
    # 516..644) to page 0 (rows 0..128), one a layer.
    win = [(src, byt, dst) for src, byt, dst in all_copies if len(byt) == 1 and byt[0] not in sizes.values()]
    assert len(win) == 40, len(win)
    win_lin = 0x18000  # the stub's `win_lin` (the 9th buffer)
    for src, byt, dst in win:
        assert len(src) == len(byt) == len(dst) == 1, (src, byt, dst)
        assert byt == [129 * cp4.KV_ROW_BYTES], byt
        assert src == [win_lin + 4 * 129 * cp4.KV_ROW_BYTES], src
        assert dst == [win_lin], dst


def test_the_cp4_index_chain_runs_every_column_chunk_not_only_the_last():
    """The rows arm's slab holds ONE column chunk, so a slice of R columns runs `ix_col_chunks(R)` chunks that
    share it: chunk c's selection must run before chunk c+1's first score launch.

    `_cp4_ix_ops` returned `ops["ixp"]` + `ops["ixsel"]`, which after the bounded-slab change are the LAST
    chunk's scores and the LAST chunk's selection -- so at R=512 (4 chunks of 128) only columns 384..511 got a
    listing and the rest of every compressed layer selected out of the previous layer's listing.
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi, Shape

    s = Shape(cp4.R, True)
    marks = [f"score{c}.{g}" for c in range(4) for g in range(2)]
    chunks = [
        ([marks[2 * c], marks[2 * c + 1]], f"sel{c}", None) for c in range(4)
    ]
    fake = SimpleNamespace(
        tables={s: SimpleNamespace(off={"cmp_blocks1": 0, "cmp_blocks2": 0})},
        table=0,
        cp4=SimpleNamespace(buf={"comp_pool": 0}),
        _cp4_loff0=0,
        _ix_ops=lambda *a, **k: {"ixp": chunks[-1][0], "ixsel": chunks[-1][1],
                                 "ixpf": None, "ixdense": [], "ixchunks": chunks},
        r={},
    )
    out = DeepSeekV41Gaudi._cp4_ix_ops(fake, s, 2, 20, 0, {"meta": 0, "tok": 0})
    # every chunk's scores (a `take` group over the visible-group register) then its selection, in chunk
    # order -- the order the ordinary program walks
    want = []
    for scores, sel, _ in chunks:
        want.append(("take", cp4.R_IX2, scores))
        want.append(sel)
    assert out == want


def test_the_cp4_index_selection_is_a_two_arm_select_per_chunk():
    """Each column chunk's selection is the ordinary program's own two-arm control: a `select` over the round's
    `C4.R_PFSEL[ratio]` register, arm 0 the plain one-pass selection and arm 1 the candidate-pruned one.

    The register is written per round from the round's visible tiles (`C4.prefilter_flag`), so the program's op
    list is constant across depths and the 20k rounds (flag 0) launch exactly the plain selection they did
    before. A build whose `_ix_ops` gives no pruned selection (`pf_sel=None`) still emits the plain op directly.
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi, Shape

    s = Shape(cp4.R, True)
    for ratio, reg, pf_reg in ((1, cp4.R_IX1, cp4.R_PFSEL[1]), (2, cp4.R_IX2, cp4.R_PFSEL[2])):
        chunks = [
            ([f"score{c}.{g}" for g in range(2)], f"sel{c}", f"pf{c}") for c in range(4)
        ]
        fake = SimpleNamespace(
            tables={s: SimpleNamespace(off={"cmp_blocks1": 0, "cmp_blocks2": 0})},
            table=0,
            cp4=SimpleNamespace(buf={"comp_pool": 0}),
            _cp4_loff0=0,
            _ix_ops=lambda *a, **k: {"ixp": chunks[-1][0], "ixsel": chunks[-1][1],
                                     "ixpf": chunks[-1][2], "ixdense": [], "ixchunks": chunks},
            r={},
        )
        out = DeepSeekV41Gaudi._cp4_ix_ops(fake, s, ratio, 20, 0, {"meta": 0, "tok": 0})
        want = []
        for scores, sel, pf in chunks:
            want.append(("take", reg, scores))
            want.append(("select", [(pf_reg, 2)], [0, 1], [[sel], [pf]]))
        assert out == want, (ratio, out)


def test_the_prefilter_register_is_zero_at_20k_and_one_from_30722():
    """The round's prefilter arm is the ordinary fill's `Counts::pfsel` gate on the round's own depth:
    visible tiles = ceil((real_end // ratio) / 2048) >= 16 -> 1 (the first tile count where the prefilter pays;
    16 tiles = 32768 keys, so the first even real_end that turns ratio 1 on is 30722). Every round of a
    20,480-token prompt has real_end <= 20480 -> ratio-1 tiles <= 10, ratio-2 tiles <= 5 -> 0 on every round,
    so the 20k path is bit-identical to the plain selection. No env switch: the high-performance selection is
    never turned off as a workaround."""
    cases = [
        (4096, 0, 0), (8192, 0, 0), (12288, 0, 0), (16384, 0, 0), (20480, 0, 0),
        (30720, 0, 0), (30722, 1, 0), (61440, 1, 0), (61442, 1, 1), (200000, 1, 1),
    ]
    for real_end, want1, want2 in cases:
        rnd = cp4.Round(1024, real_end - 4096, 4096)
        assert rnd.real_end == real_end
        assert (cp4.prefilter_flag(rnd, 1), cp4.prefilter_flag(rnd, 2)) == (want1, want2), real_end
    # visible_tiles is the fill's `chunks`: (seen + INDEX_KEYS - 1) / INDEX_KEYS with seen = (pos0 + real) / ratio
    for real_end in (20480, 32768, 200000):
        for ratio in (1, 2):
            seen = real_end // ratio
            assert cp4.visible_tiles(cp4.Round(1024, real_end - 4096, 4096), ratio) == -(-seen // 2048)


def test_the_round_registers_carry_the_prefilter_arm_and_guard_the_layout(monkeypatch):
    """`round_registers` writes `R_PFSEL[1..2]` from the round's visible tiles (0 at 20k, 1 from 30722/61442),
    and refuses a register layout whose fixed slots collide."""
    m = SimpleNamespace(
        cp4=SimpleNamespace(
            win_prior_row=None, win_pub_row=None, pending_block=None, hist_block_rows=None
        ),
        geo=SimpleNamespace(pending_owners=(2, 8, 14), ratios=(2, 2, 2, 1)),
    )
    for real_end, want1, want2 in ((20480, 0, 0), (32768, 1, 0), (65536, 1, 1), (200000, 1, 1)):
        regs = cp4.round_registers(m, cp4.Round(1024, real_end - 4096, 4096), 0, (1, 1))
        assert len(regs) == cp4.CP4_REGISTERS
        assert (regs[cp4.R_PFSEL[1]], regs[cp4.R_PFSEL[2]]) == (want1, want2), real_end
    assert (cp4.R_PFSEL[1], cp4.R_PFSEL[2]) == (28, 29)
    # the 16-block history window must not run into the prefilter registers
    assert cp4.R_HIST_BASE + 16 <= min(cp4.R_PFSEL.values())
    monkeypatch.setattr(cp4, "R_PFSEL", {1: 27, 2: 28})
    with pytest.raises(cp4.Cp4GeometryError, match="register layout collides"):
        cp4.round_registers(m, cp4.Round(1024, 0, 4096), 0, (1, 1))


def test_the_prefilter_min_tiles_is_the_ordinary_gate_in_both_languages():
    """`cp4.PFSEL_MIN_TILES` is the round's copy of the ordinary fill's `PREFILTER_MIN_CHUNKS` gate; all three
    places (cp4.py, model.py, crates/resin-gaudi/src/ds41/mod.rs) must say 16."""
    import re
    from pathlib import Path

    from resin_models_gaudi.deepseek_v41 import model as M

    assert cp4.PFSEL_MIN_TILES == M.PREFILTER_MIN_CHUNKS == 16
    src = (
        Path(__file__).resolve().parents[1] / "crates/resin-gaudi/src/ds41/mod.rs"
    ).read_text()
    m = re.search(r"pub const PREFILTER_MIN_CHUNKS: i64 = (\d+);", src)
    assert m and int(m.group(1)) == cp4.PFSEL_MIN_TILES, "ds41/mod.rs's PREFILTER_MIN_CHUNKS moved"


class _SelectStub(_Stub):
    """`_Stub` with one attn section carrying a two-arm selection, to exercise `native.cp4_program`'s select."""

    def _cp4_program(self, rnd):
        prog = super()._cp4_program(rnd)
        plain, pruned = self.op("ixr_sel_plain"), self.op("ixr_selpf_pruned")
        self.select_handles = (plain.recipe.handle, pruned.recipe.handle)
        prog["attn"][(20, 0)] = [
            self.op("score"),
            ("select", [(cp4.R_PFSEL[1], 2)], [0, 1], [[plain], [pruned]]),
        ]
        return prog


def test_the_cp4_program_selects_the_prefilter_arm_by_the_round_register():
    """The real `_cp4_program` over a source layer emits a two-arm `select` per column chunk -- arm 0 the plain
    selection (`ixr_sel`), arm 1 the candidate-pruned one (`ixr_selpf`), keyed by `C4.R_PFSEL[ratio]` -- and
    `native.cp4_program` resolves the arm from the round's register file (0 -> plain, 1 -> pruned)."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import native as N

    m = _prog_model()
    prog = m._cp4_program(cp4.Round(1024, 0, 4096))
    for ratio, layer in ((1, 20), (2, 2)):
        items = prog["attn"][(layer, 0)]
        selects = [it for it in items if isinstance(it, tuple) and it[0] == "select"]
        assert len(selects) == 4, (layer, len(selects))  # one per column chunk of the slice
        for _, keys, table, arms in selects:
            assert keys == [(cp4.R_PFSEL[ratio], 2)] and table == [0, 1]
            assert len(arms) == 2 and len(arms[0]) == 1 and len(arms[1]) == 1
            plain, pruned = arms[0][0].recipe.name, arms[1][0].recipe.name
            assert "ixr_sel" in plain and "ixr_selpf" not in plain, plain
            assert "ixr_selpf" in pruned, pruned
        # the take groups still carry only the score launches
        takes = [it for it in items if isinstance(it, tuple) and it[0] == "take"]
        assert len(takes) == 4 and all(
            all("ixr_score" in op.recipe.name for op in t[2]) for t in takes
        ), layer
    stub = _SelectStub(CFG, 40, 1024)
    p, _dyn = N.cp4_program(SimpleNamespace(model=stub), round_of(), allow_partial=True)
    regs = [0] * cp4.CP4_REGISTERS
    regs[cp4.R_PFSEL[1]] = 0
    calls0 = [c[1][0] for c in p.calls(regs, p.sections) if c[0] == "launch"]
    regs[cp4.R_PFSEL[1]] = 1
    calls1 = [c[1][0] for c in p.calls(regs, p.sections) if c[0] == "launch"]
    plain, pruned = stub.select_handles
    assert plain in calls0 and pruned not in calls0
    assert pruned in calls1 and plain not in calls1


def test_the_cp4_program_op_count_grows_only_by_the_prefilter_arms():
    """The program's emitted op list at the `_prog_model` geometry (kmax 66560 -> 5 ratio-1 and 3 ratio-2 score
    groups per chunk): 64 two-arm selects (4 chunks x 8 source layers x 2 slices), 400 index launches (272
    score launches in the take groups + 128 selection arm launches) and 232 other attention launches -> 632
    (one out_tile a slice at Q = R = 512).  Without the pruned arm the list is 568: the select adds exactly
    one launch per selection to the emitted list, and the run-time launch count is unchanged (the round's
    register picks one arm)."""
    m = _prog_model()
    prog = m._cp4_program(cp4.Round(1024, 0, 4096))
    selects = index_launches = other = 0
    for items in prog["attn"].values():
        for it in items:
            if isinstance(it, tuple):
                if it[0] == "take":
                    index_launches += len(it[2])
                else:
                    assert it[0] == "select"
                    selects += 1
                    assert len(it[3]) == 2
                    index_launches += sum(len(arm) for arm in it[3])
            else:
                other += 1
    assert selects == 64
    assert index_launches == 400
    assert other == 232  # one out_tile a slice (Q = R = 512), not two
    assert index_launches + other == 632


def test_the_bind_guard_sees_the_ordinary_buffers_too():
    """`_cp4_check_binds` must check EVERY allocation, not just the CP4 `buf()` set.

    `_cp4_spans` is built from `_cp4_buf_sizes` alone, so it misses the `_cp4_const` buffers (the identity
    route table, the ones factors, `cp4_loff0`, `moe_meta`) and every ordinary buffer the round also binds --
    `logits`, `logits_all`, the `io[...]` tables, `state`, the step image. The guard fell back to `_spans`
    only when `_cp4_spans` was EMPTY, so with any CP4 buffer at all a section overrunning an ordinary buffer
    was silently unchecked -- the class of fault that surfaces only as status 30 on the card.
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi

    fake = SimpleNamespace(
        _cp4_spans=[(0x1000, 0x2000)],
        _spans=[(0x1000, 0x2000), (0x8000, 0x8400)],
        cp4=SimpleNamespace(buf={"cp4_thing": 0x1000}),
    )
    fake._span_table = lambda: DeepSeekV41Gaudi._span_table(fake)
    fake._span_of = lambda address: DeepSeekV41Gaudi._span_of(fake, address)
    tensor = SimpleNamespace(nbytes=2048, shape=(512,), dtype="f32")
    recipe = SimpleNamespace(name="cp4/attn_T512", persistent={"t": tensor})
    # inside its CP4 buffer and fitting: accepted
    DeepSeekV41Gaudi._cp4_check_binds(fake, recipe, {"t": 0x1000})
    # running past the CP4 buffer: named
    with pytest.raises(RuntimeError, match="do not fit"):
        DeepSeekV41Gaudi._cp4_check_binds(fake, recipe, {"t": 0x1900})
    # into an ORDINARY buffer, which the CP4 span set alone never matched
    with pytest.raises(RuntimeError, match="do not fit"):
        DeepSeekV41Gaudi._cp4_check_binds(fake, recipe, {"t": 0x8300})


def test_the_prior_page_copy_refuses_by_name_until_the_ring_page_is_bound():
    """Rank 0's slice 0 of a continuation round reads the ARENA window page the ring publication writes, whose
    first row the Engine's block table decides. Until that is bound the round must refuse, not read the linear
    staging: the staging holds the CURRENT layer's slices, so the round's first 128 queries got another
    layer's keys and `kmin` is 0 for `start_pos >= 128`, so nothing masked them."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import native as N

    model_page_row, model_layer_rows = None, (0, 129, 258)
    prior = cp4.window_prior(4096)
    assert prior.base == "win_arena"
    model = SimpleNamespace(
        cp4=SimpleNamespace(
            buf={"win_lin": 0x1000, "win_src": 0x2000},
            win_prior_row=None,
            layer_rows=(0, 129, 258),
            win_page_row=lambda layer: None
            if model_page_row is None
            else model_page_row + model_layer_rows[layer],
        ),
        arena=0x100000,
        rank=0,
    )
    with pytest.raises(RuntimeError, match="ring publication is not bound"):
        N._win_copy_source(model, 2, prior)
    # bound: layer 2's page is the BLOCK's base row plus its own layer offset (the fill's arithmetic), and the
    # scale row travels with the latents
    model_page_row, model_layer_rows = 700, (0, 129, 258)
    model.cp4.win_prior_row = 700
    base = N._win_copy_source(model, 2, prior)
    assert base == 0x100000 + (700 + 258) * cp4.KV_ROW_BYTES
    # the other two sources are unchanged, and the shift reads the staging
    assert N._win_copy_source(model, 2, cp4.window_shift()) == 0x1000
    model.rank = 3
    assert N._win_copy_source(model, 2, cp4.window_prev()) == 0x2000 + 2 * cp4.SEAM_ROWS * cp4.KV_ROW_BYTES


def test_a_padded_compressor_entry_is_never_stored():
    """A padded ratio-2 group is `cmp_groups = [-1, 0, 0, 0]`, which `ds_cpool.c` reads as "pool column 0
    against pending-state row 0" -- a garbage-but-finite latent. The reference emits zeros for a
    `comp_pos = -1` row and its RoPE scatter skips them; the fill writes `-1` in `cmp_store` for them. The
    round stores every entry, so the garbage reached the replicated pool."""
    # a full round: every entry of every slice is real
    full = cp4.Round(1024, 0, 4096)
    for sl in range(2):
        for ratio in (1, 2):
            rows = cp4.comp_store_rows(full, sl, ratio, rank=3)
            assert all(rows[8 * e] >= 0 for e in range(cp4.R // ratio))
    # rank 3's last slice holds 511 of 512 tokens: the ratio-2 group at c = 511 is half-done and must not be
    # stored, and neither must any entry of a slice with no real rows at all
    padded = cp4.Round(1024, 0, 4095)
    rows = cp4.comp_store_rows(padded, 1, 2, rank=3)
    assert rows[8 * 255] == -1  # the half-done group
    assert rows[8 * 254] >= 0  # the group before it is whole
    # a rank whose whole range is padding stores nothing at all
    half = cp4.Round(1024, 0, 2048)
    assert all(v == -1 for v in cp4.comp_store_rows(half, 0, 2, rank=2))
    assert all(v == -1 for v in cp4.comp_store_rows(half, 0, 1, rank=2))
    # ... and rank 0 of the same round is untouched
    assert all(cp4.comp_store_rows(half, 0, 1, rank=0)[8 * e] >= 0 for e in range(512))


def test_the_round_program_makes_exactly_the_plans_collectives_in_its_order():
    rnd = round_of()
    stub, prog = _program_calls(rnd, CFG, 40)
    calls = prog.calls([0] * cp4.CP4_REGISTERS, prog.sections)
    got = [kind for kind, _ in calls if kind.startswith(("allgather", "reduce_scatter", "broadcast"))]
    plan = cp4.round_sections(rnd, CFG, 40, engram_layers=CFG.engram_layer_ids)
    # the plan names each collective for what it moves; the stream records the primitive. The ORDER is what
    # this compares, and the plan's own test already pins the detailed counts.
    assert got == [name.split(":")[0] for name in cp4.section_collectives(plan)]
    assert got.count("allgather") == 40 + 4 + 40 * 1 + 1
    assert got.count("broadcast") == 3
    assert got.count("reduce_scatter") == 40
    # and nothing is waited for between a collective and the next launch: the step's end event is the wait
    from tests.test_gaudi_step_program import (
        assert_no_call_between_a_collective_and_the_next_launch,
    )

    assert_no_call_between_a_collective_and_the_next_launch(calls)


def test_the_rounds_one_ownership_exchange_is_after_every_tile_and_before_every_combine():
    rnd = round_of()
    stub, prog = _program_calls(rnd, CFG, 40)
    calls = prog.calls([0] * cp4.CP4_REGISTERS, prog.sections)
    names = [kind for kind, _ in calls]
    for layer in range(40):
        # the routed MoE launch, then the reduce-scatter, then both combines
        rs = next(
            i for i, (kind, args) in enumerate(calls)
            if kind == "reduce_scatter"
        )
        assert names[rs - 1] == "launch", "the reduce-scatter must follow the tiles"
        # and the next call is a launch or a collective, never the gate that used to sit here
        assert names[rs + 1] in ("launch", "allgather", "reduce_scatter", "broadcast")
        break
    # 40 reduce-scatters, one a layer, and 80 combines after them
    assert names.count("reduce_scatter") == 40


def test_a_round_with_a_kv_source_no_longer_refuses_for_the_compressor():
    """The compressor seam graph exists now, so the round program builds for every layer, and the
    KV-source layers are the only ones with a compressed gather."""
    rnd = round_of()
    stub, prog = _program_calls(rnd, CFG, 40, allow_partial=False)
    plan = cp4.round_sections(rnd, CFG, 40, engram_layers=CFG.engram_layer_ids)
    assert prog.sections == [s.name for s in plan]
    calls = prog.calls([0] * cp4.CP4_REGISTERS, prog.sections)
    # the four KV-source layers, one compressed gather each, at their own ratio's page count
    wants = {
        cp4.comp_seam(rnd, li, CFG.compress_ratios[li]).rows_per_rank * cp4.KV_ROW_BYTES // 4
        for li in (2, 8, 14, 20)
    }
    compressed = [c for c in calls if c[0] == "allgather" and c[1][2] in wants]
    assert len(compressed) == 4
    # 2/8/14 are ratio 2 (four pages), 20 is ratio 1 (eight pages)
    assert len(wants) == 2
    assert cp4.comp_seam(rnd, 2, 2).pages_per_rank == 4
    assert cp4.comp_seam(rnd, 20, 1).pages_per_rank == 8


# ------------------------------------------------------------------ the staging tables
def test_the_staging_store_rows_are_the_linear_windows_own_pages():
    """The store's ``rows`` table (``mla_store_p2.c`` lanes 0/3/4) addresses the staging's page structure: five
    pages of 128 tokens, each 128 latent rows and one scale row, page 0 holding the 128 positions before the
    slice. Expectations derived from the page geometry, not from the module's arithmetic."""
    r = round_of()
    t = cp4.stage_rows(r, 0, 0)

    def lanes(row):
        return t[row * 8 : row * 8 + 8]

    # local row r sits at page 1 + r//128, row r%128; the scale row is the page's last row
    for row in (0, 1, 63, 126, 127, 128, 129, 255, 256, 383, 384, 511):
        page, within = divmod(128 + row, 128)
        assert lanes(row) == [page * 129 + within, -1, -1, page * 129 + 128, within, -1, -1, -1]
    # the 127/128/129 boundary: 127 is the last row of page 1, 128 the first of page 2
    assert lanes(127)[0] == 1 * 129 + 127 and lanes(127)[3] == 1 * 129 + 128
    assert lanes(128)[0] == 2 * 129 + 0 and lanes(128)[3] == 2 * 129 + 128
    assert lanes(129)[4] == 1
    # every latent row is inside the buffer and no two share a row
    latent = [lanes(rw)[0] for rw in range(512)]
    assert len(set(latent)) == 512
    assert max(latent) < cp4.WIN_STAGE_ROWS
    assert {lanes(rw)[3] for rw in range(512)} == {p * 129 + 128 for p in range(1, 5)}


def test_a_padded_row_stores_nothing():
    r = round_of(n_real=3 * 1024 + 40)
    t = cp4.stage_rows(r, 3, 0)
    for row in range(40, 512):
        assert t[row * 8 : row * 8 + 8] == [-1] * 8
    assert t[39 * 8] == 1 * 129 + 39
    # the other ranks' slices of this round are entirely padding on rank 3's slice 1
    t = cp4.stage_rows(r, 3, 1)
    assert t == [-1] * (8 * 512)


def test_the_publication_rows_write_the_owners_last_page_into_the_arena():
    """The round-ending publication is the same store into the arena's window page: lane 0 the page's rows,
    lane 3 the page's scale row, lane 4 the byte. The page's first row is the engine's (it decides the block),
    so it is an argument."""
    r = round_of()
    t = cp4.publish_rows(r, 5000)
    assert t[0:8] == [5000, -1, -1, 5000 + cp4.WINDOW, 0, -1, -1, -1]
    assert t[127 * 8 : 128 * 8] == [5127, -1, -1, 5128, 127, -1, -1, -1]
    # a short tail publishes only the positions it has
    short = cp4.publish_rows(round_of(n_real=3 * 1024 + 40), 5000)
    assert short[39 * 8] == 5039
    # the table is one entry a COLUMN of the slice (`8 * R`), so a short tail leaves the rest of the slice's
    # columns unlisted -- not just the rest of one page
    assert short[40 * 8 :] == [-1] * (8 * (cp4.R - 40))


def test_the_rounds_index_tables_are_the_fills_arithmetic_at_its_own_columns():
    """`ix_vis`, `blk`, `ix_visb` and `cmp_blocks` at the round's own positions: the visible entry count is the
    fill's `(pos + 1) / ratio`, each query block publishes its first position and the entries its last column
    sees, and a column's history pages are the pool's consecutive `pair_rows` blocks up to its count."""
    rnd = round_of()
    # `qb` is the STEP SHAPE's query block (`Shape.qb` = 128 for a prefill row), which is the width
    # `ds_ix_gslot` reads `blk` at: it reads `blk[0, b]`/`blk[1, b]` for b in 0..`Shape.blocks`. The staging's
    # 64-column window slot is a different number, and using it made blocks 1..3 claim q = pos0 + 64b and half
    # the entries their last column can see.
    t = cp4.index_tables(rnd, 0, heads=64, qb=cp4.QUERY_BLOCK, pages=8, kmax=8192, pair_rows=97)
    assert t["ix_vis1"][:4].tolist() == [1, 2, 3, 4]
    assert t["ix_vis2"][:4].tolist() == [0, 1, 1, 2]
    # a block's first position and the entries its last column sees (128 columns, ratio 2): 512 columns are
    # four blocks, and the last one's last column (511) sees (0 + 512) / 2 = 256 entries
    assert t["blk2"][:8].tolist() == [0, 64, 128, 128, 256, 192, 384, 256]
    # a slice's block table is `2 * R` lanes and the round carries one a slice
    assert len(t["blk2"]) == 2 * cp4.R * rnd.n_slices
    # slice 1 starts at position 512: its first block claims q = 512, seen = (512 + 128) / 2 = 320
    assert t["blk2"][2 * cp4.R : 2 * cp4.R + 2].tolist() == [512, 320]
    # a query block narrower than the shape's would silently mislabel every block after the first
    for bad in (64, 96, 0, -128):
        with pytest.raises(cp4.Cp4GeometryError):
            cp4.index_tables(rnd, 0, heads=64, qb=bad, pages=8, kmax=8192, pair_rows=97)
    # the pages: page i is row i * pair_rows, and a column sees ceil(vis / 128) of them
    c = 300
    assert t["ix_vis2"][c] == 150
    assert t["cmp_blocks2"][c * 8 : c * 8 + 8].tolist() == [0, 97, -1, -1, -1, -1, -1, -1]
    assert t["cmp_blocks2"][0:8].tolist() == [-1] * 8  # column 0 sees no entry at ratio 2
    # the prefilter's block count is rounded to 64 and capped at kmax / 8
    assert t["ix_visb2"][1] == 64
    assert int(t["ix_visb1"].max()) <= 8192 // 8
    # THE TABLES ARE int32 ARRAYS the runner uploads as they are: a returned list would make every round pay
    # a `np.ascontiguousarray(list, int32)` conversion, which was 233 ms of the round's host time.
    for name, values in t.items():
        assert isinstance(values, np.ndarray), name
        assert values.dtype == np.int32, name
        assert values.flags["C_CONTIGUOUS"], name


def test_the_vectorised_index_tables_are_the_scalar_arithmetic_and_are_not_a_round_cost():
    """`cp4.index_tables` against the scalar form it replaced, over every admitted geometry, and its cost.

    The tables are `R * pages` a slice a ratio, and `pages` is the CAPACITY page count (`kmax / 128`), so the
    scalar builder ran 8.26 M Python iterations a round a rank at the serving config and cost 412 ms -- 22 %
    of a 1.886 s round, with the device idle. The vectorised builder must be the same table and must not be
    a round's cost: the timing bound below is ~10x the measured 35 ms and ~1/10 of the scalar 412 ms, so it
    fails on the old code and passes with a wide margin here.
    """

    def scalar(rnd, rank, pages, kmax, pair_rows):
        out = {}
        for ratio in (1, 2):
            vis_all, blk_all, visb_all, blocks_all = [], [], [], []
            visc_all = []
            for sl in range(rnd.n_slices):
                pos0 = rnd.my_start(rank) + sl * cp4.R
                real = min(max(0, rnd.n_real - (rank * rnd.tp + sl * cp4.R)), cp4.R)
                vis = [(pos0 + c + 1) // ratio if c < real else 0 for c in range(cp4.R)]
                vis_all.extend(vis)
                blk = [0] * (2 * cp4.R)
                seen_all = (pos0 + real) // ratio
                for b0 in range(0, real, cp4.QUERY_BLOCK):
                    q = pos0 + b0
                    blk[2 * (b0 // cp4.QUERY_BLOCK)] = q
                    blk[2 * (b0 // cp4.QUERY_BLOCK) + 1] = min(
                        (q + cp4.QUERY_BLOCK) // ratio, seen_all
                    )
                blk_all.extend(blk)
                visb_all.extend(min(((v + 7) // 8 + 63) // 64 * 64, kmax // 8) for v in vis)
                visc_all.extend(min(((v + 7) // 8) * 8, 8 * 576) for v in vis)
                for c in range(cp4.R):
                    pages_seen = -(-vis[c] // 128)
                    blocks_all.extend(
                        i * pair_rows if i < pages_seen else -1 for i in range(pages)
                    )
            out[f"ix_vis{ratio}"] = vis_all
            out[f"blk{ratio}"] = blk_all
            out[f"ix_visb{ratio}"] = visb_all
            out[f"ix_visc{ratio}"] = visc_all
            out[f"cmp_blocks{ratio}"] = blocks_all
        return out

    geometries = [
        (1024, 0, 4096, 8, 8192),
        (1024, 0, 4096, 64, 8192),
        (1024, 4096, 4096, 96, 65536),
        (1024, 0, 2048, 8, 8192),      # a padded round
        (1024, 2048, 2048, 200, 100000),
        (2048, 0, 8192, 512, 400000),
        (1024, 102400, 4096, 256, 131072),
        (4096, 4096, 16384, 640, 400000),
        (1024, 0, 4096, 1, 8192),      # one page: every column sees at most one
    ]
    for tp, start, nreal, pages, kmax in geometries:
        rnd = cp4.Round(tp, start, nreal, 4)
        for rank in range(4):
            want = scalar(rnd, rank, pages, kmax, cp4.PAIR_ROWS)
            got = cp4.index_tables(
                rnd, rank, heads=64, qb=cp4.QUERY_BLOCK, pages=pages, kmax=kmax,
                pair_rows=cp4.PAIR_ROWS,
            )  # fmt: skip
            for name, values in want.items():
                assert np.array_equal(np.asarray(values, np.int32), got[name]), (
                    tp, start, nreal, pages, rank, name
                )
    # `out=`: caller-owned buffers (the round's pinned upload buffers) are written IN PLACE and give the same
    # values -- the production round builds the 33 MiB `cmp_blocks` pair straight into the pinned set
    rnd = cp4.Round(1024, 8192, 4096, 4)
    want = cp4.index_tables(
        rnd, 1, heads=64, qb=cp4.QUERY_BLOCK, pages=64, kmax=8192, pair_rows=cp4.PAIR_ROWS
    )
    nsl = rnd.n_slices
    sizes = {
        "ix_vis1": 4 * cp4.R * nsl, "ix_vis2": 4 * cp4.R * nsl,
        "ix_visb1": 4 * cp4.R * nsl, "ix_visb2": 4 * cp4.R * nsl,
        "ix_visc1": 4 * cp4.R * nsl, "ix_visc2": 4 * cp4.R * nsl,
        "blk1": 4 * 2 * cp4.R * nsl, "blk2": 4 * 2 * cp4.R * nsl,
        "cmp_blocks1": 4 * 64 * cp4.R * nsl, "cmp_blocks2": 4 * 64 * cp4.R * nsl,
    }  # fmt: skip
    buffers = {name: np.full(nbytes, 0x5A, np.uint8) for name, nbytes in sizes.items()}
    got = cp4.index_tables(
        rnd, 1, heads=64, qb=cp4.QUERY_BLOCK, pages=64, kmax=8192, pair_rows=cp4.PAIR_ROWS,
        out=buffers,
    )  # fmt: skip
    for name, values in want.items():
        assert np.array_equal(values, got[name]), name
        # the returned array IS the caller's buffer, not a copy of it
        assert got[name].base is buffers[name] or got[name].ctypes.data == buffers[name].ctypes.data, name
        assert np.array_equal(buffers[name].view(np.int32), values), name

    # the production geometry, once: the round's own cost bound
    kmax = -(-(512000 + 2048) // 4096) * 4096
    rnd = cp4.Round(1024, 0, 4096, 4)
    started = time.perf_counter()
    tables = cp4.index_tables(
        rnd, 0, heads=64, qb=cp4.QUERY_BLOCK, pages=kmax // 128, kmax=kmax,
        pair_rows=cp4.PAIR_ROWS,
    )  # fmt: skip
    elapsed = time.perf_counter() - started
    assert tables["cmp_blocks1"].size == 2 * cp4.R * (kmax // 128)
    assert elapsed < 0.12, f"index_tables took {elapsed * 1e3:.0f} ms a round (the bound is 120 ms)"
    # the two masks, the same rule: they were 48 ms of a round's host time between them
    for build in (
        lambda: cp4.window_mask(rnd, 0),
        lambda: cp4.compressed_mask(rnd, 0, 1),
        lambda: cp4.compressed_mask(rnd, 0, 2),
    ):
        started = time.perf_counter()
        build()
        assert time.perf_counter() - started < 0.02


def test_the_rounds_uploaded_tables_include_one_store_table_a_slice():
    r = round_of()
    stub = cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG))
    slots = stub.slots(r, 0)
    assert set(slots) == {
        # the staging's slot tables: per round and per slice, because qpos0/klen/kmin depend on the round's
        # start position and its real length (a constant table left klen 0 and the attention saw no keys)
        "win_slots",
        # the head's gather reads the owner's local column (a (T, 24) coefficient table's lanes are strided)
        "owner_col",
        "stage_rows.0", "stage_rows.1",
        # the compressor STORE's rows, one table a ratio and a slice: the fill writes these for a plan row and
        # a round runs no fill, so every compressed store wrote staging row 0 of its pair
        "comp_store_r1.0", "comp_store_r1.1", "comp_store_r2.0", "comp_store_r2.1",
    }
    # THE INDEX TABLES ARE NOT `slots` TABLES: they are the round's step tables, `cp4.index_tables` is their
    # one implementation and `_cp4_upload_step_tables` writes them. `slots` used to build them too, so every
    # round wrote the same 33 MiB twice -- and the slower of the two cost 0.43 s of the round's host time.
    assert not {"ix_vis1", "ix_vis2", "blk1", "blk2", "ix_visb1", "ix_visb2",
                "cmp_blocks1", "cmp_blocks2"} & set(slots)
    # and the six dead mask/position tables are gone: no CP4 recipe declares any of them
    assert not {"win_mask", "comp_mask_r1", "comp_mask_r2", "comp_pos", "rope_pos",
                "comp_gpos_r2"} & set(slots)
    # a slice's table: 8 fields x 8 slots, the frame the staging's keys live in
    table = slots["win_slots"]
    assert len(table) == 2 * 64

    def slice_fields(offset: int) -> dict[str, list[int]]:
        # SLOT-major: the runtime's dim0 (the field) is contiguous, so (field f, slot s) is s * 8 + f
        return {
            name: [table[offset + s * 8 + f] for s in range(8)]
            for f, name in enumerate(
                ("group", "qcol0", "qpos0", "key0", "klen", "pad", "kmin", "W")
            )
        }

    fields = slice_fields(0)
    assert fields["qpos0"] == [cp4.WINDOW + 64 * s for s in range(8)]
    # field 1 is the slot's first OUTPUT column: the output is (head_dim, heads * T), so slot s starts at
    # s * heads * 64 -- leaving it 0 made every slot claim the first block (the out kernel zeroed 7/8)
    assert fields["qcol0"] == [s * 64 * 64 for s in range(8)]
    assert fields["key0"] == [0] * 8 and fields["klen"] == [cp4.WIN_STAGE_KEYS] * 8
    assert fields["W"] == [cp4.WINDOW] * 8
    # rank 0's slice 0 starts the prompt: the 128 positions before it do not exist, so its kmin is WINDOW and
    # its page 0 (never stored) is excluded; slice 1's prefix is real
    assert fields["kmin"] == [cp4.WINDOW] * 8
    second = slice_fields(64)
    assert second["kmin"] == [0] * 8
    assert slots["stage_rows.0"] == cp4.stage_rows(r, 0, 0)


def test_every_slot_table_has_an_upload_address_and_the_dead_tables_are_gone():
    """A `Cp4.slots` table with no address branch is SILENTLY SKIPPED by `_cp4_upload_tables` (`address is
    None: continue`) -- that is how `owner_col` (the head's gather column index, which `cp4/col` binds as
    `cols`) went unuploaded: its branch sat inside the upload loop, after the `None` check, and no address
    branch named it, so the gather read column 0 (or stale memory) instead of the round's owner column.
    The six mask/position tables were the opposite fault: built and uploaded every round although no CP4
    recipe declares them, with a uint16 payload cast to int32 (2x their tables; `comp_mask_r2` wrote 1 MB
    past its table into the ordinary step tables)."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import runner as R
    from resin_models_gaudi.deepseek_v41.model import Shape

    r = round_of()
    stub = cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG))
    slots = stub.slots(r, 0)
    off = {"cp4_rows": 0x1000, "cp4_comp_store1": 0x9000, "cp4_comp_store2": 0x11000}
    fake = SimpleNamespace(
        model=SimpleNamespace(
            tables={Shape(512, True): SimpleNamespace(off=off)},
            table=0x20000,
            cp4=SimpleNamespace(buf={"win_slots": 0x30000, "owner_col": 0x31000}),
        )
    )
    for name in slots:
        assert R.DeepSeekV41GaudiRunner._cp4_table_address(fake, name, r) is not None, (
            f"{name} has no upload address, so `_cp4_upload_tables` skips it"
        )
    # the head's gather column is the CP4 buffer `cp4/col` binds as `cols`
    assert R.DeepSeekV41GaudiRunner._cp4_table_address(fake, "owner_col", r) == 0x31000
    for dead in ("win_mask", "comp_mask_r1", "comp_mask_r2", "comp_pos", "rope_pos", "comp_gpos_r2"):
        assert R.DeepSeekV41GaudiRunner._cp4_table_address(fake, dead, r) is None


# ------------------------------------------------------------------ the ledger at the serving config
def _serving_admission(media: bool):
    """THE MEASURED BOOT'S OWN INPUTS, not a planning baseline. Every term is what the production boot at
    HEAD (media=True tp4 preset, CP4 on by default, 512k) actually passed to `cp4.admission`:

    * `free` = `memory_info()[0]` read at `_cp4_attach`, i.e. AFTER the KV pool, the state and the ordinary
      recipes' workspace are allocated -- the ledger's `cp4 weights: free 2.77 GiB` line, plus the CP4
      weights' arena (5.71 GiB) and the round's buffers, which the ledger prices separately. The boot
      printed `available 10.29 GiB`, and `available` IS `free + reclaimed` with `reclaimed=0`, so the
      boot's `free` was 10.29 GiB. (The production path passes `reclaimed=0`: the two reclaims are
      ALLOCATIONS, already reflected in a `memory_info()` reading taken after they were made -- crediting
      them again double-counted 4.65 GiB, which is the error this test used to make.)
    * `workspace` = the ledger's `recipes: workspace 4.16 GiB`.
    * `vision_grid` = `vision_grid_reserve()`, 6.69 GiB, as the boot passed for media.
    * `pool` = `comp_pool_bytes(kmax, owners)` with 4 owners (the boot's `geo.owners`), 0.7480 GiB at the
      boot's `kmax = 516,096` (`ceil((512,000 + 2,048) / 4,096) * 4,096`).

    Reproduced exactly: available 10.29, needed 9.99, fits.
    """
    gib = 1 << 30
    import resin_models_gaudi.deepseek_v41.model as _M

    vision_grid = _M.DeepSeekV41Gaudi.vision_grid_reserve(None) if media else 0
    return cp4.admission(
        free=int(10.29 * gib),
        reclaimed=0,
        cfg=CFG,
        layers=40,
        tp=1024,
        workspace=int(4.16 * gib),
        vision_grid=vision_grid,
        pool=cp4.comp_pool_bytes(516_096, 4),
    )


def test_the_two_reclaims_are_the_bytes_this_branch_actually_frees():
    gib = 1 << 30
    # the index slab: 4*kmax*TMAX -> 4*kmax*128 at a 512k context
    assert cp4.RECLAIM_IX_SLAB == 4 * 516_096 * (2048 - 128)
    assert abs(cp4.RECLAIM_IX_SLAB / gib - 3.69140625) < 1e-9
    # the head: 4*V_r*TMAX*nranks -> 4*V_r*HEAD_COLS*nranks at 129280 vocabulary and four ranks
    assert cp4.RECLAIM_LOGITS == 4 * (129_280 // 4) * (2048 - 64) * 4
    assert abs(cp4.RECLAIM_LOGITS / gib - 0.9555) < 1e-3
    assert cp4.reclaimed(CFG) == cp4.RECLAIM_IX_SLAB + cp4.RECLAIM_LOGITS
    assert abs(cp4.reclaimed(CFG) / gib - 4.6469) < 1e-3


def test_cp4_admits_at_512k_eight_sequences_text_only():
    """The ledger at the target configuration, in bytes: the replicated weights, the round's activations, the
    slice state and the margin, against the MEASURED headroom (`_serving_admission`, the boot's own inputs).

    The ledger terms are the boot's; `available` is the boot's too (10.29 GiB, see `_serving_admission`), and
    the text-only case is the same admission with the vision grid absent -- which is what makes the media
    delta readable as the tower's grid alone."""
    a = _serving_admission(media=False)
    gib = 1 << 30
    assert a.weights == cp4.arena_bytes(CFG, 40)
    assert abs(a.weights / gib - 5.7063) < 1e-3
    assert abs(a.activations / gib - 0.7586) < 1e-3
    # slice_state is only the mHC site's r now: X/X_out/X_prev and the pre-mix tables were a SECOND
    # count of activations_bytes' first and fourth terms (0.0782 GiB at tp=1024), removed in the commit
    # that freed TP=4096. `needed` is the number that must be right, and it is pinned at 1629/1675.
    assert abs(a.slice_state / gib - 0.000244) < 1e-3
    assert abs(a.available / gib - 10.29) < 1e-2, "the measured boot's free at _cp4_attach"
    # AND THE PRODUCTION CALL MUST NOT ADD THE RECLAIMS A SECOND TIME. `_cp4_attach` passes the free memory it
    # MEASURES at that point, which is already after the bounded index slab and the compact head are allocated,
    # so crediting `cp4.reclaimed` again presents 12.99 GiB of headroom where there are 8.35 and lets media-on
    # (9.40 needed) and TP=4096 (8.87 needed) past the guard. The pre-reclaim arithmetic above stays for
    # planning from the old 3.70 baseline; production passes 0.
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as _m

    _src = inspect.getsource(_m.DeepSeekV41Gaudi._cp4_attach)
    assert "reclaimed=0" in _src, "production CP4 admission must not credit the reclaims a second time"
    assert "reclaimed=C4.reclaimed(" not in _src, "production CP4 admission double-counts the reclaims"
    # the guard therefore REFUSES both configurations that do not really fit
    _real = cp4.admission(free=int(8.3469 * gib), reclaimed=0, cfg=CFG, layers=40, tp=4096,
                          workspace=int(4.1 * gib))
    assert not _real.fits, "TP=4096 text (8.98 GiB needed) must be refused at 8.35 GiB of real headroom"
    # and TP=1024 with the vision tower: 9.34 GiB needed against the same 8.35 -- also admitted on the old code
    # `vision_over` is the grid BEYOND the recipe workspace slot (the tower and the largest recipe share one
    # slot), so the grid has to exceed the workspace before it adds anything: 4.1 + 2.59 = 6.7 GiB of grid is
    # the ~2.59 GiB of real media overhead (9.3955 needed against 6.8055 for text), which clears the 1.54 GiB
    # of slack and makes the assertion about the GUARD rather than about a tuned constant
    _media = cp4.admission(free=int(8.3469 * gib), reclaimed=0, cfg=CFG, layers=40, tp=1024,
                           workspace=int(4.1 * gib), vision_grid=int(6.7 * gib))
    assert not _media.fits, "TP=1024 media (9.34 GiB needed) must be refused at 8.35 GiB of real headroom"
    # and the serving config itself still fits, so the guard is not simply refusing everything
    _text = cp4.admission(free=int(8.3469 * gib), reclaimed=0, cfg=CFG, layers=40, tp=1024,
                          workspace=int(4.1 * gib))
    assert _text.fits, "TP=1024 text (6.75 GiB needed) must fit in 8.35 GiB of real headroom"
    # 7.4632: 6.7152 plus the compressed pools (0.7480 GiB, `test_the_admission_ledger_counts_the_
    # compressed_pools_and_grows_with_kmax`) -- the ONE term that scales with `kmax`, which the ledger was
    # missing when 6.7152 was pinned. The boot's own line priced it: needed 9.99.
    assert abs(a.needed / gib - 7.4632) < 1e-3
    assert a.fits, a.refusal()
    # the slack at the measured headroom, less the pool: 10.29 - 7.4632
    assert abs((a.available - a.needed) / gib - 2.8268) < 1e-2


def test_the_admission_ledger_counts_the_compressed_pools_and_grows_with_kmax():
    """The ledger's ONE term that scales with `kmax`, and it was missing.

    `_cp4_buffers` allocates `comp_pool` as four whole-context owner pools -- 0.7480 GiB at the 512k geometry --
    and `cp4.admission` had no term that grew with `kmax` at all. A permissive error on the available side (the
    double-counted 4.6469 GiB reclaims) hid a missing term on the needed side, which is how TP=2048 came to be
    quoted as fitting without ever having been checked. This test fails on the code before the fix: `pool` did
    not exist, so the ledger could not grow with `kmax`.
    """
    gib = 1 << 30
    small = cp4.admission(free=0, reclaimed=0, cfg=CFG, layers=40, tp=1024, workspace=0,
                          pool=cp4.comp_pool_bytes(8192, 4))
    big = cp4.admission(free=0, reclaimed=0, cfg=CFG, layers=40, tp=1024, workspace=0,
                        pool=cp4.comp_pool_bytes(528384, 4))
    # the pool is the ONLY kmax-scaled term, so the growth is exactly the pool's growth
    assert big.needed - small.needed == cp4.comp_pool_bytes(528384, 4) - cp4.comp_pool_bytes(8192, 4)
    assert big.needed > small.needed, "the ledger must grow with kmax"
    # and at the serving geometry (`kmax` 528,384 = 512,000 + 2,048 rounded to 4,096) it is 0.7656 GiB. The
    # reviewer's 0.7480 was a close approximation from a slightly different geometry; the computed figure is
    # the one the ledger now uses.
    serving = cp4.comp_pool_bytes(528384, 4)
    assert abs(serving / gib - 0.7656) < 1e-3, f"comp_pool at 512k is {serving / gib:.4f} GiB"
    # the ledger at 512k now shows TP=2048 is NOT comfortably fitting: 7.4925 + 0.748 = 8.24 of 9.70
    real = cp4.admission(free=int(9.70 * gib), reclaimed=0, cfg=CFG, layers=40, tp=2048,
                         workspace=int(4.1 * gib), pool=serving)
    assert real.needed > int(8.0 * gib), "TP=2048 with the pool counted is 8.10 GiB, not 7.49"
    assert real.fits, "TP=2048 still fits at the MEASURED 9.70 GiB, with ~1.4 GiB spare"
    # TP=4096 does not: 8.87 + 0.748 = 9.61 against 9.70 is 0.09 GiB, which is inside the margin's noise
    huge = cp4.admission(free=int(9.70 * gib), reclaimed=0, cfg=CFG, layers=40, tp=4096,
                         workspace=int(4.1 * gib), pool=serving)
    # 9.32 not 9.61: the ledger used to count X and the pre-mix tables twice (slice_state and
    # activations). The term the test guards -- the compressed pool, absent until ba612a9 -- is still
    # what separates this from the old 8.87, and TP=4096 is now INSIDE the 9.70 GiB available rather
    # than 0.09 short, which is the round-size lever.
    # 9.27 (was 9.32 before `moe_acc` went bf16: at tp=4096 that term is 4x this geometry's)
    assert (huge.needed / gib) > 9.2, "TP=4096 with the pool counted needs 9.27 GiB, not 8.87"


def test_cp4_admits_media_on_by_the_measured_boot():
    """THE MEASURED BOOT, not a hand-fed hypothetical. The production boot at HEAD (media=True tp4 preset,
    CP4 on by default, 512k) printed on all four ranks:

        CP4 admission: available 10.29 GiB, needed 9.99 GiB -> fits

    and deploy/models.py's `-tp4-text` comment records the same result at 10.30/10.00 from an earlier boot.
    This test used to assert the OPPOSITE -- that media-on at 512k is REFUSED by name -- and it passed only
    because `_serving_admission` hand-fed free=3.70 GiB and vision_grid=6.69 GiB: a pre-reclaim planning
    baseline presented as a measurement. Two errors compounded:

    * `free` here is `memory_info()` read AFTER the KV pool, the state and the ordinary recipes' workspace
      are allocated, so the two reclaims (the bounded index slab and the compact head) are ALREADY in it --
      which is why the production path passes `reclaimed=0` (model.py:1033, the double-count note). Feeding
      the OLD pre-reclaim 3.70 GiB AND crediting the reclaims on top counted 4.6 GiB twice.
    * the vision tower's grid beyond the shared recipe-workspace slot is NOT free: `vision_grid_reserve()`
      is 6.69 GiB against a ~4.16 GiB workspace slot, so `vision_over` is ~2.53 GiB. The boot ADMITS because
      `available` is 10.29 GiB (read after the reclaims) against 7.4632 GiB of text-side need + ~2.53 GiB of
      `vision_over` = 9.99 GiB.

    So the arithmetic below reproduces the boot's own inputs (free read after the reclaims, `reclaimed=0`,
    the tower's grid as measured), and asserts `fits` -- so if the ledger ever regresses past this boot,
    the test fails on the boot's own line rather than on a story. The refusal path is still covered by the
    second case, which removes the reclaims the way the pre-reclaim world was.
    """
    gib = 1 << 30
    a = _serving_admission(media=True)
    assert abs(a.available / gib - 10.29) < 1e-2, a.line()
    assert abs(a.needed / gib - 9.99) < 1e-2, a.line()
    assert a.fits, a.refusal()
    # and the refusal path stays covered: the same configuration WITHOUT the reclaims' funding is what the
    # pre-reclaim world actually was, and it is far short
    b = cp4.admission(
        free=int(3.70 * gib),
        reclaimed=0,
        cfg=CFG,
        layers=40,
        tp=1024,
        workspace=int(4.1 * gib),
        vision_grid=int(6.69 * gib),
    )
    assert not b.fits


# ------------------------------------------------------------------ the per-step dump hook
def test_the_per_step_dump_hook_is_gated_and_gives_each_step_its_own_directory():
    """`RESIN_DS41_DUMP_STEP` is the only synchronous way into `dump_step` (the HTTP server drives its steps
    from Rust), so it is what compares CP4 against the ordinary path on the same prompt. With it unset,
    nothing changes; with `RESIN_DS41_DUMP_DIR` set, each step gets its own subdirectory."""
    import os

    import resin.bench as B

    src = __import__("inspect").getsource(B)
    assert "RESIN_DS41_DUMP_STEP" in src
    assert "BatchPhase.PREFILL" in src, "the hook must count PREFILL steps, not decode"
    assert "_prefill_steps" in src
    # the model is the runner's `.model`, not the server's model NAME (`_model`)
    assert 'getattr(_r, "model", None) or getattr(_r, "_model", None)' in src
    # the dump directory: the flat default when the variable is unset, a subdirectory a step when it is set
    assert os.path.join("/base", "step3".replace(" ", "_")) == "/base/step3"
    assert "RESIN_DS41_DUMP_DIR" in __import__("inspect").getsource(
        __import__("resin_models_gaudi.deepseek_v41.model", fromlist=["x"])
    )


def test_the_slab_dump_never_reads_past_the_bounded_slab():
    """The per-column slab capture strides by `kmax` (the slab's column stride) but the slab holds only
    `ix_slab_cols` columns now: sampling past it would read whatever buffer follows. The dump skips those
    columns instead."""
    import inspect

    import resin_models_gaudi.deepseek_v41.model as M

    src = inspect.getsource(M)
    assert "if _c >= self.ix_slab_cols:" in src
    assert "for _c in (0, 1, 700, 1000, 1441, 1746, 2047):" in src
    # and the list counts ride along: a list that matches with different counts is the emit, not the threshold
    assert "ixlslots_" in src


def test_the_dump_prints_one_series_per_arm_under_the_same_field_names():
    """A paired CP4-vs-oracle comparison needs both arms to print the SAME fields: the ordinary arm's per-layer
    block and the CP4 round's must be `dump.L{n} |p_attn| ...`, or a diff finds nothing to compare. And the
    ordinary block must not print at all when CP4 ran, or it would report stale partials from programs that
    did not execute."""
    import inspect

    import resin_models_gaudi.deepseek_v41.model as M

    src = inspect.getsource(M.DeepSeekV41Gaudi.dump_step)
    assert "_cp4_ran" in src
    assert "if _cp4_ran:" in src, "the ordinary per-layer block must be skipped when CP4 ran"
    # both blocks use the same line shape
    assert src.count('|p_attn| {np.linalg.norm(_pa):.4f} ') == 1
    assert src.count('"[dump {tag}]   L{') == 2, (
        "the ordinary block (L{i}) and the CP4 block (L{_l}) must both print `[dump {tag}]   L{n}: ...`"
    )


def test_the_cp4_arena_is_reserved_out_of_the_kv_pool():
    """The pool is sized from the free memory at attach, so without a reserve the reclaims' headroom goes into
    the pool and the CP4 arena's 5.71 GiB allocation fails with status 26 -- which the first boot did. The
    reserve is the arena plus the round's buffers plus the margin, and it is zero when CP4 is not requested."""
    gib = 1 << 30
    need = (
        cp4.arena_bytes(CFG, 40)
        + cp4.activations_bytes(CFG, 1024)
        + cp4.slice_state_bytes(CFG, 1024)
        + cp4.SAFETY_MARGIN
    )
    assert abs(need / gib - 6.7152) < 1e-3
    # the same number the admission's `needed` is, so the pool cannot grow into it
    a = cp4.admission(free=0, reclaimed=0, cfg=CFG, layers=40, tp=1024, workspace=0)
    assert a.needed == need
    import inspect

    import resin_models_gaudi.deepseek_v41.model as M

    src = inspect.getsource(M.DeepSeekV41Gaudi)
    assert "def cp4_reserve(self) -> int:" in src
    assert "if not self.cp4_requested:\n            return 0" in src
    assert "return reserve + self.cp4_reserve()" in src
    # and a refused arena says so by name instead of surfacing a bare status 26
    assert "The allocator refused the arena itself" in src


def test_each_kv_owner_has_its_own_replicated_compressed_pool():
    """The reference keeps FOUR compressed pools, one per KV source (``global_comp_kv_hbm_[0..3]`` for L2, L8,
    L14, L20, with L24/L28/L32/L36 reading L20's). The round kept ONE and gathered every source into it at the
    same rows, which is only correct inside a single round: each layer's attention runs before the next
    layer's seam overwrites those rows, so a CONTINUATION round (start_pos > 0) would read another owner's
    history for the earlier positions. The pools are per owner, and the layers that read an owner's pool share
    it."""
    from types import SimpleNamespace

    owners = (2, 8, 14, 20)
    kv_owner = {2: 2, 8: 8, 14: 14, 20: 20, 24: 20, 28: 20, 32: 20, 36: 20}
    pool_bytes = 4096
    model = SimpleNamespace(
        cp4=SimpleNamespace(buf={"comp_pool": 0x100000, "comp_pool_bytes": pool_bytes}),
        geo=SimpleNamespace(owners=owners),
        cfg=SimpleNamespace(kv_owner=kv_owner.__getitem__),
    )
    base = 0x100000
    assert cp4.pool_of(model, 2) == base
    assert cp4.pool_of(model, 8) == base + pool_bytes
    assert cp4.pool_of(model, 14) == base + 2 * pool_bytes
    assert cp4.pool_of(model, 20) == base + 3 * pool_bytes
    # the index sources read their KV source's pool, not their own slot
    for layer in (24, 28, 32, 36):
        assert cp4.pool_of(model, layer) == cp4.pool_of(model, 20)
    assert len({cp4.pool_of(model, o) for o in owners}) == len(owners)
    # a model stub with no geometry falls back to the first pool rather than raising
    stub = SimpleNamespace(cp4=model.cp4)
    assert cp4.pool_of(stub, 8) == base


def test_the_round_publishes_its_compressed_history_into_the_arena():
    """The round's compressed entries live only in the private replicated pool; the ARENA's HISTORY blocks --
    which an ordinary tail row, ANY decode after the round (the needle query) and a prefix-cache hit read -- were
    never written. The reference has no such gap (`dsv41_cp4_prefill.cpp:3092-3097` writes the slot decode reads
    at `dsv41_engine.cpp:7377`). The publication is a SCATTER: the arena interleaves four owners per 256-token
    HISTORY block, and at ratio 2 an owner has one page pair a block."""
    from types import SimpleNamespace

    owners = (2, 8, 14, 20)
    geo = SimpleNamespace(
        owners=owners,
        ratios=(2, 2, 2, 1, 2, 2, 2, 2),  # index 2 -> 2, index 8/14 -> 2, index 20 -> 1
        owner_pages=lambda o: 256 // geo.ratios[owners.index(o)] // 128,
        owner_offset=lambda o: sum(
            cp4.PAIR_ROWS * (256 // geo.ratios[owners.index(x)] // 128)
            for x in owners[: owners.index(o)]
        ),
    )
    pool_bytes = 0x100000
    rnd = cp4.Round(1024, 0, 4096, 4)
    copies = cp4.comp_history_copies(rnd, geo, lambda block: 1000 * block, pool_bytes)
    # 16 pages a ratio-2 owner and 32 for the ratio-1 owner: 80 a round
    assert len(copies) == 16 * 3 + 32, len(copies)
    # the first page of owner 2 (ratio 2, the first owner) is its pool's page 0 -> arena block 0 + its offset
    src, dst, rows = copies[0]
    assert rows == cp4.PAIR_ROWS
    assert src == 0
    assert dst == 0 + geo.owner_offset(2) + 0
    # page 1 of a ratio-2 owner is the NEXT HISTORY block (one page pair a block at ratio 2), not the next page
    # of the same block -- that is why this cannot be one contiguous gather
    src1, dst1, _ = copies[1]
    assert src1 == cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
    assert dst1 == 1000 * 1 + geo.owner_offset(2)
    # the ratio-1 owner packs TWO pages a block, so its second page is 97 rows further into the SAME block
    ratio1 = [c for c in copies[48:]]  # the last owner's 32 pages
    assert ratio1[1][1] == 1000 * 0 + geo.owner_offset(20) + cp4.PAIR_ROWS


def _history_geo():
    from types import SimpleNamespace

    owners = (2, 8, 14, 20)
    geo = SimpleNamespace(
        owners=owners,
        ratios=(2, 2, 2, 1, 2, 2, 2, 2),
        pending_owners=tuple(o for o, r in zip(owners, (2, 2, 2, 1), strict=True) if r > 1),
        owner_pages=lambda o: 256 // geo.ratios[owners.index(o)] // 128,
        owner_offset=lambda o: sum(
            cp4.PAIR_ROWS * (256 // geo.ratios[owners.index(x)] // 128)
            for x in owners[: owners.index(o)]
        ),
    )
    return geo


def test_a_padded_round_publishes_only_the_history_its_real_entries_fill():
    """A padded round published `round_tokens // ratio // WINDOW` pages -- the WHOLE 4*Tp round's -- so its
    scatter named arena blocks past the plan's real entries, and the row's table CLAMPED them onto its last
    block: every page of the round scattered onto one block, overwriting another owner's entries there (and
    for an empty table, a negative index reached into the previous row's blocks).

    A 404-real-token round at ratio 2 has 202 entries, i.e. TWO pages; at ratio 1, 404 entries, i.e. FOUR.
    """
    geo = _history_geo()
    rnd = cp4.Round(1024, 4096, 404, 4)
    copies = cp4.comp_history_copies(rnd, geo, lambda block: 1000 * block, 0x100000)
    # ratio 2: pages 16 and 17 (start_pos 4096 -> entry 2048 -> page 16); ratio 1: pages 32..35
    assert len(copies) == 2 * 3 + 4, len(copies)
    pool = 0x100000
    # ratio 2: pages 16, 17, one page pair a 256-token HISTORY block, so one block a page
    ratio2 = copies[:6]  # owner-major, page-minor
    for k, page in enumerate((16, 17)):
        for slot, owner in enumerate((2, 8, 14)):
            src, dst, rows = ratio2[slot * 2 + k]
            assert src == slot * pool + page * cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
            assert dst == 1000 * page + geo.owner_offset(owner)
            assert rows == cp4.PAIR_ROWS
    # ratio 1: pages 32..35, TWO page pairs a block, so pages 32/33 are block 16's slots 0/1
    ratio1 = copies[6:]
    assert [(c[1] // 1000, c[1] % 1000) for c in ratio1] == [
        (16, geo.owner_offset(20)),
        (16, geo.owner_offset(20) + cp4.PAIR_ROWS),
        (17, geo.owner_offset(20)),
        (17, geo.owner_offset(20) + cp4.PAIR_ROWS),
    ]
    assert [c[0] for c in ratio1] == [
        3 * pool + page * cp4.PAIR_ROWS * cp4.KV_ROW_BYTES for page in (32, 33, 34, 35)
    ]
    # and the whole round's page count is what a FULL round publishes
    full = cp4.comp_history_copies(cp4.Round(1024, 0, 4096, 4), geo, lambda b: 1000 * b, 0x100000)
    assert len(full) == 16 * 3 + 32


def test_a_round_at_a_restored_prefix_seeds_the_pool_from_the_arena():
    """B1: a CP4 round that STARTS AT A RESTORED PREFIX attends to the pool, not the request's KV.

    The round's compressed attention and its index selection read `comp_pool` at ABSOLUTE page rows
    (`comp_tables`'s `cmp_blocks` ramp `i * PAIR_ROWS`), and the round's own compression writes there at the
    absolute page `start_pos/ratio/WINDOW + k`. Within one request the pool accumulates round by round, so a
    from-scratch prefill is right -- but a round with start_pos > 0 whose prefix was restored from the prefix
    cache (so the prefix's pages are in the ARENA's HISTORY blocks, not in the pool) reads zeros or the previous
    request's compressed KV for the whole prefix. `pool_seed_copies` is the fix: the prefix's pages, arena ->
    pool, emitted in the round's `embed` section.

    The invariant pinned here: the seed is EXACTLY `comp_history_copies` reversed for those pages -- the same
    (page, owner) -> (arena row, pool byte) pairs, with src and dst swapped.
    """
    geo = _history_geo()
    pool = 0x1000000  # 16 MB a slot: room for 64 pages of 97 rows (3.2 MB)
    start = 8192
    rnd = cp4.Round(1024, start, 404, 4)
    seed = cp4.pool_seed_copies(rnd, geo, lambda block: 1000 * block, pool)
    # the prefix's own pages: 32 a ratio-2 owner, 64 for the ratio-1 owner
    assert len(seed) == 32 * 3 + 64, len(seed)
    # what publishing the same prefix (a round from 0 with start_pos tokens) would scatter
    prefix = cp4.Round(2048, 0, start, 4)  # tp 2048: 4*2048 = 8192 tokens, one round from 0
    pub = cp4.comp_history_copies(prefix, geo, lambda block: 1000 * block, pool)
    assert len(pub) == len(seed)
    # owner-major, page-minor in both: each seed descriptor is the publish descriptor reversed
    for (psrc, pdst, prows), (srow, pbyte, srows) in zip(pub, seed, strict=True):
        assert psrc == pbyte, (psrc, pbyte)
        assert pdst == srow, (pdst, srow)
        assert prows == srows == cp4.PAIR_ROWS
    # the first page of the first owner (ratio 2): arena block 0, its offset -> pool page 0 of slot 0
    assert seed[0] == (geo.owner_offset(2), 0, cp4.PAIR_ROWS)
    # page 1 of a ratio-2 owner is the NEXT history block (one page pair a block), pool page 1
    assert seed[1][0] == 1000 * 1 + geo.owner_offset(2)
    assert seed[1][1] == cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
    # the ratio-1 owner packs TWO pages a block: its second page is 97 rows into the SAME block
    ratio1 = seed[32 * 3 :]
    assert ratio1[1][0] == geo.owner_offset(20) + cp4.PAIR_ROWS
    assert ratio1[1][1] == 3 * pool + 1 * cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
    # a round from position 0 seeds nothing (its own compression writes every page it reads)
    assert cp4.pool_seed_copies(cp4.Round(1024, 0, 4096, 4), geo, lambda block: 1000 * block, pool) == []
    # and the round's own pages are NOT in the seed: the prefix is [0, start/ratio/WINDOW) only
    pageb = cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
    for slot in range(4):
        pages = [(pbyte - slot * pool) // pageb
                 for _s, pbyte, _r in seed if slot * pool <= pbyte < (slot + 1) * pool]
        want = 32 if slot < 3 else 64
        assert len(pages) == want, (slot, len(pages))
        assert max(pages) == want - 1, (slot, max(pages))


def test_the_pool_verify_spots_read_the_seeds_own_arithmetic():
    """`pool_verify_spots` (the `RESIN_DS41_CP4_POOL_VERIFY` diagnostic) must name the SAME pool byte and arena
    row the seed copies -- otherwise a byte comparison could pass on the wrong pages and "verify" nothing.

    The token-level negative control cannot see the seed: with the seed off on all four ranks and the pool
    dirty, `down_hit_off` still matched the reference (the sampled column's top-512 selection and the 4.7-10 nat
    margins absorb the corrupted prefix keys). The byte check is the mechanism check, so it has to be exact."""
    geo = _history_geo()
    pool = 0x1000000
    start = 8192
    rnd = cp4.Round(1024, start, 404, 4)
    seed = cp4.pool_seed_copies(rnd, geo, lambda block: 1000 * block, pool)
    spots = cp4.pool_verify_spots(rnd, geo, lambda block: 1000 * block, pool)
    # three pages an owner: the first, the middle and the last prefix page (4 owners)
    assert len(spots) == 4 * 3, len(spots)
    pageb = cp4.PAIR_ROWS * cp4.KV_ROW_BYTES
    want = {}
    for src_row, dst_byte, _rows in seed:
        slot = dst_byte // pool
        want[(slot, (dst_byte - slot * pool) // pageb)] = (dst_byte, src_row * cp4.KV_ROW_BYTES)
    for slot, page, pool_off, arena_off, rows in spots:
        assert rows == cp4.PAIR_ROWS
        assert (pool_off, arena_off) == want[(slot, page)], (slot, page)
    # every owner's first, middle and last page is covered, and no page is the round's own
    per_owner = {slot: sorted(p for s, p, *_ in spots if s == slot) for slot in range(4)}
    assert per_owner[0] == [0, 16, 31] and per_owner[3] == [0, 32, 63], per_owner
    assert cp4.pool_verify_spots(cp4.Round(1024, 0, 4096, 4), geo, lambda b: 1000 * b, pool) == []


def test_the_history_block_binding_raises_outside_the_rows_table():
    """The binding CLAMPED (`min(max(block, 0), width - 1)`), which is the same class of bug as the window
    page's clamp: a block the plan does not have scatters onto the last one it does. An empty table made the
    index -1, which reaches into the PREVIOUS row's blocks. Both raise now, by name."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import runner as R

    class _Table:
        # the plan's arrays are indexed across ROWS, so this row's range [4, 8) needs eight entries
        block_indptr = [4, 8]
        block_slab_ids = [10, 11, 12, 13, 14, 15, 16, 17]
        block_slotnums = [0, 1, 2, 3, 0, 1, 2, 3]

    model = SimpleNamespace(
        cp4=SimpleNamespace(), geo=SimpleNamespace(slab_rows=5248, history_block_rows=512)
    )
    # the window group's rows are irrelevant here: one block, at slab 0
    # the window group: one block a 128 positions, and the round ends at position 4095 -> block 31
    win = SimpleNamespace(
        block_indptr=[0, 32], block_slab_ids=list(range(32)), block_slotnums=[0] * 32,
        block_table_start_indices=[0],
    )  # fmt: skip
    self_ = SimpleNamespace(
        rank=0,
        model=model,
        geometry=SimpleNamespace(slab_rows=5248, window_block_rows=5248, history_block_rows=512),
    )
    R.DeepSeekV41GaudiRunner._cp4_bind_window_page(
        self_, cp4.Round(1024, 0, 4096, 4), SimpleNamespace(cache_groups=(win, _Table()))
    )
    row = model.cp4.hist_block_rows
    assert row(0) == 14 * 5248 + 0 * 512
    assert row(3) == 17 * 5248 + 3 * 512
    for bad in (-1, 4, 99):
        with pytest.raises(ValueError, match="outside this row's table"):
            row(bad)
    # an EMPTY table is not "block 0": it is an error, and the mapping is cleared, not left stale
    empty = SimpleNamespace(
        block_indptr=[4, 4], block_slab_ids=[10, 11, 12, 13, 14, 15, 16, 17], block_slotnums=[0] * 8
    )
    R.DeepSeekV41GaudiRunner._cp4_bind_window_page(
        self_, cp4.Round(1024, 0, 4096, 4), SimpleNamespace(cache_groups=(win, empty))
    )
    with pytest.raises(ValueError, match="outside this row's table of 0 blocks"):
        model.cp4.hist_block_rows(0)


def test_the_window_publication_is_left_aligned_and_in_bytes():
    """Two properties the publication must keep, both found by calling the function against the plan's helpers:

    - the page is LEFT-aligned: a position's row is `pos % 128` (the reader, `ds_gather_win_blk.c`: `lat0 +
      (pos & 127)`; the ordinary writer, `ds41/mod.rs:743-746`), so a tail of `n` positions that starts at the
      page's first one occupies rows `0 .. n-1`. Right-aligning coincides only when `n == 128`;
    - every copy is a BYTE range of a named source buffer, and the latents and their scales are separate copies
      (a page's scale row is one f32 a position).
    """
    full = cp4.Round(1024, 0, 4096, 4)
    assert full.owner.slice_real == 512
    copies = cp4.publish_copies(full)
    # the destination (relative to the layer's arena page row) starts at the page's FIRST row, never at 128-n
    assert copies[0][2] == 0, copies[0]
    # and the scales land on the page's own scale row
    assert copies[1][2] == cp4.WINDOW * cp4.KV_ROW_BYTES, copies[1]
    assert copies[1][3] == 4 * 128, copies[1]
    # a short tail: n_real = 4095 gives the owner 511 rows and n = 127, all of them its own
    short = cp4.Round(1024, 0, 4095, 4)
    assert short.owner.slice_real == 511 and not short.tail_spans_slices
    sc = cp4.publish_copies(short)
    assert sc[0][2] == 0, sc[0]
    assert sc[0][3] == 127 * cp4.KV_ROW_BYTES, sc[0]
    assert sc[1][2] == cp4.WINDOW * cp4.KV_ROW_BYTES, sc[1]
    assert sc[1][3] == 4 * 127, sc[1]
    # a PADDED round publishes too: 3673 real tokens leave the owner 89 rows in slice 0, and the gathered block
    # holds every column of the staging (SEAM_PAGES = 4), so the tail's first column (0) has a source
    x = cp4.Round(1024, 0, 3673, 4)
    assert x.owner.slice_real == 89 and x.publishable
    xc = cp4.publish_copies(x)
    assert xc[0][3] == 89 * cp4.KV_ROW_BYTES, xc[0]


def test_the_prior_page_and_the_publish_page_are_different_pages():
    """A continuation round READS the page holding `start_pos - 1` (the previous round's tail) and WRITES the
    page holding `real_end - 1` (its own). Binding one row for both made every round after the first read the
    page of its own last position -- which it had not published yet -- so the first 128 queries of each round
    attended over stale keys. At `start_pos == 0` there is no prior copy, which is why a single round was clean
    and anything longer was garbage."""
    cp = cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG))
    cp.layer_rows = (0, 129, 258)
    cp.win_prior_row, cp.win_pub_row = None, 9000
    # a round at position 0 has no prior page, and the publication still has its own
    assert cp.win_page_row(2) is None
    assert cp.win_page_row(2, publish=True) == 9000 + 258
    # a continuation round has both, and they are different pages of the arena
    cp.win_prior_row = 5000
    assert cp.win_page_row(2) == 5000 + 258
    assert cp.win_page_row(2, publish=True) == 9000 + 258
    assert cp.win_page_row(2) != cp.win_page_row(2, publish=True)


def test_the_window_page_index_is_row_relative_not_global():
    """The WINDOW group's row table is a SLIDING window of blocks: `block_table_start_indices[0]` is the first
    LOGICAL block it holds (34 of them at sliding_window=128, max_write=4096). A position's row-relative index is
    `pos // 128 - start`, which is the ordinary fill's own convention (`ds41/mod.rs:664`, `:727-728`:
    `pg - rows.window_first[k]`). Using the global block selects another block entirely: round 2 (start 4096,
    end 8192) holds logical 30..63, its publication is logical 63 -> offset 33, and rank 0's prior copy reads
    logical 31 -> offset 1 -- not the clamped 31, which is logical 61.
    """
    from types import SimpleNamespace

    import numpy as np

    start, width = 0, 64
    slabs = np.array([1] * width, np.uint32)
    slots = np.arange(width, dtype=np.uint32)
    group = SimpleNamespace(
        block_indptr=np.array([0, width], np.uint32),
        block_slab_ids=slabs,
        block_slotnums=slots,
        block_table_start_indices=np.array([start], np.uint32),
    )
    geo = SimpleNamespace(slab_rows=5248, window_block_rows=5248, history_block_rows=1024)
    model = SimpleNamespace(
        cp4=cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG)),
        _layer_rows=[129 * i for i in range(40)],
    )

    def bind(rnd):
        from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as R

        R._cp4_bind_window_page(SimpleNamespace(model=model, geometry=geo, rank=0), rnd, SimpleNamespace(
            cache_groups=(group, group)
        ))
        return model.cp4.win_prior_row, model.cp4.win_pub_row

    # round 2: publication = logical 63 -> slot 63, prior = logical 31 -> slot 31
    prior, publish = bind(cp4.Round(1024, 4096, 4096, 4))
    assert publish == 1 * geo.slab_rows + 63 * geo.window_block_rows, publish
    assert prior == 1 * geo.slab_rows + 31 * geo.window_block_rows, prior
    # a round at position 0 has no prior page, and publishes logical 31 -> slot 31
    prior0, publish0 = bind(cp4.Round(1024, 0, 4096, 4))
    assert prior0 is None
    assert publish0 == 1 * geo.slab_rows + 31 * geo.window_block_rows, publish0


def test_a_round_of_a_compressed_model_refuses_a_plan_without_a_history_group():
    """`_cp4_bind_window_page` REFUSES a round whose plan has no history block group when the model has
    compressed layers: the round scatters its compressed pages into the arena's HISTORY blocks (and the
    program is warmed at load with the scatter ops emitted), so running without the table would write the
    pages over arena block 0 (the R_HIST_BASE registers left at zero) and a later decode or ordinary tail
    row would read zeros. A model with NO compressed layers has nothing to scatter and binds nothing."""
    from types import SimpleNamespace

    import numpy as np

    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as R

    width = 34
    group = SimpleNamespace(
        block_indptr=np.array([0, width], np.uint32),
        block_slab_ids=np.array([1] * width, np.uint32),
        block_slotnums=np.arange(width, dtype=np.uint32),
        block_table_start_indices=np.array([30], np.uint32),
    )
    geo = SimpleNamespace(
        slab_rows=5248, window_block_rows=5248, history_block_rows=1024, owners=(2, 8, 14, 20)
    )
    model = SimpleNamespace(
        cp4=cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG)),
        _layer_rows=[129 * i for i in range(40)],
        geo=geo,
    )
    self = SimpleNamespace(model=model, geometry=geo, rank=0)
    # the window group alone (no cache_groups[1]): the window pages bind, then the history lookup fails and
    # the round REFUSES rather than running without the scatter
    rnd = cp4.Round(1024, 4096, 4096, 4)  # its pages (31 .. 63) are inside the table's 30 .. 63
    with pytest.raises(RuntimeError, match="history group"):
        R._cp4_bind_window_page(self, rnd, SimpleNamespace(cache_groups=(group,)))
    # a model with no compressed layers: no owners, nothing to scatter -> the same plan binds nothing
    geo.owners = ()
    R._cp4_bind_window_page(self, rnd, SimpleNamespace(cache_groups=()))
    assert model.cp4.win_pub_row is None and model.cp4.hist_block_rows is None


def test_a_window_page_outside_the_rows_table_is_an_error_not_a_none_row():
    """`page_row` must FAIL for a position outside the row's sliding table, and that failure must not be
    swallowed: the broad `except Exception` used to turn it into `win_prior_row = None` (leaving a stale
    `win_pub_row`), so the mistake surfaced later as a wrong-key read instead of at the binding."""
    from types import SimpleNamespace

    import numpy as np

    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as R

    width = 34
    group = SimpleNamespace(
        block_indptr=np.array([0, width], np.uint32),
        block_slab_ids=np.array([1] * width, np.uint32),
        block_slotnums=np.arange(width, dtype=np.uint32),
        block_table_start_indices=np.array([30], np.uint32),
    )
    geo = SimpleNamespace(slab_rows=5248, window_block_rows=5248, history_block_rows=1024)
    model = SimpleNamespace(
        cp4=cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG)),
        _layer_rows=[129 * i for i in range(40)],
    )
    self = SimpleNamespace(model=model, geometry=geo, rank=0)
    # a round whose last position is beyond logical 63 (the table holds 30..63) must raise, not bind None
    with pytest.raises(ValueError, match="outside this row's table"):
        R._cp4_bind_window_page(
            self, cp4.Round(1024, 8192, 4096, 4), SimpleNamespace(cache_groups=(group, group))
        )
    # and a plan with no window group binds nothing, without raising
    model.cp4.win_prior_row = model.cp4.win_pub_row = 12345
    R._cp4_bind_window_page(self, cp4.Round(1024, 0, 4096, 4), SimpleNamespace(cache_groups=()))
    assert model.cp4.win_prior_row is None and model.cp4.win_pub_row is None


def test_the_window_publication_reads_the_owners_gathered_keys_not_the_local_staging():
    """`win_lin` is per rank and holds THAT rank's tokens, so publishing from it copied rank r's positions
    384..511 into the page the decode reads as the round's last 128 positions -- three ranks in four were wrong,
    from the first round. The keys every rank has are the seam's gathered block (`win_src`, rank-major, the last
    `SEAM_ROWS` rows of each rank's staging), so the publication reads the OWNER's block."""
    full = cp4.Round(1024, 0, 4096, 4)
    assert full.owner.rank == 3 and full.owner.slice_real == 512
    copies = cp4.publish_copies(full)
    kinds = [c[0] for c in copies]
    assert kinds == ["src", "src"], kinds
    # the source is RELATIVE to `win_src + owner_rank * SEAM_ROWS` rows (the caller adds the register
    # `R_OWNER_RANK`), and the tail's first column (384) is `stage_row(WINDOW + 384) - WIN_STAGE_OFFSET` rows
    # into it -- the staging's own row arithmetic, because every staging page inserts a 129th scale row
    latent = copies[0]
    offset = cp4.WIN_STAGE_PAGES - cp4.SEAM_PAGES
    assert latent[1] == (
        cp4.stage_row(cp4.WINDOW + 384) - offset * 129
    ) * cp4.KV_ROW_BYTES
    assert latent[2] == 0
    assert latent[3] == 128 * cp4.KV_ROW_BYTES
    # the scales come from that block's page's scale row
    scale = copies[1]
    assert scale[1] == (
        (cp4.stage_scale_row(4) - offset * 129) * cp4.KV_ROW_BYTES
        + 4 * (384 % cp4.WINDOW)
    )
    assert scale[2] == cp4.WINDOW * cp4.KV_ROW_BYTES


def _staging_image():
    """The linear staging as the store writes it, in BYTES: five pages of 129 rows, where page ``p``'s row
    ``k`` is the byte ``p * 128 + k`` and its 129th row is those 128 columns' scales as f32 (which is exactly
    one 512-byte row, the layout the store writes).

    Written with ``stage_row``/``stage_scale_row`` -- the WRITER's own expressions -- so a reader that
    recomputes the layout differently disagrees with this image instead of with itself.
    """
    import numpy as np

    image = np.zeros((cp4.WIN_STAGE_ROWS, cp4.KV_ROW_BYTES), np.uint8)
    for page in range(cp4.WIN_STAGE_PAGES):
        for k in range(cp4.WINDOW):
            image[cp4.stage_row(page * 128 + k)] = (page * 128 + k) % 251
        scales = np.arange(cp4.WINDOW, dtype=np.float32) + page * 128
        image[cp4.stage_scale_row(page)] = np.frombuffer(scales.tobytes(), np.uint8)
    return image


def test_the_publication_reconstructs_the_page_from_the_gathered_block():
    """The round's publication, checked against an independent reconstruction of the staging.

    The gathered block is the staging's rows from page 1 on (``win_tail_send``), and the published page's row
    ``j`` must hold the staging row of the owner's column ``first + j`` -- exactly what a decode reads at
    ``lat0 + (pos & 127)``. This is the check that the block row is a STAGING row: every staging page inserts
    a 129th scale row, so a contiguous copy of 128 rows drifts a row a page, copies a SCALE row in as a key,
    and shifts everything after it (the old offset was ``first - SEAM_ROWS``, which was three rows short even
    for a full round).
    """
    import numpy as np

    image = _staging_image()
    offset = (cp4.WIN_STAGE_PAGES - cp4.SEAM_PAGES) * 129
    block = image[offset:].tobytes()  # what the seam sends, per rank
    for n_real, tp in ((4096, 1024), (4095, 1024), (3840, 1024), (3673, 1024), (5000, 1024),
                       (6273, 1024), (8192, 1024)):  # fmt: skip
        start = 0 if n_real <= 4 * tp else 4 * tp
        rnd = cp4.Round(tp, start, n_real - start, 4)
        assert rnd.publishable, (n_real, rnd.owner)
        real = rnd.owner.slice_real
        n = (rnd.real_end - 1) % cp4.WINDOW + 1
        first = real - min(n, real)
        page_bytes = np.zeros((cp4.WINDOW + 1, cp4.KV_ROW_BYTES), np.uint8)
        page_scales = np.zeros(cp4.WINDOW, np.float32)
        for kind, src, dst, nbytes in cp4.publish_copies(rnd):
            assert kind == "src"
            chunk = block[src : src + nbytes]
            assert len(chunk) == nbytes, (kind, src, nbytes)
            if dst >= cp4.WINDOW * cp4.KV_ROW_BYTES:
                # the page's scale row: 4 bytes a position
                at = (dst - cp4.WINDOW * cp4.KV_ROW_BYTES) // 4
                page_scales[at : at + nbytes // 4] = np.frombuffer(chunk, np.float32)
            else:
                assert dst % cp4.KV_ROW_BYTES == 0, (kind, src, dst)
                row = dst // cp4.KV_ROW_BYTES
                for i in range(nbytes // cp4.KV_ROW_BYTES):
                    page_bytes[row + i] = np.frombuffer(
                        chunk[i * cp4.KV_ROW_BYTES : (i + 1) * cp4.KV_ROW_BYTES], np.uint8
                    )
        # row j of the page is the staging row of the owner's column `first + j`, and its scale is that
        # column's
        for j in range(n):
            column = first + j
            row = cp4.stage_row(cp4.WINDOW + column)
            assert page_bytes[j].tolist() == image[row].tolist(), (n_real, j)
            scale_row = cp4.stage_scale_row((cp4.WINDOW + column) // cp4.WINDOW)
            at = 4 * (column % cp4.WINDOW)
            assert page_scales[j] == np.frombuffer(
                image[scale_row, at : at + 4].tobytes(), np.float32
            )[0], (n_real, j, page_scales[j])


# ------------------------------------------------------- per-slice window page publication
def _covered_window_pages(rnd):
    """Every ``(rank, sl, j)`` real 128-token page of the round: from the per-slice copies plus the
    owner's final page from ``publish_copies``."""
    per_slice = cp4.R // cp4.WINDOW
    covered = {}
    for rank in range(rnd.ranks):
        for sl in range(rnd.n_slices):
            for src, reg, dst, nbytes in cp4.window_page_copies(rnd, rank, sl):
                idx = reg - cp4.R_WIN_BASE
                assert 0 <= idx < rnd.n_slices * per_slice, (rank, sl, reg)
                assert idx // per_slice == sl, (rank, sl, reg)
                j = idx % per_slice
                assert (rank, sl, j) not in covered, ("duplicate", rank, sl, j)
                # the source is staging page 1 + j (page 0 is the seam's prior window)
                assert src == (1 + j) * (cp4.WINDOW + 1) * cp4.KV_ROW_BYTES, (rank, sl, j, src)
                assert dst == 0 and nbytes == (cp4.WINDOW + 1) * cp4.KV_ROW_BYTES
                assert src + nbytes <= cp4.WIN_STAGE_ROWS * cp4.KV_ROW_BYTES
                covered[(rank, sl, j)] = "slice"
    owner = rnd.owner
    final_j = (owner.slice_real - 1) // cp4.WINDOW
    assert (owner.rank, owner.slice, final_j) not in covered, (
        "the owner's final page is published twice",
        owner,
        final_j,
    )
    covered[(owner.rank, owner.slice, final_j)] = "tail"
    return covered


def test_every_real_window_page_is_published_exactly_once():
    """The bug behind the 16-BOS (`id 0`) collapses: `publish_copies` alone publishes ONLY the round's
    final page, leaving the previous arena page unwritten for decode step 1's 128-key window (and any
    later `window_prior` at a non-4096-aligned 256-block prefix). Per-slice copies plus the tail copy
    must cover EVERY real page of the round, disjointly, on every rank."""
    for tp in (512, 1024):
        lo = cp4.MIN_ROUND_TOKENS
        hi = 4 * tp
        # exhaustive over every admitted real length at tp=1024, and a stride + boundary set at tp=512
        lengths = range(lo, hi + 1) if tp == 1024 else sorted({*range(lo, hi + 1, 7), lo, hi, hi - 1, 512, 1024})
        for n_real in lengths:
            rnd = cp4.Round(tp, 73728, n_real, 4)
            covered = _covered_window_pages(rnd)
            expected = {
                (rank, sl, j)
                for rank in range(4)
                for sl in range(rnd.n_slices)
                for j in range(cp4.R // cp4.WINDOW)
                if j * cp4.WINDOW < rnd.slice_real(rank, sl)
            }
            assert set(covered) == expected, (tp, n_real, set(covered) ^ expected)
            assert sum(v == "tail" for v in covered.values()) == 1


def test_the_per_slice_window_copies_read_the_slices_own_staging_pages():
    """`win_lin` is ONE five-page buffer reused by every slice on the rank: by `combine` only the LAST
    slice's keys are still there, so each slice's earlier pages must be copied right after ITS attention.
    A padded round (n_real = 3866, as in `00b5`) has 8 full pages on ranks 0..2 and 6 full + 1 partial
    on rank 3; the final partial page (26 rows) stays with `publish_copies`."""
    rnd = cp4.Round(1024, 73728, 3866, 4)
    assert (rnd.owner.rank, rnd.owner.slice, rnd.owner.slice_real) == (3, 1, 282)
    for rank in (0, 1, 2):
        for sl in (0, 1):
            copies = cp4.window_page_copies(rnd, rank, sl)
            assert [c[1] - cp4.R_WIN_BASE for c in copies] == [sl * 4 + j for j in range(4)]
            assert [c[0] // cp4.KV_ROW_BYTES for c in copies] == [(1 + j) * 129 for j in range(4)]
    # rank 3 slice 0 is full (4 pages); rank 3 slice 1 is the owner's slice (282 rows -> 2 full pages)
    assert len(cp4.window_page_copies(rnd, 3, 0)) == 4
    owner_copies = cp4.window_page_copies(rnd, 3, 1)
    assert [c[1] - cp4.R_WIN_BASE for c in owner_copies] == [4, 5]
    # slices past the real end publish nothing
    empty = cp4.Round(1024, 73728, 3584, 4)  # ends at rank 3 slice 6; rank 3 slice 7 has 0 real rows
    assert empty.owner == cp4.Owner(rank=3, local=511, slice=0, slice_real=512)
    assert cp4.window_page_copies(empty, 3, 1) == []
    # tp=512 has ONE slice per rank (4 registers used, not 8)
    short = cp4.Round(512, 12288, 2048, 4)
    assert len(cp4.window_page_copies(short, 0, 0)) == 4
    assert [c[1] - cp4.R_WIN_BASE for c in cp4.window_page_copies(short, 3, 0)] == [0, 1, 2]


def test_the_window_page_registers_bind_every_real_page_of_the_rank():
    """Drive the REAL `_cp4_bind_window_page` with a NON-uniform slab/slot table: each register
    `R_WIN_BASE + sl*4 + j` must resolve to the block holding `start_pos + rank*tp + sl*512 + j*128`,
    and `round_registers` must refuse a layout where the window registers would collide."""
    from types import MethodType

    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as R

    start, width = 570, 40  # logical blocks 570..609 (covers start_pos 73728 = block 576 .. block 606)
    slabs = np.arange(10, 10 + width, dtype=np.uint32) % 3 + 1
    slots = (np.arange(width, dtype=np.uint32) * 7) % 13
    group = SimpleNamespace(
        block_indptr=np.array([0, width], np.uint32),
        block_slab_ids=slabs,
        block_slotnums=slots,
        block_table_start_indices=np.array([start], np.uint32),
    )
    geo = SimpleNamespace(
        slab_rows=5248,
        window_block_rows=5248,
        history_block_rows=1024,
        owners=(2, 8, 14, 20),
        ratios=(2, 2, 2, 1),
        pending_owners=(2, 8, 14),
        state_row=lambda block_id, owner, pos: (int(block_id) * 3 + owner) * 16 + int(pos) // 2 % 16,
    )
    hist_width = 320
    hist_group = SimpleNamespace(
        block_indptr=np.array([0, hist_width], np.uint32),
        block_slab_ids=np.ones(hist_width, np.uint32),
        block_slotnums=np.arange(hist_width, dtype=np.uint32),
        block_table_start_indices=np.array([0], np.uint32),
    )
    rnd = cp4.Round(1024, 73728, 3866, 4)
    for rank in range(4):
        model = SimpleNamespace(
            cp4=cp4.Cp4(tp=1024, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG)),
            _layer_rows=[129 * i for i in range(40)],
            geo=geo,
        )
        R._cp4_bind_window_page(
            SimpleNamespace(model=model, geometry=geo, rank=rank),
            rnd,
            SimpleNamespace(cache_groups=(group, hist_group)),
        )
        regs = cp4.round_registers(model, rnd, rank, (0, 0))
        assert len(regs) == cp4.CP4_REGISTERS
        for sl in range(rnd.n_slices):
            for j in range(4):
                idx = sl * 4 + j
                reg = regs[cp4.R_WIN_BASE + idx]
                if j * 128 < rnd.slice_real(rank, sl):
                    pos = rnd.start_pos + rank * rnd.tp + sl * 512 + j * 128
                    off = pos // 128 - start
                    expected = int(slabs[off]) * geo.slab_rows + int(slots[off]) * geo.window_block_rows
                    assert reg == expected, (rank, sl, j, reg, expected)
                else:
                    assert reg == 0, (rank, sl, j, reg)

    # a hypothetical wider round (tp=2048 -> 4 slices = 16 pages) must refuse rather than truncate registers
    wide = cp4.Round(2048, 73728, 8192, 4)
    wide_model = SimpleNamespace(
        cp4=cp4.Cp4(
            tp=2048,
            arena=0,
            layers=40,
            bytes=0,
            bindings=cp4.layer_layout(CFG),
            win_pub_row=1,
            win_page_rows=(1,) * 16,
        ),
        geo=geo,
    )
    with pytest.raises(cp4.Cp4GeometryError, match="window pages need 16 registers"):
        cp4.round_registers(wide_model, wide, 0, (0, 0))

    # the warmed program (placeholder binding) emits the SAME win_publish lists as a bound round
    m = _prog_model()
    m.cp4.win_page_row = MethodType(cp4.Cp4.win_page_row, m.cp4)
    m.cp4.layer_rows = tuple(129 * i for i in range(m.n_layers))
    m.cp4.hist_block_rows = lambda block: 0
    m.cp4.win_prior_row = 5000
    m.cp4.win_pub_row = 0
    m.cp4.win_page_rows = ()
    warm = m._cp4_program(rnd)
    m.cp4.win_page_rows = tuple(1000 + i for i in range(8))
    bound = m._cp4_program(rnd)
    assert warm["win_publish"] == bound["win_publish"]
    for sl in (0, 1):
        assert bound["win_publish"][(0, sl)] == cp4.window_page_copies(rnd, 0, sl)
    m.cp4.win_page_rows = None
    unbound = m._cp4_program(rnd)
    assert unbound["win_publish"][(0, 0)] == []


def _rows_arm_shapes(ix_slab_cols: int):
    """A stand-in with the two shape-only methods `rows_arm_graphs`' guard calls, bound as the model's are."""

    class Fake:
        def __init__(self) -> None:
            self.ix_slab_cols = ix_slab_cols

    Fake.ix_cols = __import__(
        "resin_models_gaudi.deepseek_v41.model", fromlist=["x"]
    ).DeepSeekV41Gaudi.ix_cols
    Fake.ix_arm_slots = __import__(
        "resin_models_gaudi.deepseek_v41.model", fromlist=["x"]
    ).DeepSeekV41Gaudi.ix_arm_slots
    return Fake()


def test_the_rounds_index_score_covers_every_column_of_its_chunk():
    """The rows arm's score launch covers `ix_arm_slots(shape) * query_block` columns, and that must be the
    chunk's `ix_cols` -- no more, no less.

    `query_block` is ONE SLOT's column count, not a tile width: `ds_ix_qacc.c` documents its index space as
    `[C / 1024, Q / 8, S]` and its accumulator reads `sq[h + NH*t]` for `t < Q`, writing each score at the
    token's ABSOLUTE column `qtok0 + t` (the slot record's lane 5). So the family scores `S * Q` columns of
    its `T`, and `row_ops` binds `S = ix_cols // qb` slot records the gslot built at `Shape.qb`-wide blocks.

    The round passed the WINDOW STAGING's 64-column slot width (`R // WIN_STAGE_SLOTS`), so at a 40k context
    (cols = 512, S = 4) it scored 4 x 64 = 256 of its 512 columns, and at 512k (cols = 128, S = 1) 64 of 128.
    `ix_tile_place` copies the CHUNK's `cols` columns into the slab whatever they hold, so the unscored half
    of every block reached the top-512 selection as unwritten memory: half of every compressed layer's columns
    listed the wrong keys -- the measured L2 `|p_attn|` 37.8609 against the ordinary arm's 32.4680.

    Every admitted geometry is checked, because the chunk width depends on `kmax` (128 columns at 512k, the
    whole slice at a short context) and only one of them was ever looked at.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    s = M.Shape(cp4.R, True)
    assert s.qb == cp4.QUERY_BLOCK == 128
    assert M.rows_arm_query_block(s) == s.qb
    for kmax in (8192, 40960, 131072, 262144, 528384):
        fake = _rows_arm_shapes(M.ix_slab_cols_for(kmax))
        cols, slots = fake.ix_cols(s), fake.ix_arm_slots(s)
        assert slots * M.rows_arm_query_block(s) == cols, (kmax, cols, slots)
        # and the ordinary path's own shapes keep the identity, so the guard below cannot fire there
        for T in M.PREFILL_BUCKETS:
            step = M.Shape(T, True)
            assert (
                fake.ix_arm_slots(step) * M.rows_arm_query_block(step) == fake.ix_cols(step)
            ), (kmax, T)


def test_the_score_family_refuses_a_query_block_that_leaves_columns_unscored():
    """`rows_arm_graphs` builds `S` slots of `Q` columns into a slab `cols` wide: a `Q` that does not cover it
    must be a build-time refusal, not half a listing.

    RED on the unfixed tree two ways: `rows_arm_query_block` does not exist, and a 64-column query block built
    a family that scored half of every block.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    s = M.Shape(cp4.R, True)
    fake = _rows_arm_shapes(M.ix_slab_cols_for(40960))
    with pytest.raises(ValueError, match="query block"):
        M.DeepSeekV41Gaudi.rows_arm_graphs(
            fake, None, None, s, 2, 16, cp4.R // cp4.WIN_STAGE_SLOTS
        )
    # the step's own block passes the guard and the build proceeds into the graph builders, which need a card:
    # the failure is no longer the guard's
    with pytest.raises(Exception) as caught:
        M.DeepSeekV41Gaudi.rows_arm_graphs(fake, None, None, s, 2, 16, M.rows_arm_query_block(s))
    assert not isinstance(caught.value, ValueError) or "query block" not in str(caught.value)


def test_the_banded_index_tables_hold_every_slice_at_every_cp4_tp():
    """`ix_list`/`ix_lslots`/`ix_thr`/`ix_thr2` are banded PER SLICE by `_ix_ops`'s `io()`, so their width
    must be the round's `nsl * R` columns when that is wider than the step's `TMAX`.

    Slice `sl` of a round writes `ix_list` at `io['ix_list'] + 4*INDEX_TOP*R*sl` and the threshold at
    `+ 4*64*R*sl`. Sized from `TMAX` alone, a 4,096-token width (8 slices) needs 8 MB of a 4 MB listing
    and 1 MB of a 512 KB threshold -- a refusal by name at launch (`_cp4_check_binds`), not corruption, but
    `TP_CHOICES` advertises that width. `TP=2048` fits exactly; `TP=1024` has 2x headroom.

    The ordinary step must be untouched: `max(TMAX, nsl*R) == TMAX` for every `cp4_tp <= TMAX`, so no
    ordinary binding moves.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    base = M.ix_band_bytes(M.TMAX, None)
    # the ordinary sizes, byte for byte: the tables only ever bind a whole step's worth of columns
    assert base == {
        "ix_list": 4 * M.L.INDEX_TOP * M.TMAX,
        "ix_lslots": 4 * 8 * M.TMAX,
        "ix_thr": 4 * 64 * M.TMAX,
        "ix_thr2": 4 * 64 * M.TMAX,
    }
    for tp in M.C4.TP_CHOICES:
        nsl = tp // M.C4.R
        band = M.ix_band_bytes(M.TMAX, tp)
        # the LAST slice's band ends inside each table
        assert 4 * M.L.INDEX_TOP * M.C4.R * nsl <= band["ix_list"], tp
        assert 4 * 8 * M.C4.R * nsl <= band["ix_lslots"], tp
        assert 4 * 64 * M.C4.R * nsl <= band["ix_thr"], tp
        assert 4 * 64 * M.C4.R * nsl <= band["ix_thr2"], tp
        # and no ordinary step's binding moved
        for T in M.PREFILL_BUCKETS:
            assert band["ix_list"] >= 4 * M.L.INDEX_TOP * T, (tp, T)
    # the arithmetic that made TP=4096 a 2x overrun on the TMAX-only sizing (the bug this pins)
    assert 4 * M.L.INDEX_TOP * M.C4.R * (4096 // M.C4.R) == 2 * 4 * M.L.INDEX_TOP * M.TMAX
    assert M.ix_band_bytes(M.TMAX, 4096)["ix_list"] > 4 * M.L.INDEX_TOP * M.TMAX
    assert M.ix_band_bytes(M.TMAX, 2048)["ix_list"] == 4 * M.L.INDEX_TOP * M.TMAX


def test_an_engram_layers_ffn_reads_the_post_engram_stream_not_the_pre_gate_residual():
    """An Engram layer's attention is `residual=False`: it READS `X_eg` (`x2`) and writes no `X_out`, so `x1`
    keeps the Engram graph's pre-gate residual. The ffn sub-layer must therefore read `x2` there -- the
    ordinary path's own rule, where an Engram layer sets `cur = 2` and the ffn reads `x[2]`.

    The round read `x1` on every layer, so at L1 and L14 the ffn's input was the residual BEFORE the Engram's
    gate: the gated contribution never reached it and the residual grew at roughly half the ordinary arm's
    rate. Measured at 4k, rank 0, token 1023: L1's residual increment 2.227 against the ordinary's 4.883,
    L2's `|p_attn|` 37.5237 against 32.4680. The partials stayed within 0.3-5 % because the collapse's
    RMSNorm makes them insensitive to the residual's magnitude -- the residuals were 0.72-0.80 x while the
    partials were ~1.00 x, from the first Engram layer on, with L0 (identity coefficients, no Engram) exact.
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as M

    eng = tuple(CFG.engram_layer_ids)
    assert eng == (1, 14)
    for layer in eng:
        assert M.cp4_route_input(layer, eng) == "x2", layer
    for layer in (0, 2, 13, 20, 39):
        assert M.cp4_route_input(layer, eng) == "x1", layer
    # with no Engram layers at all every layer reads the attention's residual
    assert M.cp4_route_input(1, ()) == "x1"
    # the rule must be what the program actually binds: the ROUTE op's own binding dict (found by its first
    # output) must call the helper and must not carry a literal x1
    src = inspect.getsource(M.DeepSeekV41Gaudi._cp4_program_template)
    at = src.index('"cp4_xq": sl("cp4_xq"')
    seg = src[at : at + 900]
    assert "sl(cp4_route_input(layer, self.engram_layers)" in seg, seg[:400]
    assert '"X": sl("x1"' not in seg, seg[:400]


def test_an_odd_real_round_takes_the_round_not_the_ordinary_path():
    """An ODD `n_real` must take the ROUND. It used to delegate; that is now gone, and this pins it.

    The ratio-2 compressor pairs consecutive positions, so a round whose last real position is EVEN leaves a
    pending token that the next decode at the odd position completes from the saved even position's KV and
    score. A round is `4 * Tp` tokens with `n_real` real, so an odd `n_real` (a PADDED round; the global tail
    owner is rank 3 alone) needs that pending row saved AND carried to the other ranks. Both now happen:
    `_cp4_upload_step_tables` names the owner's row in `cmp_rows`, and the program emits
    `broadcast:compressor_state`. See `test_ds41_cp4_pending_state.py` for those pins.

    This test is what stops the delegation from being reintroduced as a "safe" fallback. It was correct and
    slow, and it was ALSO what kept the mechanism unexecuted -- three comments in the package disagreed about
    whether a broadcast was needed, impossible or harmful, and none had ever been tested because nothing ever
    ran the path.
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import runner as _r

    src = inspect.getsource(_r.DeepSeekV41GaudiRunner._forward_cp4)
    assert "rnd.n_real % 2" not in src, (
        "the odd-real-row delegation is back; it hides the pending-state mechanism from every test"
    )
    assert "TODO(the pending-state fix)" not in src, "the removed fallback is still named as pending"
    # the round must still be reachable for an odd row: the delegation was the only thing that stopped it
    assert "self._cp4_bind_window_page(rnd, plan)" in src, "the round no longer binds its window page"
    # and the parity rule itself: `L` tokens occupy 0..L-1, so an odd `L` ends on an even position
    for length in (4095, 4097, 1023):
        assert length % 2 == 1 and (length - 1) % 2 == 0
    for length in (4096, 2048):
        assert length % 2 == 0 and (length - 1) % 2 == 1


def test_an_engram_kv_source_collapses_the_post_engram_stream_in_its_compressor():
    """`cp4/cmp` must collapse the SAME X the attention does: `x2` on an Engram layer, `x0` otherwise.

    L14 is the one layer that is both an Engram layer (`engram_layer_ids`) and a KV source
    (`kv_source_layers`), so it was the one layer whose compressor wrote the pool's compressed latents and
    index keys from the PRE-Engram residual while its attention read the post-Engram stream. Every layer that
    reads owner 14 (L14..L19) then gathered keys that do not belong to the hidden state they were computed
    from. The ordinary path cannot make this mistake -- `attention_pre_graph` collapses X once and the
    compressor consumes that `h32`, with `residual=False` making X the `x2` input on an Engram layer -- and
    `attn_in` already carried the rule; the compressor did not.

    Pinned by the RULE (`cp4_route_input`, the same one the ffn sub-layer uses) and by a source scan of the
    compressor's binding, so a literal `"X": sl("x0"` in it is the regression.
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as M

    eng = tuple(CFG.engram_layer_ids)
    kv = tuple(CFG.kv_source_layers)
    assert set(eng) & set(kv) == {14}, "the finding is about the layer that is both"
    # the sub-layer's INPUT residual: x2 on an Engram layer, x0 otherwise -- NOT `cp4_route_input`, which is the
    # FFN's input (the attention's OUTPUT, x1, on a plain layer)
    assert M.cp4_attention_input(14, eng) == "x2", "an Engram layer collapses the post-Engram stream"
    assert M.cp4_attention_input(2, eng) == "x0", "a plain KV source collapses the residual"
    assert M.cp4_route_input(2, eng) == "x1", "and the ffn reads the attention's output, a different buffer"

    # BOTH bindings use the one helper, so they cannot drift apart again
    src = inspect.getsource(M.DeepSeekV41Gaudi._cp4_program_template)
    at = src.index('self.r["cp4/cmp", R, ratio]')
    seg = src[at : at + 1200]
    assert "cp4_attention_input(layer, self.engram_layers)" in seg, seg[:400]
    assert '"X": sl("x0"' not in seg, seg[:400]
    assert (
        src.count("cp4_attention_input(layer, self.engram_layers)") >= 2
    ), "attn_in too"


def test_the_rounds_index_tables_are_written_whole_for_a_partial_slice():
    """The `blk` property on the CP4 side: every block `ds_ix_gslot` reads must hold THIS round's record.

    `ds_ix_gslot` bakes `nblk = Shape.blocks` into its recipe and reads `blk[0,b]`/`blk[1,b]` for EVERY
    `b < nblk`, deriving each slot's `len` from that record's `seen` -- the same reader that made a partial
    write a history-dependent residue on the ordinary path (`27e9829`). A round's last slice is partial
    whenever `n_real` does not fill it, so this pins the two halves of the contract on that case:

    * the blocks the slice covers hold their own (first position, entries seen);
    * the blocks it does NOT cover hold the PADDING record -- `np.zeros`, so `q = 0, seen = 0` -- which is
      what makes the kernel emit its own "no keys" slot rather than the previous round's positions;
    * and `ix_vis` / `ix_visb` / `cmp_blocks` cover every column of every slice, with the padding columns
      reading zero entries and no pages rather than a stale count.
    """
    # 1280 real tokens over 4 slices of 512: slices 0 and 1 are full, slice 2 has 256, slice 3 has none
    rnd = round_of(n_real=1280)
    qb = cp4.QUERY_BLOCK
    t = cp4.index_tables(rnd, 0, heads=64, qb=qb, pages=8, kmax=8192, pair_rows=97)
    blocks = cp4.R // qb  # what `Shape(R, prefill=True).blocks` is, and what the recipe bakes
    assert blocks == 4
    for ratio in (1, 2):
        blk = t[f"blk{ratio}"]
        assert len(blk) == 2 * cp4.R * rnd.n_slices
        for sl in range(rnd.n_slices):
            pos0 = rnd.my_start(0) + sl * cp4.R
            real = min(max(0, rnd.n_real - sl * cp4.R), cp4.R)
            covered = -(-real // qb)
            band = blk[2 * cp4.R * sl : 2 * cp4.R * (sl + 1)]
            for b in range(covered):
                q = pos0 + b * qb
                seen = min((q + qb) // ratio, (pos0 + real) // ratio)
                assert band[2 * b : 2 * b + 2].tolist() == [q, seen], (ratio, sl, b)
            for b in range(covered, blocks):
                assert band[2 * b : 2 * b + 2].tolist() == [0, 0], (
                    f"ratio {ratio} slice {sl} block {b}: a block this slice does not cover must hold the "
                    "padding record (q = 0, seen = 0); anything else is the previous round's position, and "
                    "ds_ix_gslot reads every block"
                )
            # and nothing past the shape's own blocks is claimed
            assert not band[2 * blocks :].any(), (ratio, sl)
        # the per-column tables cover every column of every slice
        vis = t[f"ix_vis{ratio}"]
        visb = t[f"ix_visb{ratio}"]
        pages = t[f"cmp_blocks{ratio}"]
        assert len(vis) == cp4.R * rnd.n_slices and len(visb) == len(vis)
        assert len(pages) == cp4.R * 8 * rnd.n_slices
        for sl in range(rnd.n_slices):
            real = min(max(0, rnd.n_real - sl * cp4.R), cp4.R)
            band = vis[cp4.R * sl : cp4.R * (sl + 1)]
            # a padding column sees nothing: the count is 0 and every page is -1, not a stale count
            assert not band[real:].any(), (ratio, sl)
            pband = pages[cp4.R * 8 * sl : cp4.R * 8 * (sl + 1)]
            assert (pband[real * 8 :] == -1).all(), (ratio, sl)


def test_the_moe_combine_kernels_route_bound_covers_the_configured_routes():
    """`ds_xcomb.c` collects at most 8 routes a token (`rows[8]`, `for (int k = 0; k < R && k < 8; k++)`).

    A model with more than 8 would silently combine the first 8 and drop the rest -- no error, a sum that is
    merely wrong by an omitted expert. Unlike the kernel's other host-guaranteed bounds (`e < 128`,
    `bm[k,t] < S`), this one becomes live from a CONFIG change that touches no code, so it is the one that
    belongs in a test rather than in a comment: whoever trips it is not reading this kernel.

    THE COUNT COMES FROM THE LOADER'S OWN PATH, not from a literal here. This test used to compare the kernel
    against a hand-maintained `SimpleNamespace`, so a checkpoint routing 9 experts passed while the kernel
    dropped the ninth -- the exact hazard the test names. It now builds the config with
    `DeepSeekV41Config.from_hugging_face`, the call `runner.py` makes on every load, so the two cannot diverge.

    That makes the pair: `validate()` refuses a >8-route checkpoint at construction, and this reads the kernel's
    own bound -- the guard catches the checkpoint, the test catches the kernel. `all(...)` over EVERY `R`-bounded
    loop rather than the first: a second loop with a smaller bound would be just as wrong, and `len(...) == 1`
    would fire falsely on a legitimate second one.
    """
    import json
    import os
    import re
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[1]
        / "models/gaudi/resin_models_gaudi/kernels/ds_xcomb.c"
    ).read_text()
    bounds = re.findall(r"for \(int k = 0; k < R && k < (\d+);", src)
    assert bounds, "ds_xcomb.c no longer states its route bound in the form this test reads"
    assert all(int(b) == 8 for b in bounds), (
        f"ds_xcomb.c states different route bounds {bounds}: every R-bounded loop must collect the same "
        "number, or one of them drops routes the other keeps"
    )

    path = Path(os.environ.get("DS41_CHECKPOINT", "")) / "config.json"
    if not path.is_file():
        pytest.skip(
            "DS41_CHECKPOINT is not set: the kernel's bound was checked above, the checkpoint's route count "
            "was not. A >8-route checkpoint is refused by DeepSeekV41Config.validate, and this comparison is "
            "the second opinion on the kernel"
        )
    from resin.models.deepseek_v41 import DeepSeekV41Config

    cfg = DeepSeekV41Config.from_hugging_face(json.loads(path.read_text()))
    assert cfg.num_experts_per_token <= int(bounds[0]), (
        f"the model routes {cfg.num_experts_per_token} experts a token and ds_xcomb.c collects at most "
        f"{bounds[0]}: the combine would silently drop the rest"
    )


def test_a_checkpoint_that_routes_more_experts_than_the_kernel_collects_is_REFUSED():
    """THE OTHER HALF OF THE PAIR ABOVE, and the only half that catches a checkpoint.

    The kernel test reads a file in this tree, so it only moves when someone edits the kernel. A checkpoint
    with 9 routes arrives as DATA and touches no code -- `ds_xcomb.c` would combine the first 8 and silently
    drop the ninth, with no error and a sum short one expert. So the refusal has to live where the checkpoint
    is read: `from_hugging_face` ends with `validate()`, and `runner.py` builds every load's config through it.

    Built the way the loader builds it, so this test cannot diverge from the guard it is checking.
    """
    import json
    import os
    from pathlib import Path

    from resin.models.deepseek_v41 import DeepSeekV41Config

    path = Path(os.environ.get("DS41_CHECKPOINT", "")) / "config.json"
    if not path.is_file():
        pytest.skip("DS41_CHECKPOINT is not set, so there is no real checkpoint config to perturb")
    values = json.loads(path.read_text())
    # the checkpoint's JSON key is `num_experts_per_tok`; `from_hugging_face` renames it to
    # `num_experts_per_token` (`config.py`'s `renamed`), and a test that writes the wrong key would add a field
    # nobody reads and perturb nothing -- which is how the first version of this test "passed".
    assert values["text_config"]["num_experts_per_tok"] == 6, (
        "the checkpoint's route count moved: this test perturbs it, so it must know what it is perturbing"
    )
    # the checkpoint's own config is accepted
    DeepSeekV41Config.from_hugging_face(values).validate()

    # ONE MORE ROUTE THAN THE KERNEL COLLECTS, and nothing else changed
    values["text_config"]["num_experts_per_tok"] = 9
    with pytest.raises(ValueError, match="at most 8 experts a token"):
        DeepSeekV41Config.from_hugging_face(values)

    # AND THE BOUND IS EXACTLY 8, not "less than 8": 8 routes are all stored (k runs 0..7)
    values["text_config"]["num_experts_per_tok"] = 8
    DeepSeekV41Config.from_hugging_face(values).validate()


# ------------------------------------------------------------------ the round's host half: skip and overlap
def _cp4_round_stub(
    sampled,
    *,
    sections=("embed", "layer 0 seam", "head"),
    start=cp4.CP4_MIN_TOKENS,
    length=None,
    round_tps=None,
):
    """A runner whose `_forward_cp4` reaches its `ForwardOutput` with NO device and NO recipe.

    Stubbed: everything that touches the card (the program cache, the table uploads, the native pass, the sampler
    and the token record). NOT stubbed: the two decisions these tests are about -- which sections the round
    submits and whether the sampler runs -- because those are what the code under test decides.

    The row is one full round at ``start``: its prompt end is above ``CP4_MIN_TOKENS``, so it is a round and
    not selection. ``length`` is the row's length (default: the 4,096-token round) and ``round_tps`` the
    model's round geometries (absent: the stub's single ``cp4_tp``, which is what a single-geometry process
    looks like to `C4.round_tps`).
    """
    from resin import BatchPhase
    from resin_models_gaudi.deepseek_v41 import runner as R

    n = cp4.row_tokens(1024) if length is None else int(length)
    tokens = [(i * 7 + 3) % 1000 for i in range(n)]
    seen = SimpleNamespace(pass_sections=[], samples=0, pin_order=[], context=[])

    names = list(sections)

    class Program:
        sections = names

    class Executor:
        def cp4_pass(self, program, upload, secs, name, registers):
            seen.pass_sections.append(list(secs))

        def cp4_sample(self, params, rows):
            seen.samples += 1
            return [123] * rows, [0.0] * rows, [-1] * (8 * rows), [0.0] * (8 * rows)

    runner = object.__new__(R.DeepSeekV41GaudiRunner)
    runner.rank = 0
    runner.cp4_rounds = 0
    runner.executor = Executor()
    runner.geometry = SimpleNamespace(window_block_id=lambda slab, slot: 100 * slab + slot)
    runner.model = SimpleNamespace(cp4_tp=1024, nranks=4, d=SimpleNamespace(vocab=1000))
    if round_tps is not None:
        runner.model.cp4_round_tps = tuple(round_tps)

    def before(sequence, start_pos, first, ids):
        seen.context.append(("before", start_pos))

    def record_seen(sequence, start_pos, row_tokens):
        seen.context.append(("seen", start_pos, len(row_tokens)))

    runner._context = SimpleNamespace(before=before, seen=record_seen)
    runner._cp4_bind_window_page = lambda rnd, plan: None
    runner._cp4_programs = lambda rnd: (Program(), object(), [0] * 8)
    # the pool seed (B1) touches the card (a copy_multi program over the arena and comp_pool): stubbed like
    # every other card call here, and pinned by its own test
    runner._cp4_seed_pool = lambda rnd, plan, upload, registers: None
    runner._cp4_pin_begin = lambda: seen.pin_order.append("begin") or 0
    runner._cp4_pin_end = lambda k: seen.pin_order.append("end")
    runner._cp4_upload_step_tables = lambda rnd, plan, pin: seen.pin_order.append("step")
    runner._cp4_upload_tables = lambda rnd, upload, pin: seen.pin_order.append("tables")
    group = SimpleNamespace(
        block_indptr=[0, 2],
        block_slab_ids=[3, 4],
        block_slotnums=[5, 6],
        block_table_start_indices=[0],
    )
    params = SimpleNamespace(
        temperature=0.0, top_p=1.0, top_k=None, top_logprobs=0, logprobs=False, seed=1
    )
    plan = SimpleNamespace(
        phase=BatchPhase.PREFILL,
        sequence_ids=[7],
        context_lengths=[start],
        token_indptr=[0, n],
        token_ids=tokens,
        sampling_mask=[sampled],
        sampling_params=[params],
        cache_groups=[group],
        needs_logprobs=False,
    )
    return runner, plan, seen, tokens


def test_an_unsampled_round_skips_the_head_section_and_the_sampler():
    """AN INTERMEDIATE PREFILL CHUNK SAMPLES NOTHING, so it runs no head and no sampler.

    The Engine sets `sampling_mask` only for a row whose prompt ends at this step (`planning.rs`), discards the
    token of every other row (`engine.rs::prepare_progress`), and requires only a non-empty one-token row
    (`validate_runner_output`). The round used to run the whole head section -- the owner column's gather, the
    three broadcasts, `cp4/head`'s 331 MB weight read and the vocabulary all-gather -- and then the sampler,
    whose `wait_stage` DRAINS the stream, for a token nothing reads. On a 128-round 512k prompt that is 127
    heads and 127 drains.

    What is pinned: the section list the round submits omits `head` (and only `head`), the sampler is not
    called, and the row still comes back with one token per row -- the row's own last prompt token, which is a
    real vocabulary token -- with no logprobs. The record still happens: a skipped sample is not a skipped round.
    """
    from resin_models_gaudi.deepseek_v41 import runner as R

    runner, plan, seen, tokens = _cp4_round_stub(sampled=False)
    out = R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    assert seen.samples == 0, "the sampler ran for a round with no sampled row"
    # every section but `head`, in the program's order
    assert seen.pass_sections == [[0, 1]], seen.pass_sections
    # the row's own last prompt token, not a sampled one, and NO logprobs
    assert list(out.token_ids) == [tokens[-1]], (list(out.token_ids), tokens[-1])
    assert out.logprobs is None and out.top_token_ids is None
    # the round is still recorded, so the next step's Engram hash and the window tails see its tokens
    assert [c[0] for c in seen.context] == ["before", "seen"], seen.context
    assert seen.context[1][2] == len(tokens)
    # and the host tables were staged before the pass and closed after them
    assert seen.pin_order == ["begin", "step", "tables", "end"], seen.pin_order


def test_a_sampled_round_still_runs_the_whole_program_and_the_sampler():
    """THE CONTROL: the last chunk of a prompt samples, so it runs every section (the head included) and the
    sampler. Without this, a change that skipped the head ALWAYS would pass the test above."""
    from resin_models_gaudi.deepseek_v41 import runner as R

    runner, plan, seen, _ = _cp4_round_stub(sampled=True)
    out = R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    assert seen.samples == 1, "the sampled round did not run the sampler"
    assert seen.pass_sections == [[0, 1, 2]], "the sampled round dropped a section"
    assert list(out.token_ids) == [123], "the sampled token was not returned"


def test_a_round_refuses_prompt_logprobs_before_any_device_work():
    """THE CP4 ROUND CANNOT SCORE THE PROMPT: its head runs on the owner's sampled column alone, so
    the per-position logits `prompt_logprobs` needs are never computed. Until this guard the plan's
    request reached the engine unremarked, the round ran, the engine found no scores and QUARANTINED
    itself -- which the distributed HTTP actor treats as fatal, so every worker exited over one
    request. The runner is the second refusal (the HTTP layer's `supports_prompt_logprobs` is the
    first): it raises BEFORE the round's tables are staged or a program is looked up.

    IT MUST REFUSE BY ROW, and this pins that: a bare exception is FATAL on a distributed step (the
    actor turns any exception into a failure string, the gate sees no unanimous refusal, every worker
    exits), so the refusal carries `_resin_failed_rows` and no `_resin_post_accept` -- the one shape
    the transport contains. The first version raised a plain `ValueError`, which would have taken
    the server down exactly as the quarantine did, one layer up. A CP4 plan is one row, so the
    refusal names that row."""
    from resin_models_gaudi.deepseek_v41 import runner as R

    runner, plan, seen, _ = _cp4_round_stub(sampled=True)
    # the plan exposes `needs_prompt_logprobs` as a pyo3 GETTER: a bool attribute, not a method.
    # (The first guard called it, and the `TypeError` took the worker down -- the very failure
    # this guard exists to prevent, reproduced one layer up.)
    plan.needs_prompt_logprobs = True
    with pytest.raises(ValueError, match="prompt_logprobs") as refused:
        R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    # the contained shape: the rows named, and not post-accept (no state changed)
    assert getattr(refused.value, "_resin_failed_rows", None) == [0], vars(refused.value)
    assert getattr(refused.value, "_resin_post_accept", None) is False
    assert "rank 0" in str(refused.value)
    assert seen.pass_sections == [] and seen.samples == 0, "the round ran before refusing"
    assert seen.pin_order == [], "tables were staged before the refusal"
    # the control: the same plan without the request runs the round as before
    plan.needs_prompt_logprobs = False
    out = R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    assert seen.samples == 1 and list(out.token_ids) == [123]


def test_a_2048_token_prompt_takes_the_short_round_in_the_runner():
    """The runner hands `plan_route` the MODEL's round geometries (`C4.round_tps(m)`), so a 2,048-token
    prompt at start 0 is the one unpadded `tp = 512` round -- one slice, owner rank 3 column 511 -- and not a
    padded 4,096-token one."""
    from resin_models_gaudi.deepseek_v41 import runner as R

    runner, plan, seen, _tokens = _cp4_round_stub(
        sampled=True, start=0, length=2048, round_tps=(512, 1024)
    )
    rounds = []
    inner = runner._cp4_programs

    def capture(rnd):
        rounds.append(rnd)
        return inner(rnd)

    runner._cp4_programs = capture
    out = R.DeepSeekV41GaudiRunner._forward_cp4(runner, plan)
    assert len(rounds) == 1 and rounds[0] == cp4.Round(512, 0, 2048, 4), rounds
    assert rounds[0].tp == 512 and rounds[0].n_slices == 1 and not rounds[0].is_padded
    assert rounds[0].owner == cp4.Owner(3, 511, 0, 512)
    assert seen.samples == 1 and list(out.token_ids) == [123]


def test_a_round_decides_the_head_from_the_plans_own_sampling_mask():
    """Every rank must agree about the head section, because its collectives are broadcasts and an all-gather:
    a rank that skipped it would leave the other three waiting. The decision is therefore taken from the PLAN's
    `sampling_mask` -- the same array on every rank -- and not from anything rank-local."""
    import inspect

    from resin_models_gaudi.deepseek_v41 import runner as R

    src = inspect.getsource(R.DeepSeekV41GaudiRunner._forward_cp4)
    assert "sampled = [bool(v) for v in plan.sampling_mask]" in src, (
        "the head decision does not come from the plan's sampling_mask, so the ranks can disagree"
    )
    # and the skip is the head section alone: the program's own name for it
    assert 'name != "head"' in src, "the skipped section is not named `head`"
    assert "if not any_sampled:" in src and "if any_sampled:" in src


def test_the_rounds_tables_are_staged_in_pinned_memory_not_blocking_uploads():
    """THE OVERLAP'S MECHANISM: the round's tables are copied with `h2d_async` from pinned host buffers.

    A blocking `h2d` WAITS FOR THE STREAM (`rg_h2d` waits on its last chunk's event, and an event completes when
    everything ahead of it on the stream does), so while round N's kernels ran the host could not build or copy
    round N+1's tables: the ~0.3 s of host table work sat beside the ~1.08 s device half instead of behind it.
    Asynchronous copies from pinned memory are ordered on the stream, so the host queues them and moves on.

    Pinned by source, because the alternative -- a device run -- cannot tell an overlapped round from a lucky one:
    no `m.device.h2d(` may remain in the three upload methods, each must go through `_cp4_send`, and the pinned
    buffers must be DOUBLE-BUFFERED with an event a set (`_cp4_pin_begin`/`_cp4_pin_end`).
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import runner as R

    for name in (
        "_cp4_upload_step_tables",
        "_cp4_upload_tables",
        "_cp4_engram_begin",
        "_cp4_engram_finish",
    ):
        src = inspect.getsource(getattr(R.DeepSeekV41GaudiRunner, name))
        assert ".h2d(" not in src, f"{name} still makes a blocking upload"
    # the step tables and the slot tables stage through `_cp4_send`; the Engram tables are written IN PLACE
    # into their pinned buffer by the gather (`_cp4_engram_begin` -> `_cp4_pin_buffer`) and copied by
    # `_cp4_send_buffer`, so the 50 MB intermediate array and its copy are gone
    step = inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_upload_step_tables)
    assert "_cp4_send(" in step, "the step tables do not stage through `_cp4_send`"
    assert "_cp4_engram_begin(" in step and "_cp4_engram_finish(" in step
    assert step.index("_cp4_engram_begin(") < step.index("C4.index_tables("), (
        "the Engram gather must START before the index tables are built, so it overlaps their build"
    )
    assert step.index("_cp4_engram_finish(") > step.index("C4.index_tables(")
    # the gather itself lives in `_cp4_engram_start` (the begin wrapper adds the prefetch hand-off)
    eg = inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_engram_start)
    assert "_cp4_pin_buffer(" in eg and "pool.submit(" in eg, (
        "the Engram gather does not write into the pinned buffer over the pool"
    )
    # the NEXT round's gather is started before this round's pass, so it runs while the kernels do
    fwd = inspect.getsource(R.DeepSeekV41GaudiRunner._forward_cp4)
    assert fwd.index("_cp4_engram_prefetch(") < fwd.index('"cp4 round"'), (
        "the Engram prefetch must be started before the round's pass"
    )
    assert "_cp4_send_buffer(" in inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_engram_finish)
    send = inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_send)
    assert "_cp4_pin_buffer(" in send and "_cp4_send_buffer(" in send, (
        "`_cp4_send` does not stage in a pinned host buffer"
    )
    assert "h2d_async(" in inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_send_buffer), (
        "the copy is not the asynchronous one from pinned memory"
    )
    assert "host_buffer(" in inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_pin_buffer), (
        "the pinned buffer is not a device host_buffer"
    )
    # double buffering with an event a set: the set is waited on before it is refilled and its event recorded
    # after its last copy
    begin = inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_pin_begin)
    end = inspect.getsource(R.DeepSeekV41GaudiRunner._cp4_pin_end)
    assert ".wait(" in begin and ".record(" in end
    assert R._CP4_PIN_SETS >= 2, "one staging set cannot overlap: the next round would overwrite it"
    # and the round closes the set BEFORE the pass, so the event covers the copies and not the kernels
    src = inspect.getsource(R.DeepSeekV41GaudiRunner._forward_cp4)
    assert src.index("self._cp4_pin_end(pin)") < src.index("self.executor.cp4_pass("), (
        "the staging set's event is recorded after the pass, so it waits for the round's kernels too"
    )


# ------------------------------------------------------------------ the round program's geometry cache
def test_a_new_geometry_re_lists_the_program_instead_of_rebuilding_it():
    """THE OP LIST IS GEOMETRY-INDEPENDENT, so it is built once and re-listed per round.

    `_cp4_program` was ~500 ms of host time per distinct geometry (`_cp4_programs`'s cache key carries
    `n_real`, `start_pos == 0` and the owner), and a 20k request visits three geometries (4096, 3840, 256) and a
    200k one two. Almost none of that is the round's: every address in the op list is a fixed buffer offset or a
    `Scaled` operand over the register file. What IS the round's is the handful of fields `_cp4_geometry` fills.

    Pinned here by counting the two calls: one template build for three geometries, one re-list each. And with
    the debug capture on the template is keyed by the owner too, because the capture addresses name the owner's
    column -- the one case where the op list itself is the owner's.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    calls: list = []

    class Stub:
        _cp4_capture = False

        def _cp4_program_template(self, tp, owner=None):
            calls.append(("build", tp, owner))
            return {"tmpl": tp, "owner": owner}

        def _cp4_geometry(self, tmpl, rnd):
            calls.append(("list", rnd.n_real))
            return {"tmpl": tmpl, "rnd": rnd}

    stub = Stub()
    full = cp4.Round(1024, 0, 4096)          # owner rank 3
    padded = cp4.Round(1024, 4096, 3840)     # owner rank 3, another geometry
    short = cp4.Round(1024, 8192, 256)       # owner rank 0, a third
    p1 = M.DeepSeekV41Gaudi._cp4_program(stub, full)
    p2 = M.DeepSeekV41Gaudi._cp4_program(stub, padded)
    p3 = M.DeepSeekV41Gaudi._cp4_program(stub, short)
    assert calls == [("build", 1024, None), ("list", 4096), ("list", 3840), ("list", 256)], calls
    assert p1["tmpl"] is p2["tmpl"] is p3["tmpl"], "a new geometry rebuilt the template"
    assert p3["rnd"] is short and stub._cp4_last == (short, p3), "the round was not recorded for the dump"
    # the capture build is keyed by the owner: its addresses name the owner's column, so it is the op list's
    stub._cp4_capture = True
    calls.clear()
    M.DeepSeekV41Gaudi._cp4_program(stub, full)
    M.DeepSeekV41Gaudi._cp4_program(stub, full)
    M.DeepSeekV41Gaudi._cp4_program(stub, short)
    assert calls == [
        ("build", 1024, full.owner), ("list", 4096),
        ("list", 4096),
        ("build", 1024, short.owner), ("list", 256),
    ], calls


def test_the_template_build_takes_no_round_and_the_fill_owns_every_round_field():
    """WHICH FIELDS ARE THE ROUND'S, stated once so the two halves cannot drift: the template build must not
    read a round at all (a rebuild for a new geometry would then be unavoidable), and `_cp4_geometry` must fill
    every field that used to come from one.

    A code scan, not a comment scan: the template's prose names the round's helpers, its code may not.
    """
    import inspect

    from resin_models_gaudi.deepseek_v41 import model as M

    def code(fn):
        return "\n".join(
            ln for ln in inspect.getsource(fn).splitlines() if not ln.strip().startswith("#")
        )

    tmpl = code(M.DeepSeekV41Gaudi._cp4_program_template)
    # the ONE place the name may appear is the placeholder key itself
    reads = [
        ln
        for ln in tmpl.splitlines()
        if "rnd" in ln and '"rnd": None' not in ln
    ]
    assert not reads, (
        "the template build reads a round, so it cannot be shared across geometries:\n"
        + "\n".join(reads)
    )
    # the geometry-dependent fields, each filled from the round
    fill = code(M.DeepSeekV41Gaudi._cp4_geometry)
    for field in ("win_copy", "win_publish", "publish", "hist_publish", "seam", "head_bcast", "rnd", "dyn"):
        assert f'prog["{field}"]' in fill, f"`_cp4_geometry` does not fill `{field}`"
    # and the template leaves them as placeholders rather than half-built
    assert (
        '"win_copy": None' in tmpl
        and '"win_publish": None' in tmpl
        and '"publish": None' in tmpl
        and '"rnd": None' in tmpl
    )
    # the round's own payloads, spelled out: a window seam per round, the seam's collectives per layer, the
    # publication's copies and the head's broadcast root
    for call in ("C4.window_seam(rnd", "C4.comp_seam(rnd", "C4.publish_copies(rnd",
                 "C4.window_page_copies(rnd", "C4.history_copies(rnd", "rnd.owner.rank"):
        assert call in fill, f"`_cp4_geometry` does not take {call}"


def _prog_model():
    """A model with only the state `_cp4_program` reads, so the REAL builder and its helpers run (no device, no
    recipe). It SUBCLASSES the model, so `_op`, `_ix_ops`, `_cp4_ix_ops`, `_cp4_weights`, `score_groups` and the
    `ix_*` sizing are the model's own -- a stub that reimplemented them would test the stub."""
    from collections import defaultdict

    from resin_models_gaudi.deepseek_v41 import model as M

    class Fake(M.DeepSeekV41Gaudi):
        pass

    self = object.__new__(Fake)

    # the module's config plus the one method the program build asks it for
    kv = tuple(CFG.kv_source_layers)
    self.cfg = SimpleNamespace(
        **vars(CFG),
        kv_owner=lambda layer: max([o for o in kv if o <= layer] or [kv[0]]),
        candidate_source_layer=-1,
        engram_n_heads=8,
        vocab_size=129280,
    )
    self.n_layers = 40
    self.nranks = 4
    self.cp4_tp = 1024
    self.rank = 0
    self.engram_layers = tuple(CFG.engram_layer_ids)
    self._cp4_capture = False
    self._cp4_dyn = None
    self.pages = 520
    self.kmax = 66560
    self.kc = 4096
    self.ix_slab, self.ix_visc, self.ix_tile, self.ix_czero = (
        0x2000000, 0x3000000, 0x4000000, 0x5000000,
    )
    self.ix_bbase = 0x6000000
    self.ix_rbuf = {0: 0x7000000, 1: 0x7100000}
    self.ix_pbuf = {0: 0x7200000, 1: 0x7300000}
    self.ix_brbuf = {0: 0x7400000, 1: 0x7500000}
    self.ix_bpbuf = {0: 0x7600000, 1: 0x7700000}
    self.loff = defaultdict(lambda: 0x8000000)
    self._cp4_loff0 = 0x1A0000000
    self.d = SimpleNamespace(vocab=129280, hidden=5120)
    self.arena, self.state = 0x100000000, 0x110000000
    self.logits, self.logits_all = 0x120000000, 0x130000000
    self.table = 0x140000000
    self.tables = defaultdict(lambda: SimpleNamespace(off=defaultdict(int)))
    self.c_identity = defaultdict(lambda: 0x150000000)
    self.w = defaultdict(lambda: 0x160000000)
    self.io = defaultdict(lambda: 0x170000000)
    self.consts = defaultdict(lambda: 0x180000000)
    self.r = _RecipeDict()
    self.cp4 = SimpleNamespace(
        buf=defaultdict(int),
        buf_size=defaultdict(lambda: 1 << 30),
        bindings=SimpleNamespace(offsets=defaultdict(int, {"wo_a.groups_here": 2})),
        weight=lambda layer, name: 0x190000000 + layer,
        wo_a=lambda layer, g: 0x1A0000000 + 0x10000 * layer + 0x1000 * g,
        layer=lambda layer: 0x1B0000000 + 0x100000 * layer,
        win_page_row=lambda layer, publish=False: 1000 + layer,
        hist_block_rows=None,
        pending_block=None,
    )
    self.cp4.buf.update(
        {
            "comp_pool_bytes": 0x1000, "cp4_loff0": 0x1A0000000, "win_slots": 0x1B0000000,
            "win_lin": 0x1C0000000, "win_src": 0x1D0000000, "cp4_eg_emb": 0x1E0000000,
            "comp_pool": 0x1F0000000, "cp4_tok": 0x200000000, "cp4_meta": 0x201000000,
        }
    )  # fmt: skip
    self.geo = SimpleNamespace(
        pending_owners=(2, 8, 14, 20), owners=(2, 8, 14, 20), ratios=(2, 2, 2, 2),
        owner_pages=lambda owner: 64, owner_offset=lambda owner: 0,
    )  # fmt: skip
    self.engram = "host"
    self._cp4_eg_layers = (1, 14)
    self.ix_slab_cols = 128
    # the bounded attention stream's per-tile step-column offsets (`tile * Q`), one constant table a shape
    from resin_models_gaudi.deepseek_v41.model import Shape as _Shape

    self.attn_tile_off = {_Shape(cp4.R, True): 0x300000000}
    # distinct bases for the packed global-MoE gather's ten buffers, so its descriptor arithmetic is checked
    self.cp4.buf.update({
        "cp4_xq": 0x400000000, "cp4_xs": 0x410000000, "cp4_ids": 0x420000000, "cp4_wts": 0x430000000,
        "moe_x": 0x500000000, "moe_xs": 0x510000000, "moe_ids": 0x520000000, "moe_wts": 0x530000000,
        "moe_pack": 0x600000000, "moe_gather": 0x610000000,
    })
    self._spans = ()
    self._cp4_spans = ()
    # the per-geometry routed-MoE meta constants (`_cp4_buffers` allocates one a round geometry)
    self._cp4_moe_meta = {512: 0x1A1000000, 1024: 0x1A2000000}
    return self


class _RecipeDict(dict):
    """A recipe a key: the program build asks for ~30 families and binds no persistent tensor here."""

    def __missing__(self, key):
        value = SimpleNamespace(name=str(key), handle=len(self) + 1, persistent={},
                                slot=lambda n: 0)  # fmt: skip
        self[key] = value
        return value


def test_the_warmed_program_has_the_same_publish_and_history_copies_as_a_bound_round():
    """The program warmed at load (with placeholder `win_pub_row` / `hist_block_rows` / `layer_rows`) must be
    the program a BOUND round gets, because it is cached under the round's geometry key and reused.

    `_cp4_geometry` emits a round's publication and compressed-history scatter copies only when the binding
    is non-None (`win_page_row(publish=True)` / `hist_block_rows`). Both lists are register-relative -- the
    page row and the history block rows travel in the CP4 register file (`R_WIN_PUB`, `R_HIST_BASE + k`), so
    the LISTS do not depend on the bound values, only on whether a binding exists. The warm binds
    placeholders so the lists are present; this test pins that the lists a warmed build produces are equal to
    a bound round's, and that a None binding would have produced empty lists (the reason for the
    placeholders)."""
    from types import MethodType

    from resin_models_gaudi.deepseek_v41 import cp4 as C4

    m = _prog_model()
    # the real Cp4.win_page_row (the stub always answers): the publish list depends on win_pub_row/layer_rows
    m.cp4.win_page_row = MethodType(C4.Cp4.win_page_row, m.cp4)
    rnd = C4.Round(512, 0, 2048, 4)
    layers = tuple(129 * i for i in range(m.n_layers))
    # the WARM state: placeholders, as `_cp4_warm` sets them
    m.cp4.win_pub_row = 0
    m.cp4.hist_block_rows = lambda block: 0
    m.cp4.layer_rows = layers
    warm = m._cp4_program(rnd)
    # the BOUND state: a real round's bindings (a different publish page and a different history table)
    m.cp4.win_pub_row = 7777
    m.cp4.hist_block_rows = lambda block: 5000 + block
    bound = m._cp4_program(rnd)
    assert warm["publish"] == bound["publish"] and warm["publish"][0], "publish copies differ or empty"
    assert warm["hist_publish"] == bound["hist_publish"] and warm["hist_publish"], "hist copies differ"
    # the template is shared (one geometry, one template) and the seam collectives' names are the same
    assert warm["attn"][(0, 0)][0] is bound["attn"][(0, 0)][0]
    for layer in (2, 8, 14, 20):
        assert [n for n, _ in warm["seam"][layer]["collectives"]] == [
            n for n, _ in bound["seam"][layer]["collectives"]
        ]
    # and WITHOUT a binding the lists are empty -- which is why the warm must set the placeholders
    m.cp4.win_pub_row = None
    m.cp4.hist_block_rows = None
    unbound = m._cp4_program(rnd)
    assert unbound["publish"][0] == [] and unbound["hist_publish"] == []


def test_the_pin_inventory_matches_the_upload_paths():
    """`_cp4_pin_inventory` (what `_cp4_warm` pre-allocates in both pinned sets) must name every buffer the
    round's uploads ask `_cp4_pin_buffer` for, with the same sizes: the warm is a pre-allocation only (a
    missing entry would be allocated lazily as before), so this is the pin that keeps the warm useful.

    Drives the REAL `_cp4_upload_tables` and `_cp4_upload_step_tables` on a stub runner whose `_cp4_send` /
    `_cp4_send_buffer` / `_cp4_pin_buffer` record (name, nbytes) instead of touching a device."""
    from collections import defaultdict
    from types import SimpleNamespace

    import numpy as np

    from resin_models_gaudi.deepseek_v41 import runner as R
    from resin_models_gaudi.deepseek_v41.model import Shape

    rnd = cp4.Round(512, 0, 2048, 4)
    kmax = 4096
    pages = kmax // 128
    buf = defaultdict(int, {
        "comp_pool_bytes": 0x1000, "win_slots": 0x200000, "owner_col": 0x200100,
        "cp4_win_pages": 0x200200, "cp4_wslots": 0x200300, "cp4_tok": 0x200400,
        "cp4_cs0": 0x201000, "cp4_cs1": 0x202000, "cp4_cs0_inv": 0x203000, "cp4_cs1_inv": 0x204000,
        "cp4_cs_g1": 0x205000, "cp4_cs_g2": 0x206000, "cp4_cmp_groups": 0x207000,
        "cp4_cmp_rows": 0x208000, "cp4_meta": 0x209000,
        **{f"cp4_{n}": 0x210000 + 0x1000 * i for i, n in enumerate(
            ["ix_vis1", "ix_vis2", "ix_visb1", "ix_visb2", "ix_visc1", "ix_visc2",
             "blk1", "blk2", "cmp_blocks1", "cmp_blocks2"])},
    })
    model = SimpleNamespace(
        cfg=SimpleNamespace(num_attention_heads=64, engram_n_heads=8),
        cp4=cp4.Cp4(tp=512, arena=0, layers=40, bytes=0, bindings=cp4.layer_layout(CFG), buf=buf),
        geo=SimpleNamespace(pending_owners=(2, 8, 14, 20), state_row=lambda b, o, p: 0),
        tables={Shape(512, True): SimpleNamespace(off=defaultdict(int))},
        table=0x300000, pages=pages, kmax=kmax, rank=0,
        _cs_all=[np.zeros((kmax, 128), np.float32), np.zeros((kmax, 128), np.float32)],
        _cp4_eg_layers=(1, 14),
        _engram_hash=lambda: SimpleNamespace(multipliers=np.zeros((2, 4), np.int64)),
    )
    recorded: dict[str, int] = {}
    runner = SimpleNamespace(model=model, rank=0)

    def pin_buffer(k, name, nbytes):
        recorded[name] = max(recorded.get(name, 0), int(nbytes))
        return np.zeros(int(nbytes), np.uint8)

    def send(k, name, address, array):
        recorded[name] = max(recorded.get(name, 0), int(np.ascontiguousarray(array).nbytes))

    def send_buffer(k, name, address, nbytes):
        recorded[name] = max(recorded.get(name, 0), int(nbytes))

    runner._cp4_pin_buffer = pin_buffer
    runner._cp4_send = send
    runner._cp4_send_buffer = send_buffer
    runner._cp4_engram_begin = lambda rnd, plan, row_tokens, pin: None
    runner._cp4_engram_finish = lambda handle: None
    runner._cp4_table_address = lambda name, r: R.DeepSeekV41GaudiRunner._cp4_table_address(
        runner, name, r
    )
    plan = SimpleNamespace(
        token_indptr=[0, 2048], token_ids=list(range(2048)),
        prefill_prompt=list(range(2048)), sequence_ids=[7],
    )
    R.DeepSeekV41GaudiRunner._cp4_upload_tables(runner, rnd, None, 0)
    R.DeepSeekV41GaudiRunner._cp4_upload_step_tables(runner, rnd, plan, 0)
    inventory = R.DeepSeekV41GaudiRunner._cp4_pin_inventory(runner, rnd)
    # the engram tables are uploaded by the gather (stubbed out here): their sizes come from the hash width
    engram = {k: v for k, v in inventory.items() if k.startswith("cp4_eg_emb.")}
    assert engram == {
        "cp4_eg_emb.0.0": 4 * 256 * (4 - 1) * 8 * cp4.R,
        "cp4_eg_emb.0.1": 4 * 256 * (4 - 1) * 8 * cp4.R,
    }, engram
    assert recorded == {k: v for k, v in inventory.items() if not k.startswith("cp4_eg_emb.")}, (
        "the upload paths and `_cp4_pin_inventory` disagree:",
        {k: (recorded.get(k), inventory.get(k)) for k in set(recorded) | set(inventory)
         if recorded.get(k) != inventory.get(k)},
    )


def test_the_round_program_re_lists_its_ops_and_fills_the_rounds_fields():
    """THE REAL `_cp4_program` over three geometries: the ops are SHARED and the round's fields DIFFER.

    This is what makes the template cache safe to ship: the op list is built once (`_cp4_templates` holds one
    entry for three geometries, and the attention/route ops are the same objects) while everything that does
    depend on the round is filled per round. Each field the fill owns is asserted on a geometry where it moves:

    * `win_copy`: rank 0's slice 0 has NO copy at `start_pos` 0 (there is no previous page to read) and the
      arena's prior page afterwards; slice 1 always shifts the staging (`win_lin`); rank 1's slice 0 reads the
      window gather's receive block (`win_src`) instead;
    * the compressed seam's destination page is `start_pos / ratio / 128`;
    * the head's broadcast roots are the round's owner rank (3 for a full round, 0 for a 256-token padded one);
    * an odd round's pending record adds `broadcast:compressor_state` (rooted at the owner), and a bound history
      table adds the compressed-history scatter.
    """
    m = _prog_model()
    full = cp4.Round(1024, 0, 4096)
    padded = cp4.Round(1024, 4096, 3840)
    short = cp4.Round(1024, 8192, 256)
    p1 = m._cp4_program(full)
    p2 = m._cp4_program(padded)
    p3 = m._cp4_program(short)
    assert len(m._cp4_templates) == 1, "a new geometry built a second template"
    assert p1["attn"][(0, 0)][0] is p2["attn"][(0, 0)][0] is p3["attn"][(0, 0)][0], "the ops were rebuilt"
    assert p1["route"][(2, 0)] is p3["route"][(2, 0)]
    # win_copy: none at position 0 for rank 0's slice 0, the arena's prior page afterwards, the staging for
    # slice 1
    assert p1["win_copy"][(0, 0)] is None, "a round at position 0 has no previous page to copy"
    assert p2["win_copy"][(0, 0)].base == "win_arena"
    assert p2["win_copy"][(0, 1)].base == "win_lin"
    # the compressed seam's destination page is the round's start
    assert [p1["seam"][2]["collectives"][0][1].dst_page,
            p2["seam"][2]["collectives"][0][1].dst_page,
            p3["seam"][2]["collectives"][0][1].dst_page] == [0, 16, 32]
    # the head's broadcast roots are the owner rank
    assert [pl[3] for _, pl in p1["head_bcast"]] == [3, 3, 3]
    assert [pl[3] for _, pl in p3["head_bcast"]] == [0, 0, 0]
    # an even round with no history table bound: no pending broadcast, no scatter
    assert [n for n, _ in p1["seam"][2]["collectives"]] == ["allgather:compressed", "allgather:window"]
    assert p1["hist_publish"] == []
    # an odd round's pending record, and the history scatter when the block table is bound
    m.cp4.pending_block = 77
    m.cp4.hist_block_rows = lambda block: 5000 + block
    odd = m._cp4_program(cp4.Round(1024, 8192, 257))
    cols = odd["seam"][2]["collectives"]
    assert [n for n, _ in cols] == [
        "allgather:compressed", "broadcast:compressor_state", "allgather:window"
    ], [n for n, _ in cols]
    assert cols[1][1] == (0, 0), "the pending broadcast's (root, owner index) is not the round's"
    assert odd["hist_publish"], "a bound history table did not add the compressed-history scatter"
    assert odd["hist_publish_layer"] == 20
    # rank 1's slice 0 reads the predecessor's page out of the window gather's receive block
    m.rank = 1
    r1 = m._cp4_program(cp4.Round(1024, 4096, 4096))
    assert r1["win_copy"][(0, 0)].base == "win_src"
    assert r1["win_copy"][(0, 1)].base == "win_lin"


def test_the_program_template_is_built_at_load_and_the_first_round_re_lists_it():
    """THE 535-547 ms TEMPLATE BUILD IS PAID AT LOAD, NOT ON THE PREFILL'S CRITICAL PATH.

    `_cp4_program_template` is geometry-independent and used to be built inside the FIRST round's
    `_cp4_program`, i.e. after the prompt arrived. `_cp4_warm_template` builds it at the end of `_cp4_attach`
    and parks it in the SAME cache under the SAME key, so the first round RE-LISTS it: the op list the round
    runs is the object the load built, and no geometry builds a second template.

    ONE TEMPLATE A ROUND GEOMETRY: a 2,048-token prompt is a `tp = 512` round (`C4.ROUND_TPS`), so the load
    warms BOTH widths and neither the first 2k prompt nor the first 4k row pays for its template on the
    request's wall.
    """
    import inspect as _inspect

    from resin_models_gaudi.deepseek_v41 import model as _m

    m = _prog_model()
    built = []
    real = m._cp4_program_template

    def counting(tp, owner=None):
        built.append((tp, owner))
        return real(tp, owner)

    m._cp4_program_template = counting
    m._cp4_warm_template()
    assert built == [(512, None), (1024, None)], f"the warm build did not run once a geometry: {built}"
    assert set(m._cp4_templates) == {(512, None), (1024, None)}, "the warm build parked under a wrong key"
    tmpl = m._cp4_templates[(1024, None)]
    p1 = m._cp4_program(cp4.Round(1024, 0, 4096))
    p2 = m._cp4_program(cp4.Round(1024, 4096, 3840))
    assert built == [(512, None), (1024, None)], "a round rebuilt the template the load already built"
    assert len(m._cp4_templates) == 2
    assert p1["attn"][(0, 0)][0] is tmpl["attn"][(0, 0)][0], "the round did not run the warmed op list"
    assert p2["attn"][(0, 0)][0] is tmpl["attn"][(0, 0)][0]
    # AND THE SHORT ROUND RE-LISTS ITS OWN TEMPLATE: one slice, so one attention op a layer and one combine
    short = m._cp4_program(cp4.Round(512, 0, 2048))
    assert built == [(512, None), (1024, None)], "the short round rebuilt its template"
    assert short["attn"][(0, 0)][0] is m._cp4_templates[(512, None)]["attn"][(0, 0)][0]
    assert (0, 1) not in short["attn"], "a one-slice round built a second slice's attention"
    # and the short template's routed MoE binds the 2,048-token meta constant, not the 4,096 one
    m2 = _prog_model()
    metas = []
    real_op = m2._op

    def spy(recipe, layer, bind):
        if "cp4/routed" in str(recipe.name):
            metas.append((str(recipe.name), bind["meta"]))
        return real_op(recipe, layer, bind)

    m2._op = spy
    m2._cp4_program_template(512, None)
    assert metas and all(name.endswith("2048)") for name, _ in metas), metas[:3]
    assert {meta for _, meta in metas} == {m2._cp4_moe_meta[512]}
    assert m2._cp4_moe_meta[512] != m2._cp4_moe_meta[1024]
    m._cp4_warm_template()
    assert built == [(512, None), (1024, None)], "a second warm rebuilt the template"
    # and the warm runs at LOAD, after the buffers it reads exist: `_cp4_attach` allocates them and only then
    # warms, so no address in the template can be a stale or absent buffer
    src = _inspect.getsource(_m.DeepSeekV41Gaudi._cp4_attach)
    assert "self._cp4_warm_template()" in src, "`_cp4_attach` does not warm the template at load"
    assert src.rindex("self._cp4_buffers()") < src.rindex("self._cp4_warm_template()"), (
        "the template was warmed before the CP4 buffers it reads were allocated"
    )
    assert src.rindex("self._cp4_replicate()") < src.rindex("self._cp4_warm_template()")


def test_a_capture_build_is_not_pre_warmed():
    """The capture key is the round's OWNER, a property of the prompt: a prebuild under `None` would be paid
    for and never hit, so capture mode warms nothing and builds on its first round as it always did."""
    m = _prog_model()
    m._cp4_capture = True
    # the capture probes read `cp4.buf_size.get(name, 0)` for the load's own capture buffers; the stub's
    # `defaultdict` answers 0 to `.get`, so give it a view that reports them as allocated (the real
    # `_cp4_buffers` sizes every one of them)
    class _Big(dict):
        def get(self, name, default=0):
            return 1 << 30

    m.cp4.buf_size = _Big()
    built = []
    real = m._cp4_program_template

    def counting(tp, owner=None):
        built.append((tp, owner))
        return real(tp, owner)

    m._cp4_program_template = counting
    m._cp4_warm_template()
    assert built == [], "capture mode pre-warmed a template no round can key"
    assert getattr(m, "_cp4_templates", {}) == {}
    rnd = cp4.Round(1024, 0, 4096)
    p = m._cp4_program(rnd)
    assert built == [(1024, rnd.owner)], "the capture key is not the round's owner"
    assert list(m._cp4_templates) == [(1024, rnd.owner)]
    assert [pl[3] for _, pl in p["head_bcast"]] == [rnd.owner.rank] * 3


# ------------------------------------------------------------------ the bounded stream (route (b))
def test_the_stream_tables_name_the_staging_pages_and_each_column_s_visible_count():
    """`cp4.stream_tables` is what binds the bounded stream's window gather to a round's LINEAR STAGING.

    `rg_ds_gather_win_blk_f32` reads `win_pages[pos >> 7]` (the first latent row of the ABSOLUTE page holding
    `pos`, -1 = zeros) and `wslots[c * 8 + 4]` (column c's visible key count). The staging is WIN_STAGE_PAGES
    pages of 129 rows, page q at row 129 q, holding absolute positions [slice_start - 128 + 128 q, +127]:
    absolute page slice_start // 128 - 1 + q. Every other page is -1 (a key outside the staging reads zeros).
    """
    pages = 4032
    rnd = cp4.Round(1024, 4096, 4096, 4)          # rank 1 slice 0 starts at 4096 + 1024 = 5120
    t = cp4.stream_tables(rnd, 1, pages)
    wp = t["win_pages"]
    assert len(wp) == 2 * pages
    for sl in (0, 1):
        slice_start = 4096 + 1024 + sl * cp4.R
        page0 = slice_start // 128 - 1
        table = wp[sl * pages : (sl + 1) * pages]
        assert [table[page0 + q] for q in range(cp4.WIN_STAGE_PAGES)] == [
            129 * q for q in range(cp4.WIN_STAGE_PAGES)
        ], slice_start
        # and nothing else is resident: the count of non-(-1) entries is exactly the staging's five pages
        assert sum(1 for v in table if v != -1) == cp4.WIN_STAGE_PAGES
    # a round at position 0: page 0 of the staging holds positions -128..-1, which are not in the table
    first = cp4.stream_tables(cp4.Round(1024, 0, 4096, 4), 0, pages)["win_pages"]
    assert first[: cp4.WIN_STAGE_PAGES - 1] == [129 * (q + 1) for q in range(cp4.WIN_STAGE_PAGES - 1)]
    # wslots: field 4 of column c is slice_start + c + 1 for a real column and 0 for a padded one
    ws = t["wslots"]
    assert len(ws) == 2 * 8 * cp4.R
    for sl in (0, 1):
        slice_start = 4096 + 1024 + sl * cp4.R
        band = ws[sl * 8 * cp4.R : (sl + 1) * 8 * cp4.R]
        assert [band[c * 8 + 4] for c in range(cp4.R)] == [slice_start + c + 1 for c in range(cp4.R)]
        assert all(band[c * 8 + f] == 0 for c in range(cp4.R) for f in (0, 1, 2, 3, 5, 6, 7))
    # a padded round: columns past the real end see no keys (klen 0)
    padded = cp4.stream_tables(cp4.Round(1024, 0, 256, 4), 0, pages)["wslots"]
    assert [padded[c * 8 + 4] for c in range(256, cp4.R)] == [0] * (cp4.R - 256)
    assert padded[0 * 8 + 4] == 1 and padded[255 * 8 + 4] == 256


def test_the_round_program_launches_the_bounded_stream_for_a_compressed_layer():
    """A compressed layer's `attn` section is `cp4/pre` + the index chain + ONE `cp4/out_tile` (Q = R = 512)
    + ONE `cp4/out_wo` -- the ordinary prefill's own stream arm, not the fused `cp4/out` slot launch."""
    m = _prog_model()
    prog = m._cp4_program(cp4.Round(1024, 0, 4096, 4))

    def names(items):
        """the recipe names of a section's ops, unwrapping the take/select control items"""
        out = []
        for item in items:
            if isinstance(item, tuple):
                if item[0] == "take":
                    out.extend(op.recipe.name for op in item[2])
                else:
                    out.append("select")
            else:
                out.append(item.recipe.name)
        return out

    compressed = names(prog["attn"][(2, 0)])
    assert sum("out_tile" in n for n in compressed) == 1, compressed
    assert sum("out_wo" in n for n in compressed) == 1, compressed
    assert not any("'cp4/out'" in n for n in compressed), compressed
    # a ratio-0 layer keeps the single slot launch
    zero = names(prog["attn"][(0, 0)])
    assert len(zero) == 1 and "cp4/attn" in zero[0], zero


# ------------------------------------------------------------------ the packed global MoE gather
def test_the_moe_ag_plan_packs_the_four_tables_256_aligned_and_unpacks_them_where_they_were():
    """The packed global-MoE all-gather: one payload a rank, one gather, a 16-descriptor unpack back into the
    four buffers -- at the offsets the FOUR gathers wrote, which is what makes it byte-identical.

    hcclAllGather writes rank r's `count` values at `recv + r * count * 4` bytes, so four separate gathers put
    rank r's block of each table at `moe_x + r*tp*H`, `moe_xs + r*4*tp`, `moe_ids + r*4*64*tp`,
    `moe_wts + r*4*64*tp`. The unpack reproduces exactly those destinations from rank r's slice of the packed
    receive buffer (`moe_gather + r * payload + offset`). Every offset and size is a multiple of 256 bytes.
    """
    for tp, H, ranks in ((1024, 5120, 4), (2048, 5120, 4), (1024, 5120, 8)):
        payload, sizes, offsets = cp4.moe_ag_plan(tp, H, ranks)
        assert sizes == [tp * H, 4 * tp, 4 * 64 * tp, 4 * 64 * tp]
        assert payload == sum(sizes) == tp * (H + 4 + 256 + 256)
        assert offsets == [0, tp * H, tp * H + 4 * tp, tp * H + 4 * tp + 4 * 64 * tp]
        assert all(v % 256 == 0 for v in sizes + offsets) and payload % 256 == 0
        # the gather's count is in f32 ELEMENTS (the runtime's allgather is f32)
        assert payload % 4 == 0 and payload // 4 * 4 == payload
        # the unpack reassembles each destination buffer EXACTLY: one descriptor a rank, at r * size, so the
        # last rank's block ends at ranks * size -- the buffer's own size
        for size in sizes:
            blocks = [(r * size, (r + 1) * size) for r in range(ranks)]
            assert blocks[0][0] == 0 and blocks[-1][1] == ranks * size
            assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
        assert cp4.MOE_AG_PACK_BYTES(tp, H, ranks) == payload


def test_the_round_program_packs_the_moe_gather_and_unpacks_into_the_routed_buffers():
    """The program's `moe_ag` list is pack -> ONE allgather -> unpack, with the exact descriptor counts."""
    m = _prog_model()
    prog = m._cp4_program(cp4.Round(1024, 0, 4096, 4))
    items = prog["moe_ag"][2]
    assert [it[0] for it in items] == ["copy_multi", "allgather:moe_all", "copy_multi"], items
    _, pack_site, (srcs, sizes, dsts) = items[0]
    assert pack_site == "moe_ag_pack" and len(srcs) == len(sizes) == len(dsts) == 4
    _, (send, recv, count) = items[1]
    assert count == cp4.moe_ag_plan(1024, 5120, 4)[0] // 4
    assert send == 0x600000000 and recv == 0x610000000, (hex(send), hex(recv))
    _, unpack_site, (usrcs, usizes, udsts) = items[2]
    assert unpack_site == "moe_ag_unpack" and len(usrcs) == len(usizes) == len(udsts) == 4 * 4
    # every table's size appears once per rank in the unpack, and the source/destination are the packed
    # payload and the four routed-MoE input buffers
    sizes4 = cp4.moe_ag_plan(1024, 5120, 4)[1]
    assert usizes == sizes4 * 4
    assert len(set(usrcs)) == 16 and len(set(udsts)) == 16




def test_the_runner_seeds_the_compressed_pool_once_per_request_before_the_round():
    """B1's fix, pinned in the runner: the round's compressed attention and its top-512 selection read
    ``comp_pool`` at ABSOLUTE page rows, and the round's own compression writes its pages there at
    ``start_pos/ratio/WINDOW + k``. Within one request the pool accumulates round by round; a PREFIX-CACHE HIT
    (the prefix is in the ARENA's history blocks) or an INTERLEAVED SECOND REQUEST (the pool is one per card)
    leaves the prefix's pages missing -- the round then reads zeros or another request's compressed KV.

    So the runner emits ``cp4.pool_seed_copies`` as its own small program BEFORE the round's ``cp4_pass``,
    exactly once per request (the pool accumulates within a request), and refuses a round at a prefix it has no
    history table to seed from. Per ROUND and not part of the cached round program: the descriptors name the
    round's ``start_pos`` and its plan's history blocks, and the round program is cached by a geometry key
    ``(tp, n_real, min(start_pos, 128), owner.rank)`` that carries neither -- a seed baked there would be reused
    by a later round or request with a different prefix (the bug itself).
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import cp4 as C4
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner

    geo = _history_geo()
    pool_bytes, arena, pool = 0x1000000, 0x2000000, 0x3000000
    calls = []

    class Exec:
        def cp4_pass(self, program, upload, sections, name, registers):
            calls.append((name, list(sections), list(program.sections)))

    stub = SimpleNamespace(
        model=SimpleNamespace(
            arena=arena,
            cp4=SimpleNamespace(
                buf={"comp_pool": pool, "comp_pool_bytes": pool_bytes},
                hist_block_rows=lambda block: 1000 * block,
            ),
        ),
        geometry=geo,
        executor=Exec(),
    )
    seed = DeepSeekV41GaudiRunner._cp4_seed_pool
    upload, registers = object(), [0] * 8

    # a round at position 0 seeds nothing: its own compression writes every page it reads
    seed(stub, C4.Round(1024, 0, 4096, 4), SimpleNamespace(sequence_ids=[7]), upload, registers)
    assert calls == [] and stub._cp4_pool_seq == 7
    # a round at a restored prefix of a NEW sequence seeds, before the round
    seed(stub, C4.Round(1024, 8192, 4096, 4), SimpleNamespace(sequence_ids=[8]), upload, registers)
    assert [c[0] for c in calls] == ["cp4 pool seed"]
    assert calls[0][1] == [0] and calls[0][2] == ["cp4 pool seed"]
    assert stub._cp4_pool_seq == 8 and stub._cp4_pool_end == 12288
    # the SAME request's next round, at the position its earlier round ended, does not seed again
    seed(stub, C4.Round(1024, 12288, 4096, 4), SimpleNamespace(sequence_ids=[8]), upload, registers)
    assert len(calls) == 1 and stub._cp4_pool_end == 16384
    # the same sequence id at a position the pool was NOT filled to (20480, not the 16384 the last round
    # ended at) re-seeds: the skip keys on the PAIR (sequence, position), not on the id alone
    seed(stub, C4.Round(1024, 20480, 4096, 4), SimpleNamespace(sequence_ids=[8]), upload, registers)
    assert len(calls) == 2 and stub._cp4_pool_end == 24576
    # an INTERLEAVED other request seeds again (the pool is one per card: the other request overwrote it)
    seed(stub, C4.Round(1024, 20480, 4096, 4), SimpleNamespace(sequence_ids=[9]), upload, registers)
    assert len(calls) == 3
    # and a round at a prefix with no history table to seed from is refused, not served with zeros
    stub.model.cp4.hist_block_rows = None
    try:
        seed(stub, C4.Round(1024, 8192, 404, 4), SimpleNamespace(sequence_ids=[10]), upload, registers)
    except RuntimeError as error:
        assert "history block table" in str(error), error
    else:
        raise AssertionError("a round at a prefix with no history table was not refused")
    # the call sits BEFORE the round's own cp4_pass in _forward_cp4
    import inspect

    src = inspect.getsource(DeepSeekV41GaudiRunner._forward_cp4)
    assert src.index("_cp4_seed_pool(") < src.index('"cp4 round"'), "the seed must be submitted before the round"


def test_a_skipped_seed_is_not_trusted_by_the_next_round(tmp_path, monkeypatch):
    """A flag-0 round leaves the pool holding another request's pages, so the NEXT round of the same request
    must not take the "already held" skip: the skip keys on (sequence, position) AND on the pool actually
    having been filled (`_cp4_pool_end` = -1 after a skip)."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import cp4 as C4
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner

    geo = _history_geo()
    calls = []

    class Exec:
        def cp4_pass(self, program, upload, sections, name, registers):
            calls.append(name)

    stub = SimpleNamespace(
        model=SimpleNamespace(
            arena=0x2000000,
            cp4=SimpleNamespace(
                buf={"comp_pool": 0x3000000, "comp_pool_bytes": 0x1000000},
                hist_block_rows=lambda block: 1000 * block,
            ),
        ),
        geometry=geo,
        executor=Exec(),
    )
    seed = DeepSeekV41GaudiRunner._cp4_seed_pool
    upload, registers = object(), [0] * 8
    flag = tmp_path / "seed.flag"
    flag.write_text("0\n")
    monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED_FILE", str(flag))
    monkeypatch.delenv("RESIN_DS41_CP4_POOL_SEED", raising=False)

    seed(stub, C4.Round(1024, 8192, 4096, 4), SimpleNamespace(sequence_ids=[1]), upload, registers)
    assert calls == [] and stub._cp4_pool_end == -1
    # the same request's next round re-attempts: the skipped round did NOT fill the pool
    flag.write_text("1\n")
    seed(stub, C4.Round(1024, 12288, 4096, 4), SimpleNamespace(sequence_ids=[1]), upload, registers)
    assert calls == ["cp4 pool seed"], "a round after a skipped seed took the already-held skip"
    assert stub._cp4_pool_end == 16384


def test_the_pool_seed_can_be_switched_off_for_the_negative_control(tmp_path, monkeypatch):
    """The seed's diagnostic switch: `RESIN_DS41_CP4_POOL_SEED=0`, or a flag FILE whose content is read per
    round. The file exists because the round runs on all four ranks and the driver only controls its own
    process's environment -- one process can then run the seeded and un-seeded arms of the same request back
    to back (the negative control that shows the arm really exercises the restored-prefix bug)."""
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import cp4 as C4
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner

    geo = _history_geo()
    calls = []

    class Exec:
        def cp4_pass(self, program, upload, sections, name, registers):
            calls.append(name)

    stub = SimpleNamespace(
        model=SimpleNamespace(
            arena=0x2000000,
            cp4=SimpleNamespace(
                buf={"comp_pool": 0x3000000, "comp_pool_bytes": 0x1000000},
                hist_block_rows=lambda block: 1000 * block,
            ),
        ),
        geometry=geo,
        executor=Exec(),
    )
    seed = DeepSeekV41GaudiRunner._cp4_seed_pool
    upload, registers = object(), [0] * 8

    monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED", "0")
    seed(stub, C4.Round(1024, 8192, 404, 4), SimpleNamespace(sequence_ids=[1]), upload, registers)
    assert calls == [], "the env switch did not skip the seed"

    # the flag file wins over the env and is read per round: the driver toggles it between arms
    flag = tmp_path / "seed.flag"
    flag.write_text("0\n")
    monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED", "1")
    monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED_FILE", str(flag))
    seed(stub, C4.Round(1024, 8192, 404, 4), SimpleNamespace(sequence_ids=[2]), upload, registers)
    assert calls == [], "the flag file's 0 did not skip the seed"
    flag.write_text("1\n")
    seed(stub, C4.Round(1024, 8192, 404, 4), SimpleNamespace(sequence_ids=[3]), upload, registers)
    assert calls == ["cp4 pool seed"], "the flag file's 1 did not seed"


def test_the_dynamic_binding_guard_is_vectorised_and_still_refuses_an_overflow():
    """`_check_cp4_dyn` runs per round over every dynamic (register) binding.  It was a Python loop
    (`[cp4hprof]` `program` phase 16-46 ms a round at 20k); the numpy form must accept what the loop accepted
    and refuse the same overflows, with the same span table (`_span_of` is the reference here)."""
    import bisect
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner

    class _Spans:
        def __init__(self, merged):
            self._spans = merged
            self._cp4_spans = ()
            self._span_cache = None
            self.r = {
                "rec": SimpleNamespace(name="rec", persistent={"buf": SimpleNamespace(nbytes=1024)})
            }

        def _span_table(self):
            spans_obj = getattr(self, "_spans", ()) or ()
            cp4_obj = getattr(self, "_cp4_spans", ()) or ()
            key = (id(spans_obj), len(spans_obj), id(cp4_obj), len(cp4_obj))
            cached = getattr(self, "_span_cache", None)
            if cached is not None and cached[0] == key:
                return cached[1]
            merged = list(cp4_obj) + list(spans_obj)
            merged.sort()
            self._span_cache = (key, merged, [s for s, _ in merged])
            return merged

        def _span_of(self, address):
            table = self._span_table()
            if not table:
                return None
            _, merged, starts = self._span_cache
            i = bisect.bisect_right(starts, address) - 1
            if i >= 0 and address < merged[i][1]:
                return merged[i]
            return None

    stub = SimpleNamespace(model=_Spans([(0x1000, 0x2000), (0x4000, 0x5000)]))
    dyn = [("rec", "buf", (0x1000, 0, 1)), ("rec", "buf", (0x4000, 1, 1))]
    check = DeepSeekV41GaudiRunner._check_cp4_dyn

    check(stub, dyn, [0, 0])  # both land at the start of their span: fits
    check(stub, dyn, [0x800, 0x800])  # 0x1800+1024 <= 0x2000, 0x4800+1024 <= 0x5000: fits
    assert id(dyn) in stub._cp4_dyn_arrays, "the arrays were not cached per binding list"
    # one binding overflows its span by 1 byte -> refused, naming the recipe and the register
    try:
        check(stub, dyn, [0xF01, 0])
    except RuntimeError as error:
        assert "rec: buf" in str(error) and "register 0" in str(error), error
    else:
        raise AssertionError("an overflowing dynamic binding was accepted")
    # a binding that lands in no span at all is skipped, as `_span_of` returns None for it
    outside = [("rec", "buf", (0x9000, 0, 1))]
    check(stub, outside, [0x10000])
    # the numpy check agrees with the reference loop on a grid of register values
    for r in (0, 1, 0x7FF, 0x800, 0xC00, 0xC01, 0x1000):
        want = []
        for recipe_name, name, (base, reg, scale) in dyn:
            address = base + r * scale
            hit = stub.model._span_of(address)
            if hit is not None and 1024 and address + 1024 > hit[1]:
                want.append((recipe_name, name))
        got = []
        try:
            check(stub, dyn, [r, r])
        except RuntimeError:
            got.append(("rec", "buf"))
        assert bool(got) == bool(want), (r, got, want)


def test_the_engram_prefetch_is_taken_only_when_the_round_matches():
    """The next round's Engram gather runs while this round's kernels do, and is USED only on an exact match.

    `_cp4_engram_prefetch` gathers the prompt's next `4 * Tp` tokens into the NEXT pinned set; the round that
    arrives must be the same sequence, start position, real count and tokens, or the prefetch is joined and
    discarded and the round gathers for itself (a wrong acceptance would read another position's embeddings).
    """
    from types import SimpleNamespace

    from resin_models_gaudi.deepseek_v41 import cp4 as C4
    from resin_models_gaudi.deepseek_v41 import runner as R

    calls = []

    def start(rnd, toks, prompt, pin):
        calls.append((rnd.start_pos, rnd.n_real, int(toks[0]), int(toks[-1]), pin))
        return (rnd, pin, [], [], 24)

    runner = object.__new__(R.DeepSeekV41GaudiRunner)
    runner.model = SimpleNamespace(
        _cp4_eg_layers=(1, 14), device=SimpleNamespace(wait=lambda ev: None)
    )
    runner._cp4_pin_turn = 1
    runner._cp4_pin_pending = [False, False]
    runner._cp4_pin_events = 0x1000
    runner._cp4_engram_start = start

    prompt = (np.arange(20480, dtype=np.int64) * 7 + 3) % 1000
    plan = SimpleNamespace(prefill_prompt=prompt, sequence_ids=[5])
    rnd = C4.Round(1024, 8192, 4096, 4)

    R.DeepSeekV41GaudiRunner._cp4_engram_prefetch(runner, rnd, plan)
    assert calls == [(12288, 4096, int(prompt[12288]), int(prompt[12288 + 4095]), 1)], calls
    # the next round matches in every key: the prefetch is taken, no second gather
    row = prompt[12288 : 12288 + 4096]
    next_rnd = C4.Round(1024, 12288, 4096, 4)
    got = R.DeepSeekV41GaudiRunner._cp4_engram_begin(
        runner, next_rnd, SimpleNamespace(prefill_prompt=prompt, sequence_ids=[5]), row, 1
    )
    assert got == (next_rnd, 1, [], [], 24) and len(calls) == 1 and runner._cp4_engram_pf is None
    # another sequence, another pin set, other tokens: each discards the prefetch and gathers again
    for seq, pin, bad_row in (
        (6, 1, row),
        (5, 0, row),
        (5, 1, row + 1),
    ):
        R.DeepSeekV41GaudiRunner._cp4_engram_prefetch(runner, rnd, plan)
        before = len(calls)
        R.DeepSeekV41GaudiRunner._cp4_engram_begin(
            runner, next_rnd, SimpleNamespace(prefill_prompt=prompt, sequence_ids=[seq]), bad_row, pin
        )
        assert len(calls) == before + 1, (seq, pin)
    # a prompt whose next chunk is a tail (< CP4_MIN_ROUND_TOKENS) prefetches nothing
    calls.clear()
    R.DeepSeekV41GaudiRunner._cp4_engram_prefetch(
        runner, C4.Round(1024, 16384, 4096, 4), SimpleNamespace(prefill_prompt=prompt, sequence_ids=[5])
    )
    assert calls == [] and getattr(runner, "_cp4_engram_pf", None) is None
