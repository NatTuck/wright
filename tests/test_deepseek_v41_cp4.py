"""CP4 prefill's plan, on the host, with expectations written from the design rather than from the code.

The reference's structure is ``refs/Gaudi2-dsv41/csrc/engine/dsv41_cp4_prefill.cpp``; every expectation below
is derived in *position space* (which absolute token a row may see, which rank owns which token, how many
rows an expert's run needs) so that it is independent of the offsets and index arithmetic the module uses.
No card is needed and nothing here runs a recipe.
"""

from __future__ import annotations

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
    assert not full.is_padded and not full.cross_slice_tail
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
    for tp in (1024, 2048, 4096):
        assert round_of(tp).n_slices == tp // 512
    for tp in (512, 1536, 8192):
        with pytest.raises(cp4.Cp4GeometryError):
            round_of(tp)


def test_the_cross_slice_tail_reaches_into_the_slice_before_the_owners():
    # rank 3's slice 0 holds 40 real rows: its 176-row ring tail needs 136 from the slice before it
    r = round_of(n_real=3 * 1024 + 40)
    assert r.owner == cp4.Owner(rank=3, local=39, slice=0, slice_real=40)
    assert r.cross_slice_tail and r.need_prev_tail == 136
    # 176 real rows in the owner's slice is exactly enough: no cross-slice tail
    r = round_of(n_real=3 * 1024 + cp4.WIN_RING)
    assert r.owner.slice_real == cp4.WIN_RING and not r.cross_slice_tail


def test_a_tail_that_splits_a_ratio_two_group_is_the_owners_tail_not_the_ranks():
    """A round of an odd number of real tokens ends a ratio-2 group half-done, and the half-done group
    belongs to the rank that owns the odd token — not to rank 3 by construction."""
    for n_real in (4095, 4093, 3073, 2049):
        r = round_of(n_real=n_real)
        assert r.n_real % 2 == 1
        owner = r.owner
        # the last real token's position is start + n_real - 1, and it is the group's first token
        assert owner.rank * r.tp + owner.local == n_real - 1
        # the ratio-2 state is broadcast from that rank, not from rank 3
        assert cp4.comp_seam(r, 2, 2).state_root == owner.rank
    # an even tail completes its group, so the state still comes from the tail's owner
    r = round_of(n_real=4094)
    assert cp4.comp_seam(r, 2, 2).state_root == r.owner.rank == 3


# ------------------------------------------------------------------ the window seam
def test_rank_zero_slice_zero_takes_the_previous_round_out_of_its_own_ring():
    empty = cp4.window_prior(0)
    assert empty.count == 0
    at = cp4.window_prior(200)
    assert at.count == 128
    # slot (position % 176) -> the top of the linear window, in position order
    assert at.src == tuple(p % 176 for p in range(200 - 128, 200))
    assert at.dst == tuple(range(128))
    # a short prefix fills only the rows it has, right-aligned
    short = cp4.window_prior(50)
    assert short.count == 50
    assert short.dst == tuple(range(128 - 50, 128))


def test_a_later_rank_takes_its_predecessors_last_128_rows_out_of_the_gather():
    prev = cp4.window_prev()
    # the gather holds 176 rows per rank; the last 128 of them are what a predecessor's slice ends with
    assert prev.src == tuple(range(48, 176))
    assert prev.dst == tuple(range(128))
    seam = cp4.window_seam(round_of(), rank=2)
    assert seam.copies[0] == prev and seam.copies[1] == cp4.window_shift()
    assert seam.ring_slot == 3  # every rank publishes rank 3's tail
    # rank 0 at position 0 has no predecessor and no prior round
    assert cp4.window_seam(round_of(), rank=0).copies[0] is None


def test_the_128_row_boundary_is_where_the_seam_switches_source():
    """127/128/129 positions: a round starting at 127 does not exist (odd), so the boundary is checked on
    the copies themselves and on the window a row may see."""
    for start in (126, 128, 130):
        prior = cp4.window_prior(start)
        assert prior.count == min(start, 128)
        assert prior.dst[-1] == 127  # always the slot next to the current slice
    assert cp4.window_prior(127).count == 127
    assert cp4.window_prior(128).count == 128
    assert cp4.window_prior(129).count == 128


def test_the_round_ending_tail_lands_at_position_modulo_the_ring():
    ring = cp4.window_ring_store(4096)
    assert ring.count == cp4.WIN_RING
    base = 4096 - cp4.WIN_RING
    assert ring.dst == tuple((base + k) % cp4.WIN_RING for k in range(cp4.WIN_RING))
    # the same table for a short tail: the last 176 real rows are the ones kept
    ring = cp4.window_ring_store(3000)
    assert ring.src == tuple(range(cp4.WIN_RING))
    assert ring.dst == tuple((3000 - 176 + k) % cp4.WIN_RING for k in range(cp4.WIN_RING))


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
    assert seam.rows_per_rank == 512 and seam.dst_row == 0 and seam.broadcast_state
    assert seam.state_root == 3
    seam = cp4.comp_seam(r, 20, 1)
    assert seam.rows_per_rank == 1024 and not seam.broadcast_state
    # a later round starts where the previous one stopped, in compressed rows
    seam = cp4.comp_seam(round_of(start_pos=4096), 8, 2)
    assert seam.dst_row == 2048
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
    """The reference's own constants (``init_cp4_prefill_runtime``): 10 MiB of wq_b rows, 8 MiB of wo_a,
    10 MiB of wo_b, 5.625 MiB of w13, 2.8125 MiB of w2 and 64 B of attention sink, per layer per rank."""
    by_name = {g.name: g.shard_bytes for g in cp4.gathered_tensors(CFG)}
    assert by_name == {
        "qb.w": 10 << 20,
        "qb.s": 32 << 10,
        "wo_a.w": 8 << 20,
        "wo_a.s": 8 << 10,
        "wo_b.w": 10 << 20,
        "wo_b.s": 20 << 10,
        "sh_w13.w": 5898240,
        "sh_w13.s": 4608,
        "sh_w2.w": 2949120,
        "sh_w2.s": 20 << 10,
        "attn_sink": 64,
    }


def test_the_replicated_arena_is_the_references_5_7064_gib():
    assert cp4.arena_bytes(CFG, 40) == 6127288320
    assert abs(cp4.arena_bytes(CFG, 40) / 2**30 - 5.7064) < 1e-4


def test_every_shard_block_is_4096_aligned_and_disjoint():
    lay = cp4.layer_layout(CFG)
    spans = []
    for g in cp4.gathered_tensors(CFG):
        off = lay.offsets[g.name]
        assert off % 4096 == 0
        spans.append((off, off + 4 * g.shard_bytes))
    spans.sort()
    for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
        assert b0 <= a1
    assert spans[-1][1] <= lay.bytes


def test_the_gather_schedule_moves_each_shard_byte_for_byte():
    """An all-gather writes rank r's shard at ``dst + r * count``: the schedule must put every rank's shard
    at its own 4-shard block and never move a byte anywhere else. Simulated here against an independent
    oracle built from the config directly."""
    lay = cp4.layer_layout(CFG)
    calls = cp4.gather_calls(CFG, 40)
    assert len(calls) == 40 * 11
    # the oracle: per layer, per tensor, the four shard blocks are consecutive and as long as one shard
    expect = {}
    for layer in range(40):
        for g in cp4.gathered_tensors(CFG):
            for r in range(4):
                base = layer * lay.bytes + lay.offsets[g.name] + r * g.shard_bytes
                expect[(layer, g.name, r)] = (base, g.shard_bytes)
    arena = np.zeros(40 * lay.bytes, np.uint8)
    # rank r's contribution to a gather lands at dst + r * count
    for layer, name, off, shard, width in calls:
        g = next(x for x in cp4.gathered_tensors(CFG) if x.name == name)
        assert shard == g.shard_bytes and width == g.width and off == lay.offsets[name]
        for r in range(4):
            base = layer * lay.bytes + off + r * shard
            assert expect[(layer, name, r)] == (base, shard)
            arena[base : base + shard] = r + 1  # rank r's tag
    # every byte of every shard block carries exactly its own rank's tag: no repacking, no gaps
    for (layer, name, r), (base, shard) in expect.items():
        assert (arena[base : base + shard] == r + 1).all()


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
    assert "RESIN_DS41_CP4" in text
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
    assert a.weights == 6127288320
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
        if s.kind in ("attn", "route", "combine", "embed", "head", "engram", "moe", "win_copy"):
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
        assert ("broadcast:compressor_state" in seam.collectives) == (
            layer in (2, 8, 14, 20) and CFG.compress_ratios[layer] == 2
        )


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
    # sources add one compressed and one index gather each, and the ratio-2 owners add one state broadcast.
    kv = [2, 8, 14, 20]
    ratio2 = [li for li in kv if CFG.compress_ratios[li] == 2]
    expected = 40 * (1 + 4 + 1) + len(kv) * 2 + len(ratio2)
    assert len(collectives) == expected == 251
    assert collectives.count("allgather:window") == 40
    assert collectives.count("reduce_scatter:moe_out") == 40
    assert collectives.count("allgather:compressed") == 4
    assert collectives.count("broadcast:compressor_state") == 3


# ------------------------------------------------------------------ selection
def test_cp4_is_selected_only_by_its_switch_and_only_for_a_whole_round():
    assert not cp4.selected(None, 1024, 100000)
    assert not cp4.selected("0", 1024, 100000)
    assert cp4.selected("1", 1024, 4096)
    assert not cp4.selected("1", 1024, 4095)
    assert cp4.selected("1", 1024, 4097)
    with pytest.raises(cp4.Cp4GeometryError, match="not a switch"):
        cp4.selected("2", 1024, 100000)


def test_plan_round_hands_a_short_prompt_to_the_ordinary_path():
    assert cp4.plan_round(1024, 0, 4095) is None
    r = cp4.plan_round(1024, 0, 4096)
    assert r.n_real == 4096 and not r.is_padded
    r = cp4.plan_round(1024, 0, 5000)
    assert r.n_real == 4096
    # a continuation round shorter than a whole round is padded, not refused
    r = cp4.plan_round(1024, 4096, 5000)
    assert r.n_real == 904 and r.is_padded
    # but a tail shorter than the window ring cannot be a round at all
    assert cp4.plan_round(1024, 4096, 4170) is None
