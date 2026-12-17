"""The rows arm's score recipe BINDING GEOMETRY, at every prefill shape -- no device, no boot, 0.02 s.

`row_ops` binds one slot-record table per key tile at ``rec + 32*ix_rec_stride(s)*tt``, and the tile's region
there is ``ix_rec_stride(s)`` slots wide. Every persistent tensor is its own section, so the recipe must
declare no more than that region holds: two sections at one address range is ``status=30`` ("Sections'
validation failure") and the launch never runs. Synapse says nothing about *which* tensor; the whole arm just
stops, which is what happened at T=512 and T=1024 for every prefill that contained such a chunk.

This gate is the arithmetic that would have named it in 20 ms instead of the twelve boots it took: the
section each recipe declares must fit the tile's region, and the recipe must cover exactly the SLAB's
columns (slots x query-block == ix_cols) -- a recipe that declares 16 slots at qb=128 computes 2048 columns
for a 512-column chunk. Not `T`: the slab is ONE COLUMN CHUNK wide (`ix_cols`), and at 512k that is 128
columns for every step.

RED control: `ix_arm_slots` returning `shape.ix_slots` (the bug) fails at T=512 and T=1024 only.
"""
import pytest

from resin_models_gaudi.deepseek_v41 import model as M

PREFILL = M.PREFILL_BUCKETS
RATIOS = (1, 2)


class _Arith:
    """The model's own geometry methods, without a model: `ix_cols`, `ix_rec_stride`, `ix_tiles_padded`,
    `ix_chunks` and `ix_arm_slots` read only `self.ix_slab_cols`/`self.kmax` and the shape, so a stub carrying
    those two runs the production code.

    `ix_cols` is here because `ix_arm_slots` CALLS it (`self.ix_cols(shape)`), and `ix_slab_cols` because
    `ix_cols` reads it: without either, every case of this gate died on an `AttributeError` in the stub --
    a gate that could not pass, which is how a wrong query block in the CP4 family went unnoticed by the one
    test that states the coverage rule.
    """

    ix_cols = M.DeepSeekV41Gaudi.ix_cols
    ix_rec_stride = M.DeepSeekV41Gaudi.ix_rec_stride
    ix_tiles_padded = M.DeepSeekV41Gaudi.ix_tiles_padded
    ix_chunks = M.DeepSeekV41Gaudi.ix_chunks
    ix_chain_recipes = M.DeepSeekV41Gaudi.ix_chain_recipes
    ix_arm_slots = M.DeepSeekV41Gaudi.ix_arm_slots
    score_groups = M.DeepSeekV41Gaudi.score_groups


def _geometry(kmax: int):
    m = object.__new__(_Arith)
    m.kmax = kmax
    m.ix_slab_cols = M.ix_slab_cols_for(kmax)
    return m


@pytest.mark.parametrize("ratio", RATIOS, ids=[f"r{r}" for r in RATIOS])
@pytest.mark.parametrize("T", PREFILL, ids=[f"T{t}" for t in PREFILL])
def test_rows_arm_record_sections_do_not_overlap(T, ratio):
    s = M.Shape(T, True)
    kmax = 512000 + M.TMAX  # the production kmax rounding, for a 512k context
    kmax = -(-kmax // 4096) * 4096
    m = _geometry(kmax)
    slots = m.ix_arm_slots(s)
    stride = m.ix_rec_stride(s)
    # (1) the declared (8, slots) i32 section must fit the tile's 8*stride-record region
    assert 4 * 64 * slots <= 4 * 64 * stride, (
        f"T={T} r={ratio}: the score recipe declares (64, {slots}) i32 = {4 * 64 * slots} B per tile but the "
        f"tile's record region is {4 * 64 * stride} B (ix_rec_stride={stride}, blocks={s.blocks}) -- adjacent "
        f"tiles' sections overlap, which Synapse rejects as status=30 and the launch never runs"
    )
    # (2) the recipe must cover exactly the step's columns: one slot per query block, and the query block is
    # the step's own (`rows_arm_query_block`). The CP4 round's shape is in PREFILL, so this case is also the
    # round's: its family was built with the window staging's 64-column slot width, which scores half of a
    # 512-column slice's columns while `ix_tile_place` places all of them.
    qb = M.rows_arm_query_block(s)
    cols = m.ix_cols(s)
    assert slots * qb == cols, (
        f"T={T} r={ratio}: {slots} slots x qb={qb} = {slots * qb} columns scored for a {cols}-column chunk"
    )
    # and the chunk is the step's own when the slab is wide enough for it: the other half of the rule
    assert cols == min(T, max(1, m.ix_slab_cols // s.qb) * s.qb) or cols % s.qb == 0
    # (3) the record table itself must hold every padded tile at that stride
    tiles = m.ix_tiles_padded(ratio)
    assert tiles >= m.ix_chunks(ratio), f"r={ratio}: {tiles} padded tiles < {m.ix_chunks(ratio)} chunks"
    assert m.score_groups(ratio)[-1][0] * M.IX_CHAIN_G + m.score_groups(ratio)[-1][1] <= tiles


@pytest.mark.parametrize("T", PREFILL, ids=[f"T{t}" for t in PREFILL])
def test_rows_arm_slab_holds_the_whole_visible_range(T):
    """``ix_slab`` is (kmax, TMAX); every shape's recipe binds (kvis, T) out of it at ratio 1 and 2."""
    kmax = -(-(512000 + M.TMAX) // 4096) * 4096
    m = _geometry(kmax)
    for ratio in RATIOS:
        kvis = m.ix_chunks(ratio) * M.INDEX_KEYS
        need = 4 * kvis * T
        have = 4 * m.kmax * M.TMAX
        assert need <= have, f"T={T} r={ratio}: slab (kvis={kvis}, T={T}) needs {need} B, slab is {have} B"
        # the score launches write rows [tile0*INDEX_KEYS, ...) of a (kvis, T) tensor: the last tile's last row
        k, g = m.score_groups(ratio)[-1]
        assert (k * M.IX_CHAIN_G + g) * M.INDEX_KEYS <= kvis


def test_rows_arm_sink_offsets_fit():
    """``row_ops`` binds two sinks per tile at ``io['ix_sink'] + 256*(2*tt)`` and ``+256*(2*tt+1)``; the buffer
    is ``256 * max(8, 2*ceil(kmax/INDEX_KEYS))``."""
    kmax = -(-(512000 + M.TMAX) // 4096) * 4096
    m = _geometry(kmax)
    have = 256 * max(8, 2 * (-(-m.kmax // M.INDEX_KEYS)))
    for ratio in RATIOS:
        for k, g in m.score_groups(ratio):
            for j in range(g):
                tt = k * M.IX_CHAIN_G + j
                assert 256 * (2 * tt + 1) + 256 <= have, f"r={ratio} tile {tt}: psink past the ix_sink buffer"
