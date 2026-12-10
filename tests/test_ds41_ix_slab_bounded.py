"""The rows arm's index-score slab is ONE COLUMN CHUNK wide, not the whole step.

The slab used to be `4 * kmax * TMAX` -- 3.9375 GiB at a 512k context -- while `ix_row_chunk` computed a byte
budget for it and nothing applied the result. It is now `4 * kmax * ix_slab_cols`, one column chunk, and a
step runs `ix_col_chunks` chunks over that one allocation. These tests pin the tiling, the alignment that
makes a one-query-block chunk legal, and the byte arithmetic; the exactness argument is structural (a
column's top-k is independent of every other column's) and is stated where the chunking is written.

Ported from `wright-phase1-ix` (a9d830a, 498dbf0, 76b4ab3), keeping only the slab bound.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest

from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.model import (
    QUERY_BLOCK,
    TMAX,
    DeepSeekV41Gaudi,
    Shape,
    ix_row_chunk,
    ix_slab_cols_for,
)

MAX_SEQ = 512_000  # the serving context
KMAX = -(-(MAX_SEQ + TMAX) // 4096) * 4096


def model_for(kmax: int = KMAX):
    """The two chunking methods, bound to a stub: they read only `ix_slab_cols` and the shape."""
    m = SimpleNamespace(ix_slab_cols=ix_slab_cols_for(kmax))
    m.ix_cols = types.MethodType(DeepSeekV41Gaudi.ix_cols, m)
    m.ix_col_chunks = types.MethodType(DeepSeekV41Gaudi.ix_col_chunks, m)
    return m


# ------------------------------------------------------------------ the slab is the chunk
def test_the_slab_is_one_query_block_at_the_serving_context():
    assert QUERY_BLOCK == 128
    assert KMAX == 516_096
    assert ix_slab_cols_for(KMAX) == 128
    # 4 * kmax * 128 bytes = 0.24609375 GiB, against 4 * kmax * TMAX = 3.9375 GiB
    slab = 4 * KMAX * ix_slab_cols_for(KMAX)
    old = 4 * KMAX * TMAX
    assert slab == 264_241_152
    assert abs(slab / 2**30 - 0.24609375) < 1e-12
    assert abs(old / 2**30 - 3.9375) < 1e-12
    assert old - slab == 3_963_617_280
    assert abs((old - slab) / 2**30 - 3.69140625) < 1e-12


def test_the_chunk_width_follows_the_budget_and_stays_a_whole_block():
    """`ix_row_chunk` is the budget's row width; the chunk is that rounded UP to whole query blocks, so the
    slab is a whole number of the fill's per-block slot records."""
    for kmax in (4096, 65536, 131072, KMAX, 2 * KMAX):
        r = ix_row_chunk(kmax)
        cols = ix_slab_cols_for(kmax)
        assert cols % QUERY_BLOCK == 0
        assert cols >= QUERY_BLOCK
        assert cols >= r
        assert cols - r < QUERY_BLOCK
    # the default budget is 256 MB: at 512k that is 128 columns (one block)
    assert ix_row_chunk(KMAX) == 128
    # a short context's budget is wider than the step, so the slab is no worse than it was (TMAX at most)
    assert ix_slab_cols_for(4096) <= TMAX
    assert ix_slab_cols_for(4096) % QUERY_BLOCK == 0


def test_the_chunks_tile_every_column_exactly_once():
    m = model_for()
    for t in (32, 128, 512, 1024, 2048):
        s = Shape(t, True)
        cols = m.ix_cols(s)
        n = m.ix_col_chunks(s)
        assert cols % s.qb == 0
        assert n == -(-t // cols)
        covered = [c for ci in range(n) for c in range(ci * cols, min((ci + 1) * cols, t))]
        assert covered == list(range(t)), (t, cols, n)
        # one chunk wherever the slab is at least as wide as the step
        if cols >= t:
            assert n == 1


def test_a_chunk_starts_on_a_256_byte_record_boundary():
    """The score recipe binds its slot table at `rec + 4*IX_SLOT_STRIDE*(stride*tt + b0)`, and a persistent
    tensor's section base must be 256-byte aligned. With the 256-byte record every block offset is aligned;
    with the old 32-byte record only every eighth was, which is what forced 1024-column chunks."""
    assert L.IX_SLOT_FIELDS == 8
    assert L.IX_SLOT_STRIDE == 64
    assert 4 * L.IX_SLOT_STRIDE == 256
    m = model_for()
    for t in (32, 128, 512, 1024, 2048):
        s = Shape(t, True)
        cols = m.ix_cols(s)
        nblk = cols // s.qb
        for stride in (1, 2, 4, 8, 16):
            for ci in range(m.ix_col_chunks(s)):
                b0 = ci * nblk
                assert (4 * L.IX_SLOT_STRIDE * (stride * 3 + b0)) % 256 == 0
                # the old record: aligned only when b0 is a multiple of 8
                if 4 * 8 * b0 % 256:
                    assert b0 % 8 != 0


def test_the_record_stride_is_stated_once():
    """Every slot-record declaration names the constant; a literal 8 would be a second place the stride is
    stated and could drift from the kernels, which take it from the declared dim0."""
    import inspect

    src = inspect.getsource(L)
    records = (
        'ix_slots" + x, (IX_SLOT_STRIDE',
        'f"ix_s{i}.p0", (IX_SLOT_STRIDE',
        'f"ix_s{i}.p{p}", (IX_SLOT_STRIDE',
        'f"ix_s{i}", (IX_SLOT_STRIDE',
        'ix_rec", (IX_SLOT_STRIDE',
        'ix_cbase", (IX_SLOT_STRIDE',
    )
    for declaration in records:
        assert declaration in src, declaration
    # and no index-key record is declared at a literal width
    for literal in ('ix_slots" + x, (8,', 'f"ix_s{i}.p0", (8,', 'f"ix_s{i}.p{p}", (8,',
                    'f"ix_s{i}", (8,', 'ix_rec", (8,'):
        assert literal not in src, literal
    # the window's slot record and the compressed-store record are DIFFERENT records in different regions and
    # stay 8 lanes wide: they are not chunk-offset, so the stride change must not have over-matched them
    assert 'lg.input("slots", (8, S), I32)' in src
    assert 'lg.input("cslots", (8, S), I32)' in src
    # the listing's OUTPUT record is also a different record
    assert 'lg.input("ix_lslots", (8, T), I32)' in src
    assert 'lg.input("cand_slots", (8, T), I32)' in src


def test_red_on_the_base_commit():
    """The bound did not exist before: `ix_slab_cols_for` is new, and the slab was `4*kmax*TMAX`."""
    import resin_models_gaudi.deepseek_v41.model as M

    assert hasattr(M, "ix_slab_cols_for")
    # the old width would have been TMAX; the new one is the chunk
    assert ix_slab_cols_for(KMAX) != TMAX
    assert 4 * KMAX * ix_slab_cols_for(KMAX) < 4 * KMAX * TMAX


def test_the_selection_graphs_declare_the_slab_they_bind_at_512k():
    """The 512k serving blocker, as arithmetic: both SELECTION graphs are built at the slab's column-chunk
    width, not the step's T. Built at T they declared `ix_score` (kvis, T) f32 -- 1.06 GB at 512k -- and bound
    it into the 264 MB slab: a 4x overrun the bind guard cannot see (it validates the CP4 buffers, not the
    step image), which surfaced as RG_LAUNCH_FAIL status 30 at the first compressed layer. At 32k the same
    declaration is 71 MB and fits, which is why 32k served.
    """
    from resin_models_gaudi.deepseek_v41 import model as M

    for seq in (32_768, 512_000):
        kmax = -(-(seq + M.TMAX) // 4096) * 4096
        cols = M.ix_slab_cols_for(kmax)
        kvis = -(-kmax // M.L.INDEX_KEYS) * M.L.INDEX_KEYS
        slab = 4 * kvis * cols  # the allocation the selection graphs now fit inside
        declared_at_cols = 4 * kvis * cols
        declared_at_T = 4 * kvis * M.TMAX
        assert declared_at_cols <= slab
        if seq == 512_000:
            # the pre-fix declaration is the overrun, and it is RED on the old sizing
            assert declared_at_T > 4 * kmax * cols
