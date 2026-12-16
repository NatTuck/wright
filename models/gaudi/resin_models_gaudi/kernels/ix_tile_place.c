// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// The rows arm's slab placement: copy one key tile's DENSE (C, T) score tile into rows tile*C .. tile*C+C-1
// of the (kvis, cols) column-major slab. A (C, T) tensor bound at an offset in the slab is a dense block (bind
// is address-only; the shape fixes the strides), NOT a row range of the parent -- whose columns are kvis apart
// -- so tiles cannot be written into the slab by offset binding. They are written standalone (the chain's own
// output shape, dense, correct) and placed by this kernel: per column, C contiguous loads and C contiguous
// stores, column stride kvis on the destination.
//
// THE SLAB IS ONE COLUMN CHUNK WIDE (cols <= the step's T), not the whole step. The score body above still runs
// over all T columns -- `ix_slot_acc.c` stores the score at the token's ABSOLUTE column, `col = qtok0 + t`, and
// nothing about that changes -- so this kernel is what maps the chunk's absolute source columns
// [c0, c0 + cols) onto the slab's [0, cols). `c0` is the chunk's first column and it is READ FROM THE SLOT
// TABLE (lane 5, `ds_ix_gslot.c`'s `[5] c0 (qtok0)`), because the caller already binds that table per chunk:
// slot record `b` of the tile's region is the chunk's first query block. That keeps ONE recipe per (T, ratio,
// key-group) -- a column offset baked into the node's params would need one recipe per chunk (16 at 512k),
// which would multiply the compiled shape set. The chunk size is the caller's (`model.ix_cols`), so
// cols == T with c0 == 0 is the old whole-slab behaviour, bit-identical.
// tensors: 0 src (C, T) f32  1 dst (kvis, cols) f32  2 slots (IX_SLOT_STRIDE, S) i32 (the chunk's
//          first slot record; only lane 5 is read)
//        | 3 gb (1,) i32 (the step's per-tile ix{r}.gb table: lane 0 = this tile's first key = tile * keys)
//        | 4 sink (64, 1) i32 (written by member 0)
// params: kvis (the slab's row count = the destination's column stride), keys (the tile's key count, so the
// tile index is gb[0] / keys: a RUNTIME binding, so the recipe is the same for every group of its size g).
// index space: [ceil(C / 64), cols]; member (g, c): 64 rows g*64 .. of source column c0 + c.
#include "common.h"

void main(tensor src, tensor dst, tensor slots, tensor gb, tensor sink, int kvis, int keys)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int C = get_dim_size(src, 0);
    scalar_cache_reset();
    int5 fc = {5, 0, 0, 0, 0};
    const int c0 = s_i32_ld_g(gen_addr(fc, slots));  // this chunk's first column (lane 5 = qtok0)
    int5 gc = {0, 0, 0, 0, 0};
    const int tile = s_i32_ld_g(gen_addr(gc, gb)) / keys;  // lane 0 of the per-tile gb table
    for (int c = off[1]; c < end[1]; c++) {
        for (int g = off[0]; g < end[0]; g++) {
            const int r0 = 64 * g;
            const int n = C - r0 < 64 ? C - r0 : 64;
            int5 sc = {r0, c0 + c, 0, 0, 0};
            int5 dc = {tile * C + r0, c, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(sc, src);
            v_f32_st_tnsr_partial(dc, dst, v, n - 1, 0);
        }
    }
    if (off[0] == 0 && off[1] == 0) {
        int5 zc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(zc, sink, (int64)1);
    }
}
