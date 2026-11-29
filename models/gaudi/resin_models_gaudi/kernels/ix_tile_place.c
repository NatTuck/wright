// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// The rows arm's slab placement: copy one key tile's DENSE (C, T) score tile into rows tile*C .. tile*C+C-1
// of the (kvis, T) column-major slab. A (C, T) tensor bound at an offset in the slab is a dense block (bind is
// address-only; the shape fixes the strides), NOT a row range of the parent -- whose columns are kvis apart --
// so tiles cannot be written into the slab by offset binding. They are written standalone (the chain's own
// output shape, dense, correct) and placed by this kernel: per column, C contiguous loads and C contiguous
// stores, column stride kvis on the destination. 4 GB per step at 512k over 8 layers = ~4 ms at 2 TB/s, <1%
// of the step, and it keeps the selection's (kvis, T) input exactly as it was.
// tensors: 0 src (C, T) f32  1 dst (kvis, T) f32 | 2 sink (64, 1) i32 (written by member 0)
// params: kvis (the slab's row count = the destination's column stride), tile (this tile's index).
// index space: [ceil(C / 64), T]; member (g, c): 64 rows g*64 .. of column c.
#include "common.h"

void main(tensor src, tensor dst, tensor sink, int kvis, int tile)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int C = get_dim_size(src, 0);
    scalar_cache_reset();
    for (int c = off[1]; c < end[1]; c++) {
        for (int g = off[0]; g < end[0]; g++) {
            const int r0 = 64 * g;
            const int n = C - r0 < 64 ? C - r0 : 64;
            int5 sc = {r0, c, 0, 0, 0};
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
