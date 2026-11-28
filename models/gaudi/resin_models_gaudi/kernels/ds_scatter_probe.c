// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Scatter probe: does a SCALAR store whose address is computed from a LANE-VARYING scalar land per lane?
//
// Member (one column c) walks i = 0..63 as a scalar loop, loads in[i, c] and the per-lane destination
// p[i, c], and stores to out[p[i, c], c]. Two things are being asked at once:
//   (a) does a scalar store to a COMPUTED index compile and land (the compaction needs exactly this);
//   (b) when the same kernel is written with the destination taken from the VECTOR lane's own value
//       (no scalar loop), do the 64 lanes scatter -- which is the question the "no scatter" claim rests on.
// The scalar-loop form is unconditionally a scatter (64 scalar stores per member); the per-lane-vector
// form is what the histogram/compaction wanted and what the merge's EMIT could not do. This file is (a).
// tensors: 0 in (64, T) f32  1 p (64, T) i32 (a permutation of 0..63 per column)  2 out (64, T) f32
// index space: [T]
#include "common.h"

void main(tensor in, tensor p, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    scalar_cache_reset();
    for (int c = off[0]; c < end[0]; c++) {
        for (int i = 0; i < 64; i++) {
            int5 ic = {i, c, 0, 0, 0};
            const float v = s_f32_ld_g(gen_addr(ic, in));
            const int dst = s_i32_ld_g(gen_addr(ic, p));
            int5 oc = {dst, c, 0, 0, 0};
            s_f32_st_g(gen_addr(oc, out), v);
        }
    }
}
