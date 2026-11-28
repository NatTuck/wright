// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// The row-chunked index arm's query re-layout: ix_q8 is (128, NH*T) head-major (column h*T + t), so a row
// chunk -- a contiguous range of t -- is 32 strided blocks of it. This gathers the chunk's R columns of every
// head into a contiguous (128, NH*R) slab in the same head-major order (column h*R + r), so the score GEMM's
// x operand is one tensor. One member copies 64 columns of one head: a 128-byte load and store per column.
// tensors: 0 q8 (128, NH*T) fp8  1 qs (NH*T,) f32  2 t0 (1,) i32 (the chunk's first column)
//        | 3 q8r (128, NH*R) fp8  4 qsr (NH*R,) f32
// params: T, R. index space: [NH, ceil(R / 64)]
#include "common.h"

void main(tensor q8, tensor qs, tensor q8r, tensor qsr, int T, int R, int t0)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    scalar_cache_reset();
    int5 zc = {0, 0, 0, 0, 0};
    const int t0 = s_i32_ld_g(gen_addr(zc, t0t));
    for (int h = off[0]; h < end[0]; h++) {
        for (int j = off[1]; j < end[1]; j++) {
            const int r0 = 64 * j, n = R - r0 < 64 ? R - r0 : 64;
            for (int r = 0; r < n; r++) {
                int5 ic = {0, h * T + t0 + r0 + r, 0, 0, 0};
                int5 oc = {0, h * R + r0 + r, 0, 0, 0};
                v_f8_st_tnsr_partial(oc, q8r, v_f8_ld_tnsr_b(ic, q8), 127, 0);
            }
            int5 sc = {h * T + t0 + r0, 0, 0, 0, 0};
            int5 so = {h * R + r0, 0, 0, 0, 0};
            v_f32_st_tnsr_partial(so, qsr, v_f32_ld_tnsr_b(sc, qs), n - 1, 0);
        }
    }
}
