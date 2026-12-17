// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// The tower's head join: (64, T, heads) f32 -> (heads * 64, T) bf16, head-major rows.
//
// `split_heads_b16`'s inverse, for the attention's output: `batch_gemm` hands back the heads
// batched, (head_dim, T, heads) in f32, and the `wo` projection wants them concatenated the way
// the reference does it (`out.transpose(0, 1).reshape(n, -1)`), rounded to bf16 where the
// reference's own bf16 store rounds: y[h*64 + d, t] = bf16(x[d, t, h]). One pass does both.
// A bf16 vector is 128 lanes and a head is 64, so the store is partial: one member is one head of
// one token, and only its 64 lanes are written.
// tensors: 0 x (64, T, heads) f32 | 1 y (n, T) bf16, n = heads * 64. index space: [T, n/64].
#include "common.h"

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int h = off[1]; h < end[1]; h++) {
        for (int t = off[0]; t < end[0]; t++) {
            int5 xc = {0, t, h, 0, 0}, yc = {64 * h, t, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(xc, x);  // head h's 64 f32 lanes
            v_bf16_st_tnsr_partial(yc, y, cvt_bf16_lin(v, v), 63, 0);
        }
    }
}
