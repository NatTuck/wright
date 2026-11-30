// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// The tower's head split: (heads * 64, T) bf16, head-major rows -> (64, T, heads) bf16.
//
// The fused qkv projection writes (hidden, T) with head h's 64 lanes at rows h*64 .. h*64+63 -
// the reference's own layout. The batched attention needs the head axis last: (head_dim, T, heads),
// which `batch_gemm` batches over. No reshape can do this (a row of the input is a whole head and a
// column of the output is one lane of one head), so it is a gather: y[d, t, h] = x[h*64 + d, t].
// A bf16 vector is 128 lanes and a head is 64, so the store is partial: one member is one head of
// one token, and only its 64 lanes are written.
// tensors: 0 x (n, T) bf16, n = heads * 64 | 1 y (64, T, heads) bf16. index space: [T, n/64].
#include "common.h"

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int h = off[1]; h < end[1]; h++) {
        for (int t = off[0]; t < end[0]; t++) {
            int5 xc = {64 * h, t, 0, 0, 0}, yc = {0, t, h, 0, 0};
            // the load is two heads (128 bf16); the first 64 lanes are head h
            const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(xc, x), SW_LINEAR);
            v_bf16_st_tnsr_partial(yc, y, cvt_bf16_lin(v.v1, v.v1), 63, 0);
        }
    }
}
