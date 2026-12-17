// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// f32 -> bf16, elementwise: the rounding a GEMM's f32 accumulator gets on its way into a bf16
// tensor. The stock `gemm` op writes f32 and will not write bf16 (synNodeCreate, status 26), so
// where nothing else follows a GEMM this node is the rounding the reference's own bf16 store does.
// tensors: 0 x (n, T) f32 | 1 y (n, T) bf16. index space: [T]. n a multiple of 128.
#include "common.h"

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0};
            const float64 lo = v_f32_ld_tnsr_b(c, x);
            int5 ch = {i + 64, t, 0, 0, 0};
            const float64 hi = v_f32_ld_tnsr_b(ch, x);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(lo, hi));
        }
    }
}
