// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Per-row bias on bf16 with f32 math: y[c, t] = x[c, t] + b[c]. `bias.c` is the f32 version.
// The stock `gemm` writes f32 and will not write bf16, so this takes the f32 accumulator and does
// the rounding the reference's own bf16 store does.
// tensors: 0 x (n, T) f32 | 1 b (n,) bf16 | 2 y (n, T) bf16. index space: [T]. n a multiple of 128.
#include "common.h"

void main(tensor x, tensor b, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0}, bc = {i, 0, 0, 0, 0};
            int5 ch = {i + 64, t, 0, 0, 0};
            const float64 lo = v_f32_ld_tnsr_b(c, x), hi = v_f32_ld_tnsr_b(ch, x);
            const float128 bv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(bc, b), SW_LINEAR);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(lo + bv.v1, hi + bv.v2));
        }
    }
}
