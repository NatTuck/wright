// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Elementwise sum of two bf16 tensors with f32 math: y = a + b. `add.c` is the f32 version.
// ``b`` is a GEMM's f32 output (the stock `gemm` writes f32); a and y are bf16.
// tensors: 0 a (n, T) bf16 | 1 b (n, T) f32 | 2 y (n, T) bf16. index space: [T]. n a multiple of 128.
#include "common.h"

void main(tensor a, tensor b, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0}, ch = {i + 64, t, 0, 0, 0};
            const float128 av = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, a), SW_LINEAR);
            const float64 blo = v_f32_ld_tnsr_b(c, b), bhi = v_f32_ld_tnsr_b(ch, b);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(av.v1 + blo, av.v2 + bhi));
        }
    }
}
