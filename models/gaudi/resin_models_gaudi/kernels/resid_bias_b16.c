// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Residual plus a per-row bias on bf16: y[c, t] = x[c, t] + m[c, t] + b[c], one pass.
// ``m`` is a GEMM's f32 output (the stock `gemm` writes f32); x, b and y are bf16.
// tensors: 0 x (n, T) bf16 | 1 m (n, T) f32 | 2 b (n,) bf16 | 3 y (n, T) bf16. index space: [T].
#include "common.h"

void main(tensor x, tensor m, tensor b, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0}, ch = {i + 64, t, 0, 0, 0}, bc = {i, 0, 0, 0, 0};
            const float128 xv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
            const float128 bv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(bc, b), SW_LINEAR);
            const float64 mlo = v_f32_ld_tnsr_b(c, m), mhi = v_f32_ld_tnsr_b(ch, m);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(xv.v1 + mlo + bv.v1, xv.v2 + mhi + bv.v2));
        }
    }
}
