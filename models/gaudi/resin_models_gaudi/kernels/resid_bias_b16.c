// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Residual plus a per-row bias on bf16: y[c, t] = x[c, t] + bf16(m[c, t] + b[c]), one pass.
// ``m`` is a GEMM's f32 output, and the bias is added to it **before** one rounding to bf16: the
// reference's ``Linear(attended, wo, bias)`` accumulates in f32 and stores bf16, and the residual
// ``x + attn`` is then a bf16 add. Feeding the f32 accumulator straight in skipped that store.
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
            // the Linear's output as the reference stores it (one bf16 rounding of acc + bias),
            // then the bf16 residual add
            const bfloat128 stored = cvt_bf16_lin(mlo + bv.v1, mhi + bv.v2);
            const float128 mv = convert_bfloat128_to_float128(stored, SW_LINEAR);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(xv.v1 + mv.v1, xv.v2 + mv.v2));
        }
    }
}
