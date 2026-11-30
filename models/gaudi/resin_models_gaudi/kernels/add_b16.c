// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Elementwise sum of two bf16 tensors with f32 math: y = bf16(a) + bf16(b), rounded once more
// on the store. `add.c` is the f32 version.
// ``b`` is a GEMM's f32 output, and it is rounded to bf16 **before** the add: the reference's
// ``Linear`` stores its output in bf16 and the residual ``x + attn`` is a bf16 add, so feeding the
// f32 accumulator straight in skipped a rounding the reference makes - 64 times per image, which
// the card-vs-bf16-oracle gate showed as the residual stream running a little too clean.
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
            // b in bf16 first, exactly as the reference stores its Linear's output
            const bfloat128 braw = cvt_bf16_lin(v_f32_ld_tnsr_b(c, b), v_f32_ld_tnsr_b(ch, b));
            const float128 bv = convert_bfloat128_to_float128(braw, SW_LINEAR);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(av.v1 + bv.v1, av.v2 + bv.v2));
        }
    }
}
