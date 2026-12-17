// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// RMSNorm / LayerNorm over dim 0, bf16 tensors with f32 math: the DeepSeek vision tower's norm.
// The reference is `dtype = x.dtype; x = x.float(); ...; return (self.weight * x).to(dtype)`: bf16
// in, f32 inside, bf16 out. This is `ml4_norm`'s arithmetic with a bf16 load and store (a bf16
// vector is 128 lanes; `convert_bfloat128_to_float128(.., SW_LINEAR)` puts elements 0..63 in
// v1 and 64..127 in v2, and `cvt_bf16_lin` is its inverse).
// tensors: 0 x (n, T) bf16 | 1 w (n,) bf16 | 2 b (n,) bf16 (mode 1; any tensor otherwise) |
//          3 y (n, T) bf16. params: eps, mode. index space: [T]. n a multiple of 128.
#include "common.h"

void main(tensor x, tensor w, tensor b, tensor y, float eps, int mode)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    const float inv_n = 1.0f / (float)n;
    DECL_IDX(IDX)
    for (int t = off[0]; t < end[0]; t++) {
        float64 mean = 0.0f;
        if (mode == 1) {
            float64 s0 = 0.0f, s1 = 0.0f;
            for (int i = 0; i < n; i += 128) {
                int5 c = {i, t, 0, 0, 0};
                const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
                s0 += v.v1;
                s1 += v.v2;
            }
            float64 tot;
            NL_REDUCE_ADD(s0 + s1, IDX, tot);
            mean = tot * inv_n;
        }
        float64 q0 = 0.0f, q1 = 0.0f;
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0};
            const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
            const float64 a = v.v1 - mean, d = v.v2 - mean;
            q0 = v_f32_mac_b(a, a, q0);
            q1 = v_f32_mac_b(d, d, q1);
        }
        float64 qt;
        NL_REDUCE_ADD(q0 + q1, IDX, qt);
        const float64 r = nl_rsqrt(qt * inv_n + eps);
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0}, wc = {i, 0, 0, 0, 0};
            const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
            const float128 wv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(wc, w), SW_LINEAR);
            float64 lo = (v.v1 - mean) * r * wv.v1;
            float64 hi = (v.v2 - mean) * r * wv.v2;
            if (mode == 1) {
                const float128 bv = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(wc, b), SW_LINEAR);
                lo += bv.v1;
                hi += bv.v2;
            }
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(lo, hi));
        }
    }
}
