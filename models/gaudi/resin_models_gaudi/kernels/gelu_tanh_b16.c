// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// GELU, tanh approximation, on bf16 with f32 math: the vision aligner's activation.
// tensors: 0 x (n, T) bf16 | 1 y (n, T) bf16. index space: [T]. n a multiple of 128.
#include "common.h"

#define GELU_K 1.5957691216057308f

static inline float64 gelu(float64 v)
{
    const float64 a = GELU_K * (v + 0.044715f * v * v * v);
    const float64 ac = v_f32_max_b(v_f32_min_b(a, 30.0f), -30.0f);
    return v * nl_sigmoid(ac);
}

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < n; i += 128) {
            int5 c = {i, t, 0, 0, 0};
            const float128 v = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(gelu(v.v1), gelu(v.v2)));
        }
    }
}
