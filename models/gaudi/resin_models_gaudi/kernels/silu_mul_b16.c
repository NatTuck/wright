// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// SwiGLU on bf16 with f32 math: y[i, t] = silu(x[i, t]) * x[F + i, t], gate in the first half.
// Both operands are loaded with the same even/odd split, so the pair is elementwise.
// The fused projection arrives f32 (the stock `gemm` writes f32); the product leaves bf16.
// tensors: 0 x (2F, T) f32 | 1 y (F, T) bf16. index space: [T]. F a multiple of 128.
#include "common.h"

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int F = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < F; i += 128) {
            int5 g = {i, t, 0, 0, 0}, gh = {i + 64, t, 0, 0, 0};
            int5 u = {F + i, t, 0, 0, 0}, uh = {F + i + 64, t, 0, 0, 0};
            v_bf16_st_tnsr(g, y,
                           cvt_bf16_lin(silu_f32(v_f32_ld_tnsr_b(g, x)) * v_f32_ld_tnsr_b(u, x),
                                      silu_f32(v_f32_ld_tnsr_b(gh, x)) * v_f32_ld_tnsr_b(uh, x)));
        }
    }
}
