// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// SwiGLU with an f32 result: the DeepSeek-V4.1 vision tower's MLP activation.
// y[i, t] = silu(x[i, t]) * x[F + i, t], where x holds [gate (F) | up (F)] rows.
//
// The reference is `gate, up = w1(x).chunk(2, -1); w2(F.silu(gate) * up)`, so the gate is the
// first half of the fused projection's rows. `swiglu.c` is the decoder's version and cannot be
// used here: it packs bf16 in sigma order and its FP8 build takes a per-token scale, while the
// vision tower is f32 end to end and the aligner's GEMMs read f32.
//
// tensors: 0 x (2F, T) f32 | 1 y (F, T) f32. index space: [T].
// F must be a multiple of 64.
#include "common.h"

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int F = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        for (int i = 0; i < F; i += 64) {
            int5 g = {i, t, 0, 0, 0};
            int5 u = {F + i, t, 0, 0, 0};
            v_f32_st_tnsr(g, y, silu_f32(v_f32_ld_tnsr_b(g, x)) * v_f32_ld_tnsr_b(u, x));
        }
    }
}
