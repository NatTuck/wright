// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Axial vision rope on every head at once, bf16: the DeepSeek tower's q and k.
//
// The reference's `apply_rotary` splits each head of 64 lanes into two halves of 32 and rotates
// them against each other: y[i] = x[i]*cos[i] - x[i+32]*sin[i] for i < 32, and
// y[i] = x[i]*cos[i-32] + x[i-32]*sin[i-32] after. A head is one whole 64-lane vector, so the
// partner of lane i is the other half of the same vector (SWAP_HALVES gives x[i^32]), and the
// sign of the sin term is - on lanes 0..31 and + on 32..63 - the two dual groups of each half.
// A bfloat128 load is two heads, so one member does a pair: v1 is the even head, v2 the odd.
// tensors: 0 x (n, T) bf16, n = heads * 64 | 1 cos (64, T) f32, lanes i and i+32 both carry the
//          angle of lane i % 32 | 2 sin (64, T) f32, the same | 3 y (n, T) bf16.
// index space: [T, n/128].
#include "common.h"

static inline float64 rotate(float64 u, float64 cv, float64 sv)
{
    const float64 r = SWAP_HALVES(u) * sv;
    const float64 rs = v_f32_mov_dual_group_all_b(-r, 0xFFFFFFFF, 0, 1, 2, 3, MkWrA(0b11, 0b11, 0b00, 0b00), r);
    return u * cv + rs;
}

void main(tensor x, tensor cos, tensor sin, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int h = off[1]; h < end[1]; h++) {
        for (int t = off[0]; t < end[0]; t++) {
            int5 c = {128 * h, t, 0, 0, 0}, tc = {0, t, 0, 0, 0};
            const float128 both = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(c, x), SW_LINEAR);
            const float64 cv = v_f32_ld_tnsr_b(tc, cos), sv = v_f32_ld_tnsr_b(tc, sin);
            v_bf16_st_tnsr(c, y, cvt_bf16_lin(rotate(both.v1, cv, sv), rotate(both.v2, cv, sv)));
        }
    }
}
