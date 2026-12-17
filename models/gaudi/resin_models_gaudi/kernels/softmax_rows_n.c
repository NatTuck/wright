// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Softmax over dim 0 of each column, with the real key count given: for a tower whose key count
// is not a multiple of 64.
//
// `softmax_rows.c` reduces over the tensor's whole dim 0, and a 64-lane load that runs past the
// last key reads zeroes, so the phantom lanes join both the maximum and the denominator. That is
// harmless when the real logits are large and positive (exp(0 - max) is then 0) and wrong when
// they are not: on a 6x6 patch grid the tower's 36 keys sit under 28 phantom zero lanes and the
// denominator picks up 28 * exp(-max). A vision tower's key count is n_h * n_w, which is a
// multiple of 64 only by accident.
//
// So the last block is masked: lane i of block `i0` is a key when i0 + i < nkeys, and otherwise
// reads as -3e38, which loses the maximum and contributes exp(-inf) = 0 to the sum. The clamp
// inside `nl_exp` keeps that finite.
//
// The tail store is partial: a column of 36 keys in a (36, T) tensor is followed immediately by
// the next column, and a full 64-lane store would write 28 lanes of it. (The 2-D kernel this
// replaced relied on the members running in column order; this one does not.)
//
// tensors: 0 x (n, T) f32 | 1 y (n, T) f32
// params: nkeys (int). index space: [T], one program per column.
#include "common.h"

void main(tensor x, tensor y, int nkeys)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    const float64 lane =
        v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    const float64 masked = -3.0e38f;
    DECL_IDX(IDX)
    for (int t = off[0]; t < end[0]; t++) {
        // column max over the real keys, for stability
        float64 m = -3.4e38f;
        for (int i = 0; i < n; i += 64) {
            int5 c = {i, t, 0, 0, 0};
            const float64 v =
                v_f32_ld_tnsr_b(c, x) +
                v_f32_sel_less_f32_b(lane + (float)i, (float)nkeys, 0.0f, masked);
            m = v_f32_max_b(m, v);
        }
        float64 mx;
        NL_REDUCE_MAX(m, IDX, mx);
        // denominator
        float64 s = 0.0f;
        for (int i = 0; i < n; i += 64) {
            int5 c = {i, t, 0, 0, 0};
            const float64 v =
                v_f32_ld_tnsr_b(c, x) +
                v_f32_sel_less_f32_b(lane + (float)i, (float)nkeys, 0.0f, masked);
            s += nl_exp(v - mx);
        }
        float64 sum;
        NL_REDUCE_ADD(s, IDX, sum);
        const float64 r = nl_recip(sum);
        for (int i = 0; i < n; i += 64) {
            int5 c = {i, t, 0, 0, 0};
            const float64 v =
                v_f32_ld_tnsr_b(c, x) +
                v_f32_sel_less_f32_b(lane + (float)i, (float)nkeys, 0.0f, masked);
            const float64 p = nl_exp(v - mx) * r;
            const int left = n - i;
            if (left >= 64)
                v_f32_st_tnsr(c, y, p);
            else
                v_f32_st_tnsr_partial(c, y, p, left - 1, 0);
        }
    }
}
