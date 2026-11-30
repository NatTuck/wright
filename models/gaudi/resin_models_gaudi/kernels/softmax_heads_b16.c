// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Softmax over the key axis of every head at once, on the tower's batched scores.
//
// `softmax_rows_n.c` is the 2-D f32 version and explains the key count: a load past the last key
// reads zeroes, and those phantom lanes would join the maximum and the denominator. The scores
// here are (keys, queries, heads) - `batch_gemm`'s output for q (64, T, H) against k (64, T, H) -
// and the softmax is over dim 0 for every (query, head) column. One member is one column: it
// loops the keys in 128-lane steps, each a contiguous load at {i, q, h}.
//
// The tail store is partial. A column of 36 keys in a (36, T, H) tensor is followed immediately
// by the next column, so a full 128-lane store would write 92 lanes of the next three columns -
// and which member's write lands last is the scheduler's business, not ours. The f32 2-D version
// relies on the members running in column order; this one does not.
// tensors: 0 x (K, T, H) f32 | 1 y (K, T, H) bf16. params: nkeys (int). index space: [T, H].
#include "common.h"

static inline float128 masked(tensor x, int5 c, float64 even, int nkeys)
{
    float128 v;
    int5 ch = {c[0] + 64, c[1], c[2], 0, 0};
    v.v1 = v_f32_ld_tnsr_b(c, x);
    v.v2 = v_f32_ld_tnsr_b(ch, x);
    float128 out;
    out.v1 = v.v1 + v_f32_sel_less_f32_b(even, (float)nkeys, 0.0f, -3.0e38f);
    out.v2 = v.v2 + v_f32_sel_less_f32_b(even + 64.0f, (float)nkeys, 0.0f, -3.0e38f);
    return out;
}

void main(tensor x, tensor y, int nkeys)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    const float64 lane = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    DECL_IDX(IDX)
    for (int h = off[1]; h < end[1]; h++) {
        for (int t = off[0]; t < end[0]; t++) {
            float64 m = -3.4e38f;
            for (int i = 0; i < n; i += 128) {
                int5 c = {i, t, h, 0, 0};
                const float128 v = masked(x, c, lane + (float)i, nkeys);
                m = v_f32_max_b(m, v_f32_max_b(v.v1, v.v2));
            }
            float64 mx;
            NL_REDUCE_MAX(m, IDX, mx);
            float64 s = 0.0f;
            for (int i = 0; i < n; i += 128) {
                int5 c = {i, t, h, 0, 0};
                const float128 v = masked(x, c, lane + (float)i, nkeys);
                s += nl_exp(v.v1 - mx) + nl_exp(v.v2 - mx);
            }
            float64 sum;
            NL_REDUCE_ADD(s, IDX, sum);
            const float64 r = nl_recip(sum);
            for (int i = 0; i < n; i += 128) {
                int5 c = {i, t, h, 0, 0};
                const float128 v = masked(x, c, lane + (float)i, nkeys);
                const bfloat128 p = cvt_bf16_lin(nl_exp(v.v1 - mx) * r, nl_exp(v.v2 - mx) * r);
                const int left = n - i;
                if (left >= 128)
                    v_bf16_st_tnsr(c, y, p);
                else
                    v_bf16_st_tnsr_partial(c, y, p, left - 1, 0);
            }
        }
    }
}
