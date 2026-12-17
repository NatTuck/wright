// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// A probe of the TPC's f32 max and min, so a test can read what the hardware does when one operand is NaN
// (maxnum: the other operand; or propagating: NaN). The drafter's argmax and the sampler's scans are written
// to be right under either; this pins which one the card does.
// tensors: 0 a (V', T) f32 | 1 b (V', T) f32 | 2 out (V', T) f32. index space: [T]
// out: lane 0 of column c is max(a[c], b[c]); lane 1 is min(a[c], b[c]).
#include "common.h"

void main(tensor a, tensor b, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    for (int c = off[0]; c < end[0]; c++) {
        int5 p = {0, c, 0, 0, 0};
        const float64 x = v_f32_ld_tnsr_b(p, a), y = v_f32_ld_tnsr_b(p, b);
        // lane 0: the max; lane 1: the min; every other lane: 0 (selects, not arithmetic: 0 * NaN is NaN)
        float64 o = v_f32_sel_eq_i32_b(lane, (int64)0, v_f32_max_b(x, y), 0.0f);
        o = v_f32_sel_eq_i32_b(lane, (int64)1, v_f32_min_b(x, y), o);
        v_f32_st_tnsr(p, out, o);
    }
}
