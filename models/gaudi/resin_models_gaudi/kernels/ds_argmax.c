// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 DSpark: each column's argmax over its first V rows of x (ties: the lowest index), as i32 in
// every lane of out[:, c] and, at row c of idx, in lane 0.
// tensors: 0 x (V', T) f32 | 1 out (64, T) i32  2 idx (T,) i32
// params: V. index space: [T]
//
// The argmax is torch.argmax's, the reference's (tools/ml4_dspark_ref.py): a NaN counts as the maximum, then
// the larger value, ties by the lowest index. The compare is on the sampler's ORDER KEYS (samp.h: NaN above
// +inf above finite above -inf, absent below all), so it is an integer compare and no NaN can reach a max.
// The result is a token of the vocabulary, 0 <= r < V, always: a column whose logits are NaN throughout --
// an anchor the Markov embedding cannot gather, a slice a rank never wrote -- drafts a token the target can
// embed (token 0). That is silent here by design -- the clamp keeps the index in range, so nothing downstream
// can tell -- and the host names it instead: a verify step at which every row accepts nothing is the
// signature, logged once per run (Ds41Verification::settle).
//
// The previous kernel compared floats and reduced 3.0e38 -- which v_convert_f32_to_i32_b saturates to
// i32::MAX -- when no lane's best equalled the reduced maximum. That is the production failure's token.
// MEASURED on the card (test_ds41_kernels.py, test_f32_max_is_an_ordered_select_on_the_card):
// v_f32_max_b(x, y) is `x >= y ? x : y`, so a NaN logit is ignored unless EVERY lane's best is NaN (an
// all-NaN column); then the maximum is NaN, `best == m` is false on every lane, and the old kernel
// returned 2147483647 on exactly that column (its all-NaN row, in the A/B). A drafter's index outside
// the vocabulary, which the verify then accepted and committed as the row's own token.
#include "samp.h"

void main(tensor x, tensor out, tensor idx, int V)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 lanef = v_convert_i32_to_f32_b(lane, SW_RHNE, 0, 1, 0);
    DECL_IDX(IDX)
    for (int c = off[0]; c < end[0]; c++) {
        // this lane's largest order key over its tokens, and the index of the first token with it
        int64 best = (int64)KEY_MIN;
        int64 at = 0;
        for (int i = 0; i < V; i += 64) {
            int5 xc = {i, c, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(xc, x);
            const float64 pos = lanef + (float)i;
            const int64 key = v_i32_sel_less_f32_b(pos, (float)V, order_key(v), (int64)KEY_MIN);
            at = v_i32_sel_grt_i32_b(key, best, lane + (int64)i, at);  // strictly greater: the first index wins
            best = v_i32_max_b(best, key);
        }
        // across lanes: the largest key, then the lowest index among the lanes that hold it
        int64 mk;
        NL_REDUCE_I32(best, IDX, mk, v_i32_max_b);
        int64 first;
        NL_REDUCE_I32(v_i32_sel_eq_i32_b(best, mk, at, (int64)KEY_MAX), IDX, first, v_i32_min_b);
        // a token of the vocabulary, always: `first` is some lane's index (0 .. V - 1) because the lane
        // holding `mk` matches it; V = 0 drafts 0. The clamp is the invariant, spelled out.
        const int64 r = v_i32_max_b((int64)0, v_i32_min_b(first, (int64)(V - 1)));
        int5 oc = {0, c, 0, 0, 0};
        v_i32_st_tnsr(oc, out, r);
        int5 ic = {c, 0, 0, 0, 0};
        v_i32_st_tnsr_partial(ic, idx, r, 0, 0);
    }
}
