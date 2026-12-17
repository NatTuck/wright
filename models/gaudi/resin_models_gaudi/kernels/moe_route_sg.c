// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// MoE router, sigmoid scoring (GLM-5.3-Flash, noaux_tc with one group): s = sigmoid(logit); the K
// largest of s + bias are chosen (ties: lowest index), their weights are s normalized over the K and
// scaled: w_k = scale * s_k / (sum s + 1e-20).
//
// A route with no expert gets weight 0. That is what the fix is for, and it is a WEIGHT-finiteness
// fix, not an id-range one: MEASURED on the card, an all-NaN score column does not saturate the
// index -- the scoring path's min/max guards return the non-NaN operand, so softplus turns NaN
// into a finite score, every lane ties, and the ids come back 0..K-1 with uniform finite weights.
// The measured non-finite case is a different row: all +inf scores make selw and sum +inf, so
// w_k = +inf * recip(+inf) * scale = -inf, and that weight reached the combine
// (test_ds41_kernels.py::test_router_weights_are_finite_and_ids_in_range).
//
// Two clamps, for two reasons: a weight outside +-3.4e38 is stored as 0 (the combine multiplies a
// finite product by zero instead of by an infinity), and an id outside [0, E) is stored as 0 (the
// decode can address it; the bound is defensive -- see mx4_dec.c on why the padded lanes can still
// produce one). A padding token (t >= meta[1]) keeps its real id and gets weight 0.
// tensors: 0 lg (>=E,T) f32 (router GEMM output)  1 bias (E) f32  2 meta i32 [pos0, n_real]
//        | 3 ids (64,T) i32 (lanes 0..K-1: global expert ids)  4 wts (64,T) f32
// -DSSP: s = sqrt(softplus(logit)), up to 384 experts (NV 6); otherwise the same.
// params: K (<= 64), E (<= 64 NV), scale. index space: [T]
#include "common.h"

#ifdef SSP
#define NV 6            // 384 lanes >= E = 384
static inline float64 score_fn(float64 x)
{
    const float64 y = nl_softplus(x);
    return y * nl_rsqrt(v_f32_max_b(y, 1.0e-30f));
}
#else
#define NV 5            // 320 lanes >= E = 288
#define score_fn nl_sigm
#endif
#define GONE -3.0e38f

__local__ float64 SG[NV];

void main(tensor lg, tensor bias, tensor meta, tensor ids, tensor wts, int K, int E, float scale)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    DECL_IDX(IDX)
    scalar_cache_reset();
    const int n_real = meta_i32(meta, 1);
    float64 bv[NV];
    #pragma unroll
    for (int j = 0; j < NV; j++) {
        int5 c = {64 * j, 0, 0, 0, 0};
        bv[j] = v_f32_ld_tnsr_b(c, bias);             // lanes >= E: read past the end, masked below
    }
    const float Ef = (float)E;
    for (int t = off[0]; t < end[0]; t++) {
        float64 sg[NV], v[NV];
        #pragma unroll 1
        for (int j = 0; j < NV; j++) {
            int5 c = {64 * j, t, 0, 0, 0};
            SG[j] = score_fn(v_f32_ld_tnsr_b(c, lg));
        }
        #pragma unroll
        for (int j = 0; j < NV; j++) {
            sg[j] = SG[j];
            v[j] = v_f32_sel_less_f32_b(lanef + (float)(64 * j), Ef, sg[j] + bv[j], (float64)GONE);
        }
        float64 selw = 0.0f, seli = 0.0f;
        for (int k = 0; k < K; k++) {
            float64 m = v[0];
            #pragma unroll
            for (int j = 1; j < NV; j++) m = v_f32_max_b(m, v[j]);
            float64 mx, nmi;
            NL_REDUCE_MAX(m, IDX, mx);
            float64 cand = GONE, w = GONE;
            #pragma unroll
            for (int j = 0; j < NV; j++) {
                const float64 hit = v_f32_sel_eq_f32_b(v[j], mx, 1.0f, 0.0f);
                cand = v_f32_max_b(cand, v_f32_sel_eq_f32_b(hit, 1.0f, -(lanef + (float)(64 * j)), (float64)GONE));
            }
            NL_REDUCE_MAX(cand, IDX, nmi);                // lowest index of the maximum
            const float64 idx = -nmi;
            #pragma unroll
            for (int j = 0; j < NV; j++) {
                const float64 at = v_f32_sel_eq_f32_b(lanef + (float)(64 * j), idx, 1.0f, 0.0f);
                w = v_f32_max_b(w, v_f32_sel_eq_f32_b(at, 1.0f, sg[j], (float64)GONE));
                v[j] = v_f32_sel_eq_f32_b(at, 1.0f, (float64)GONE, v[j]);
            }
            float64 wk;                                   // the chosen expert's sigmoid score
            NL_REDUCE_MAX(w, IDX, wk);
            const float kf = (float)k;
            selw = v_f32_sel_eq_f32_b(lanef, kf, wk, selw);
            seli = v_f32_sel_eq_f32_b(lanef, kf, idx, seli);
        }
        float64 sum;
        NL_REDUCE_ADD(v_f32_sel_less_f32_b(lanef, (float)K, selw, 0.0f), IDX, sum);
        const float real = t < n_real ? 1.0f : 0.0f;
        int5 oc = {0, t, 0, 0, 0};
        // A weight that is not finite must not leave this kernel, and an id the decode cannot
        // address must not either. The weight half is the measured one: a row of all +inf scores
        // gives selw = +inf and sum = +inf, so w = +inf * recip(+inf) * scale = -inf, and that
        // reached the combine. (A NaN row does NOT: the scoring path's min/max guards return the
        // non-NaN operand, so softplus makes the score finite, every lane ties, and the ids come
        // back 0..K-1 with uniform finite weights. The `cand`-stays-GONE path that would saturate
        // to INT_MAX is unreachable for NaN on this hardware; it stays here as the bound for the
        // padded lanes and for any future producer.)
        //
        // The second half: `dec` (the decode's output) is an anonymous, reused workspace tensor,
        // so a route the decode skips keeps the PREVIOUS launch's expert weights. Zeroing the
        // weight makes that product finite and multiplies it by zero, which costs nothing
        // on a step whose routes are all real (the only cost is one extra expert-0 decode per
        // padding route, and the alternative -- zeroing the same rows in the decode -- writes the
        // same bytes). The weight is zeroed with the id so a non-finite `wn` cannot survive.
        const float64 io = v_f32_sel_less_f32_b(lanef, (float)K, seli, 0.0f);
        const float64 ok = v_f32_sel_less_f32_b(io, Ef, v_f32_sel_less_f32_b(io, 0.0f, (float64)0.0f, (float64)1.0f), (float64)0.0f);
        const float64 wn = selw * nl_recip(sum + 1e-20f) * (scale * real);
        // A non-finite weight must not reach the combine, and it does not take a NaN score to make
        // one: MEASURED on the card, a row whose scores are all +inf gives selw = +inf and
        // sum = +inf, so wn = +inf * recip(+inf) * scale = -inf, and every downstream product of
        // that route is multiplied by it. (An all-NaN row does NOT do this: it routes ids 0..K-1
        // with finite 1/K * scale weights, also measured.) The bound is the codebase's own large
        // finite literal (softmax_rows.c:31); an ordered compare, so NaN fails both sides.
        const float64 finite = v_f32_sel_less_f32_b(wn, 3.4e38f, v_f32_sel_grt_f32_b(wn, -3.4e38f, (float64)1.0f, (float64)0.0f), (float64)0.0f);
        const float64 idv = v_f32_sel_eq_f32_b(ok, (float64)1.0f, io, (float64)0.0f);
        const float64 wv = v_f32_sel_eq_f32_b(ok, (float64)1.0f, v_f32_sel_eq_f32_b(finite, (float64)1.0f, wn, (float64)0.0f), (float64)0.0f);
        v_f32_st_tnsr(oc, wts, v_f32_sel_less_f32_b(lanef, (float)K, wv, 0.0f));
        v_i32_st_tnsr(oc, ids, v_convert_f32_to_i32_b(idv, SW_RHNE, 0, 1, 0));
    }
}
