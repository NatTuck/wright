// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_xact_lin_b16 for PREFILL PAGES at the 4-rank width (w = 576 = 512 + a 64-row tail, BF16 product,
// natural-order fp8, power-of-two scales): one member per page, the page's expert scales hoisted once, and
// the row work a compile-time-unrolled chain of 4 x 128-row blocks so the loads and the SwiGLU/exp chains of
// different blocks interleave instead of serialising behind a runtime loop bound.
//
// WHY THIS EXISTS. `ds_xact_lin_b16` runs the same math with `w0` and `t` as runtime arguments, so its row
// loop cannot unroll, the per-row scales are 16 DRAM loads inside the dependency chain of every member, and
// the 2*w0 rows of h round-trip through a `__local__` array. The device trace puts it at 64.4 ms of a round's
// 693 ms union (9.3 %, the second-largest TPC node) while its own floors are 0.22 ms (bundles) and 0.09 ms
// (bytes) a launch -- i.e. it is latency-bound, not work-bound. This kernel is the same arithmetic with the
// geometry known at build time and the scales hoisted per page (128 members), which is what `ds_xact_pg` does
// for the 8-rank width (w = 288).
//
// SAME VALUES AS ds_xact_lin_b16, BIT FOR BIT: the same y loads (128 bf16 rows from a multiple of 128,
// widened with the loader's even/odd split -- see `ld_y` in ds_xact.c), the same per-row scale indices
// (c[i], c[i + 64] for the two halves of a block, c[2 w0] / c[2 w0 + t] for the tail), the same nl_silus and
// clamps, the same `pack_nat128` pair packer (which turns the even/odd split back into natural row order) and
// the same POW2 token scale. The max over a member's rows is order-independent.
//
// tensors: 0 y (2w, 1, S) bf16 [gate 0..512 | up 0..512 | gate 512..576 | up 512..576]  1 c (2w, E) f32
//          2 sx (1, S) f32  3 pe (P,) i32 | 4 hq (w, 1, S) fp8  5 hs (1, S) f32
// params: lim, psh.  index space: [P]  (one member per page -- `ds_xact_pg`'s geometry, input 3)
#define LIM  // before common.h: it selects the clamped CLAMP_G / CLAMP_U
#define POW2
#include "common.h"

#define W0 512
#define TL 64
#define NB 4  // 128-row blocks in the main part: NB * 128 == W0

// the page expert's row scales, hoisted: [2 b] = c[128 b], [2 b + 1] = c[128 b + 64] (the two halves the Y16
// even/odd widening reads), and [2 NB] the tail pair's. Written once a page, read by all its members.
__local__ float64 CG[2 * NB + 1];
__local__ float64 CU[2 * NB + 1];

// 128 consecutive rows of y from dim0 index i, widened: rows i, i+2, .. in v1, the odd rows in v2 (the
// loader's order -- see ds_xact.c).
static inline float128 ld_y(tensor y, int i, int s)
{
    int5 c = {i, 0, s, 0, 0};
    return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, y));
}

// one member (page row r, its token scale XS): the slot's whole h in registers, its token scale, its store
#define MEMBER(r, XS) \
    { \
        float64 h_[2 * NB + 2]; \
        float64 am_ = 0.0f; \
        _Pragma("unroll") for (int b_ = 0; b_ < NB; b_++) { \
            const float128 g_ = ld_y(y, 128 * b_, (r)); \
            const float128 u_ = ld_y(y, W0 + 128 * b_, (r)); \
            const float64 h0_ = nl_silus(CLAMP_G(g_.v1 * CG[2 * b_] * (XS))) \
                              * CLAMP_U(u_.v1 * CU[2 * b_] * (XS)); \
            const float64 h1_ = nl_silus(CLAMP_G(g_.v2 * CG[2 * b_ + 1] * (XS))) \
                              * CLAMP_U(u_.v2 * CU[2 * b_ + 1] * (XS)); \
            h_[2 * b_] = h0_; \
            h_[2 * b_ + 1] = h1_; \
            am_ = v_f32_max_b(am_, v_f32_max_b(v_f32_abs_b(h0_), v_f32_abs_b(h1_))); \
        } \
        { \
            const float128 tp_ = ld_y(y, 2 * W0, (r)); \
            const float64 m_ = v_f32_sel_less_f32_b(lanef, (float)(TL / 2), 1.0f, 0.0f); \
            const float64 h0_ = nl_silus(CLAMP_G(tp_.v1 * CG[2 * NB] * (XS))) \
                              * CLAMP_U(SWAP_HALVES(tp_.v1) * CU[2 * NB] * (XS)) * m_; \
            const float64 h1_ = nl_silus(CLAMP_G(tp_.v2 * CG[2 * NB] * (XS))) \
                              * CLAMP_U(SWAP_HALVES(tp_.v2) * CU[2 * NB] * (XS)) * m_; \
            h_[2 * NB] = h0_; \
            h_[2 * NB + 1] = h1_; \
            am_ = v_f32_max_b(am_, v_f32_max_b(v_f32_abs_b(h0_), v_f32_abs_b(h1_))); \
        } \
        float64 am2_; \
        NL_REDUCE_MAX(am_, IDX, am2_); \
        const float64 sc_ = token_scale(am2_); \
        const float64 inv_ = token_inv(sc_); \
        int5 qc_ = {0, 0, (r), 0, 0}; \
        _Pragma("unroll") for (int q_ = 0; q_ < NB; q_++) { \
            qc_[0] = 128 * q_; \
            v_f8_st_tnsr_partial(qc_, hq, \
                pack_nat128(h_[2 * q_] * inv_, h_[2 * q_ + 1] * inv_), 127, 0); \
        } \
        qc_[0] = W0; \
        v_f8_st_tnsr_partial(qc_, hq, \
            pack_nat128(h_[2 * NB] * inv_, h_[2 * NB + 1] * inv_), TL - 1, 0); \
        STORE_TOKEN_SCALE(hs, (r), sc_) \
    }

void main(tensor y, tensor c, tensor sx, tensor pe, tensor hq, tensor hs, float lim, int psh)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int E = get_dim_size(c, 1), PS = 1 << psh;
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int p = off[0]; p < end[0]; p++) {
        int5 pc = {p, 0, 0, 0, 0};
        int e = s_i32_ld_g(gen_addr(pc, pe));
        if (e < 0)
            continue;
        e = e >= E ? E - 1 : e;
        #pragma unroll
        for (int b = 0; b < NB; b++) {
            int5 cc = {128 * b, e, 0, 0, 0};
            CG[2 * b] = v_f32_ld_tnsr_b(cc, c);
            cc[0] = 128 * b + 64;
            CG[2 * b + 1] = v_f32_ld_tnsr_b(cc, c);
            cc[0] = W0 + 128 * b;
            CU[2 * b] = v_f32_ld_tnsr_b(cc, c);
            cc[0] = W0 + 128 * b + 64;
            CU[2 * b + 1] = v_f32_ld_tnsr_b(cc, c);
        }
        {
            int5 cc = {2 * W0, e, 0, 0, 0};
            CG[2 * NB] = v_f32_ld_tnsr_b(cc, c);
            cc[0] = 2 * W0 + TL;
            CU[2 * NB] = v_f32_ld_tnsr_b(cc, c);
        }
        for (int i = 0; i < PS; i++) {
            const int r = PS * p + i;
            int5 xc = {0, r, 0, 0, 0};
            const float xs = s_f32_ld_g(gen_addr(xc, sx));
            if (xs == 0.0f)
                continue;
            MEMBER(r, xs)
        }
    }
}
