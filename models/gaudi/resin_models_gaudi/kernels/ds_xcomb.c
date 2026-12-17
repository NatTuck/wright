// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill pages, after the second batch_gemm: out = sh * shs + sum over the token's routes k with a row
// (bm[k, t] = r >= 0) of y[:, r] * 2^(C-132) [expert ids[k, t]] * hs[r] * route weight.
// tensors: 0 y (H, S) f32, or bf16 with Y16  1 c (H, E) f32  2 hs (1, S) f32  3 ids (64, T) i32
//          4 bm (64, T) i32  5 wts (64, T) f32  6 sh (H, T) f32, or bf16 with Y16  7 shs (1, T) f32
//        | 8 out (H, T) f32, or bf16 with BF16_OUT IN SIGMA ORDER (`pack_sigma(a0, a1)`: stored[2i] = row i,
//          stored[2i+1] = row 64 + i) -- the CP4 round's routed product goes straight into a bf16
//          reduce-scatter (the reference's own arithmetic: dsv41_cp4_prefill.cpp casts moe_acc f32 to bf16
//          and calls hccl reduce_scatter_bf16) and the combine reads it back with the Y16 widening, which
//          un-interleaves sigma order. NOT `cvt_bf16_lin`: that writes natural order, and the widening would
//          then un-permute an already-natural tensor (the cos -0.0135 bug, measured again on the combine's
//          own gate at rel 1.414)
// params: R.  index space: [T]
//
// Y16 (ds_xcomb_b16.c): y and sh are BF16 -- the reference's own expert output dtype (fp8_gemm
// out_dtype=BF16) -- read 128 rows at a time (a bf16 tensor load is 128 elements) and widened to f32 before the
// MAC; the sum stays f32.  The widening puts a block's even rows in v1 and its odd rows in v2, which is why the
// w2 and shared-expert weights are stored in that row order (weights.even_odd_rows): the pair comes back as the
// block's rows in natural order.
#include "common.h"

void main(tensor y, tensor c, tensor hs, tensor ids, tensor bm, tensor wts, tensor sh, tensor shs, tensor out, int R)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int E = get_dim_size(c, 1), H = get_dim_size(out, 0);
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int t = off[0]; t < end[0]; t++) {
        const float64 ss = TOKEN_SCALE(shs, t, IDX[0]);
        int rows[8], exps[8];
        float64 fs[8];
        int n = 0;
        for (int k = 0; k < R && k < 8; k++) {
            int5 ic = {k, t, 0, 0, 0};
            const int r = s_i32_ld_g(gen_addr(ic, bm));
            if (r < 0) continue;
            int e = s_i32_ld_g(gen_addr(ic, ids));
            e = e < 0 ? 0 : (e >= E ? E - 1 : e);
            int5 hc = {0, r, 0, 0, 0};
            fs[n] = s_f32_ld_g(gen_addr(ic, wts)) * lane_bcast(v_f32_ld_tnsr_b(hc, hs), 0);
            rows[n] = r;
            exps[n] = e;
            n++;
        }
        if (n == 6) {  // every route has a row: the routes unrolled
            #pragma unroll 2
#ifdef Y16
            for (int i = 0; i < H; i += 128) {
                int5 oc = {i, t, 0, 0, 0};
                const float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, sh));
                float64 a0 = sv.v1 * ss, a1 = sv.v2 * ss;
                #pragma unroll
                for (int k = 0; k < 6; k++) {
                    int5 yc = {i, rows[k], 0, 0, 0}, cc = {i, exps[k], 0, 0, 0};
                    const float128 yv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y));
                    a0 = v_f32_mac_b(yv.v1 * fs[k], v_f32_ld_tnsr_b(cc, c), a0);
                    cc[0] += 64;
                    a1 = v_f32_mac_b(yv.v2 * fs[k], v_f32_ld_tnsr_b(cc, c), a1);
                }
                oc[0] = i;
#ifdef BF16_OUT
                v_bf16_st_tnsr(oc, out, pack_sigma(a0, a1));
#else
                v_f32_st_tnsr(oc, out, a0);
                oc[0] += 64;
                v_f32_st_tnsr(oc, out, a1);
#endif
            }
#else
            for (int i = 0; i < H; i += 64) {
                int5 oc = {i, t, 0, 0, 0};
                float64 a0 = v_f32_ld_tnsr_b(oc, sh) * ss;
                #pragma unroll
                for (int k = 0; k < 6; k++) {
                    int5 yc = {i, rows[k], 0, 0, 0}, cc = {i, exps[k], 0, 0, 0};
                    a0 = v_f32_mac_b(v_f32_ld_tnsr_b(yc, y) * fs[k], v_f32_ld_tnsr_b(cc, c), a0);
                }
                v_f32_st_tnsr(oc, out, a0);
            }
#endif
            continue;
        }
#ifdef Y16
        for (int i = 0; i < H; i += 128) {
            int5 oc = {i, t, 0, 0, 0};
            const float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, sh));
            float64 a0 = sv.v1 * ss, a1 = sv.v2 * ss;
            for (int k = 0; k < n; k++) {
                int5 yc = {i, rows[k], 0, 0, 0}, cc = {i, exps[k], 0, 0, 0};
                const float128 yv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y));
                a0 = v_f32_mac_b(yv.v1 * fs[k], v_f32_ld_tnsr_b(cc, c), a0);
                cc[0] += 64;
                a1 = v_f32_mac_b(yv.v2 * fs[k], v_f32_ld_tnsr_b(cc, c), a1);
            }
            oc[0] = i;
#ifdef BF16_OUT
            v_bf16_st_tnsr(oc, out, pack_sigma(a0, a1));
#else
            v_f32_st_tnsr(oc, out, a0);
            oc[0] += 64;
            v_f32_st_tnsr(oc, out, a1);
#endif
        }
#else
        for (int i = 0; i < H; i += 64) {
            int5 oc = {i, t, 0, 0, 0};
            float64 a0 = v_f32_ld_tnsr_b(oc, sh) * ss;
            for (int k = 0; k < n; k++) {
                int5 yc = {i, rows[k], 0, 0, 0}, cc = {i, exps[k], 0, 0, 0};
                a0 = v_f32_mac_b(v_f32_ld_tnsr_b(yc, y) * fs[k], v_f32_ld_tnsr_b(cc, c), a0);
            }
            v_f32_st_tnsr(oc, out, a0);
        }
#endif
    }
}
