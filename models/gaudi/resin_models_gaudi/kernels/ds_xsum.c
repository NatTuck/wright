// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Routed experts, after the second batch_gemm: out = sh * shs + sum_k y[:, t*R+k] * 2^(C-132) * hs * route weight
// (shs: the shared expert's FP8 activation scale per token; ones for a bf16 shared expert).
// tensors: 0 y (H, 1, S) f32, or bf16 with Y16  1 c (H, E) f32  2 hs (1, S) f32  3 ids (64, T) i32
//          4 wts (64, T) f32  5 sh (H, T) f32, or bf16 with Y16  6 shs (1, T) f32 | 7 out (H, T) f32
// params: R.  index space: [H/128, T]
//
// THE `y` ARMS (all inside Y16, which makes `sh` bf16 in its even_odd_rows order):
//   (default)  y bf16 in even_odd_rows order -- the products as the fp8 gemm writes them
//   Y32        y f32, natural order -- the CP4 round's routed product after a f32 reduce-scatter
//   Y16N       y bf16, natural order -- the CP4 round's routed product after a BF16 reduce-scatter
//              (the reference's own arithmetic)
//
// Y16 (ds_xsum_b16.c): y and sh are BF16 -- the reference's own expert output dtype (fp8_gemm
// out_dtype=BF16) -- read 128 rows at a time (a bf16 tensor load is 128 elements) and widened to f32 before the
// MAC; the sum stays f32.  The widening puts a block's even rows in v1 and its odd rows in v2, which is why the
// w2 and shared-expert weights are stored in that row order (weights.even_odd_rows): the pair comes back as the
// block's rows in natural order.
#include "common.h"

void main(tensor y, tensor c, tensor hs, tensor ids, tensor wts, tensor sh, tensor shs, tensor out, int R)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int E = get_dim_size(c, 1);
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int t = off[1]; t < end[1]; t++)
        for (int b = off[0]; b < end[0]; b++) {
            const float64 ss = TOKEN_SCALE(shs, t, IDX[0]);
#ifdef Y16
            int5 oc = {128 * b, t, 0, 0, 0};
            const float128 sv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, sh));
            float64 a0 = sv.v1 * ss, a1 = sv.v2 * ss;
            for (int k = 0; k < R; k++) {
                const int s = t * R + k;
                int5 ic = {k, t, 0, 0, 0}, hc = {0, s, 0, 0, 0};
                int e = s_i32_ld_g(gen_addr(ic, ids));
                e = e < 0 ? 0 : (e >= E ? E - 1 : e);
                const float f = s_f32_ld_g(gen_addr(ic, wts)) * s_f32_ld_g(gen_addr(hc, hs));
                int5 yc = {128 * b, 0, s, 0, 0}, cc = {128 * b, e, 0, 0, 0};
#ifdef Y16N
                // THE ROUTED PRODUCT IS BF16 IN NATURAL ROW ORDER (a bf16 reduce-scatter: the CP4 round's
                // `moe_recv`). The Y16 widening below splits a bf16 load into even/odd lanes -- the inverse
                // of the `even_odd_rows` permutation the WEIGHTS are stored in -- so it would scramble a
                // natural-order bf16 tensor (the cos -0.0135 bug the Y32 comment records). SW_LINEAR maps
                // lane i to lane i instead.
                const float128 yv =
                    convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(yc, y), SW_LINEAR);
#elif defined(Y32)
                // THE ROUTED PRODUCT IS F32 AND ALREADY IN NATURAL ROW ORDER. `ds_xcomb` writes its output
                // through `v_f32_st_tnsr` in natural order (it un-permutes `y2`), and the reduce-scatter and
                // the f32->bf16 cast preserve that, so the bf16 widening below would un-permute it a SECOND
                // time and leave the routed term row-scrambled against `sh`, which still needs the split
                // load. Measured on the round at L0 (token 1023): the host's own operands give
                // |routed + shared| 11.4159 with cos(routed, shared) +0.26, while the round produced 10.1624
                // with cos -0.0135 -- the same two norms, no cross term. Reading `y` as f32 also drops a
                // bf16 rounding and the caller's cast launch.
                float128 yv;
                yv.v1 = v_f32_ld_tnsr_b(yc, y);
                yc[0] += 64;
                yv.v2 = v_f32_ld_tnsr_b(yc, y);
#else
                const float128 yv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y));
#endif
                a0 = v_f32_mac_b(yv.v1 * f, v_f32_ld_tnsr_b(cc, c), a0);
                cc[0] += 64;
                a1 = v_f32_mac_b(yv.v2 * f, v_f32_ld_tnsr_b(cc, c), a1);
            }
            oc[0] = 128 * b;
            v_f32_st_tnsr(oc, out, a0);
            oc[0] += 64;
            v_f32_st_tnsr(oc, out, a1);
#else
            int5 oc = {128 * b, t, 0, 0, 0};
            float64 a0 = v_f32_ld_tnsr_b(oc, sh) * ss;
            oc[0] += 64;
            float64 a1 = v_f32_ld_tnsr_b(oc, sh) * ss;
            for (int k = 0; k < R; k++) {
                const int s = t * R + k;
                int5 ic = {k, t, 0, 0, 0}, hc = {0, s, 0, 0, 0};
                int e = s_i32_ld_g(gen_addr(ic, ids));
                e = e < 0 ? 0 : (e >= E ? E - 1 : e);
                const float f = s_f32_ld_g(gen_addr(ic, wts)) * s_f32_ld_g(gen_addr(hc, hs));
                int5 yc = {128 * b, 0, s, 0, 0}, cc = {128 * b, e, 0, 0, 0};
                a0 = v_f32_mac_b(v_f32_ld_tnsr_b(yc, y) * f, v_f32_ld_tnsr_b(cc, c), a0);
                yc[0] += 64; cc[0] += 64;
                a1 = v_f32_mac_b(v_f32_ld_tnsr_b(yc, y) * f, v_f32_ld_tnsr_b(cc, c), a1);
            }
            oc[0] = 128 * b;
            v_f32_st_tnsr(oc, out, a0);
            oc[0] += 64;
            v_f32_st_tnsr(oc, out, a1);
#endif
        }
}
