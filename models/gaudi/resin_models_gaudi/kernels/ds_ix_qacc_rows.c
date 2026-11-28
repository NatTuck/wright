// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_ix_qacc_tile for the ROW-CHUNKED arm: one score slab S (C, NH*R, 1) bf16 for a key tile, produced from
// the shared ix_keys buffer by ONE batch_gemm over the chunk's R columns, head-reduced here into the tile's
// slice of the chunk's (kvis, R) f32 slab.
//
// Differences from ds_ix_qacc_tile, all forced by the chunk's geometry:
//   * the columns are the chunk's own: col = t (0 .. R-1), addressed into the WHOLE (NH, T) weight slab at
//     t0 + t -- t0 is a param (the chunk's first column), so ix_w is bound whole, no gather;
//   * the per-column visibility is the selection's own: lim = min(vis[t], klen) from the chunk's ix_vis
//     (R,) -- no position/ratio arithmetic, so the slot record's lanes 1, 2, 5 are not read;
//   * sq is the chunk's q-scale in the SAME head-major order ix_q8rows writes q8 (column h*R + r), so
//     wt[h] reads sq[h*R + t];
//   * the slot record supplies only key0 / klen (lanes 3, 4): the tile's key range in the slab.
//
// guid: rg_ds_ix_qacc_rows_f32. tensors: 0 S (C, NH*R, 1) bf16  1 w (NH, T) f32  2 slots (8, 1) i32
//        3 sq (NH*R,) f32  4 sk (C,) f32  5 vis (R,) i32 | 6 sink (64, 1) i32  7 score (C, R) f32
// params: scale, t0. index space: [C/1024, ceil(R/8), 1]. NH = 32.
#include "common.h"
#define NINF (-3.0e38f)
#define NH 32
#define TQ 8
#define NB 16

void main(tensor S, tensor w, tensor slots, tensor sq, tensor sk, tensor vis, tensor sink, tensor score,
          float scale, int t0)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int R = get_dim_size(score, 1);
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    scalar_cache_reset();
    {
        int5 fc = {3, 0, 0, 0, 0};
        const int key0 = s_i32_ld_g(gen_addr(fc, slots));
        fc[0] = 4;
        const int klen = s_i32_ld_g(gen_addr(fc, slots));
        for (int g = off[0]; g < end[0]; g++) {
            for (int tq = off[1]; tq < end[1]; tq++)
                for (int t = TQ * tq; t < TQ * tq + TQ && t < R; t++) {
                    int5 vc = {t, 0, 0, 0, 0};
                    const int seen = s_i32_ld_g(gen_addr(vc, vis));
                    const int lim = seen < klen ? seen : klen;
                    const int col = t0 + t;
                    float wt[NH];
                    #pragma unroll
                    for (int h = 0; h < NH; h++) {
                        int5 wc = {h, col, 0, 0, 0};
                        int5 qc = {h * R + t, 0, 0, 0, 0};
                        wt[h] = s_f32_ld_g(gen_addr(wc, w)) * scale * s_f32_ld_g(gen_addr(qc, sq));
                    }
                    #pragma unroll 1
                    for (int j = 0; j < NB; j += 2) {
                        const int b = NB * g + j;
                        float64 a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
                        int5 sc = {64 * b, 0, 0, 0, 0};
                        #pragma unroll
                        for (int h = 0; h < NH; h += 2) {
                            sc[1] = h * R + t;
                            float128 x = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(sc, S), SW_LINEAR);
                            a0 = v_f32_mac_b(v_f32_max_b(x.v1, 0.0f), wt[h], a0);
                            c0 = v_f32_mac_b(v_f32_max_b(x.v2, 0.0f), wt[h], c0);
                            sc[1] = (h + 1) * R + t;
                            x = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(sc, S), SW_LINEAR);
                            a1 = v_f32_mac_b(v_f32_max_b(x.v1, 0.0f), wt[h + 1], a1);
                            c1 = v_f32_mac_b(v_f32_max_b(x.v2, 0.0f), wt[h + 1], c1);
                        }
                        #pragma unroll
                        for (int u = 0; u < 2; u++) {
                            int5 kc = {64 * (b + u), 0, 0, 0, 0};
                            const float64 acc = (u ? c0 + c1 : a0 + a1) * v_f32_ld_tnsr_b(kc, sk);
                            const float64 key = lanef + (float)(key0 + 64 * (b + u));
                            int5 oc = {key0 + 64 * (b + u), t, 0, 0, 0};
                            v_f32_st_tnsr(oc, score, v_f32_sel_less_f32_b(key, (float)lim, acc, NINF));
                        }
                    }
                }
        }
    }
    if (off[0] == 0 && off[1] == 0 && off[2] == 0) {
        int5 zc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(zc, sink, (int64)1);
    }
}
