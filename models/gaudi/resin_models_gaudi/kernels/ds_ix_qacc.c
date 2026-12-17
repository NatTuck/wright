// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_ix_slot_acc8 for prefill slots (DeepSeek-V4.1) over bf16 head scores S (each head's product rounded to bf16,
// as the reference's bf16 einsum), with each member taking 1024 keys (16 vectors) of TQ of the slot's query tokens
// (TQ = 4: the member grid is [C / 1024, Q / 4, S], fine enough that a single-slot tile fills the 24 TPCs).
// A token's 32 head weights (w * scale * sq) are read once per member, then every vector of S is read once.
// Bit-exact with the original accumulation order (even heads and odd heads summed separately, then added).
// Per 256-byte load: set_indx + ld_tnsr + max.bf16 (relu, exact before the widen) + convert + one mac.f32 x2
// (both 64-key halves); head-outer with 4 key-pairs (512 keys, 16 f64 accumulator registers) per pass.
//   score = sk * sum_h w[h, col] * scale * sq[h + NH t, s] * relu(S[i, h + NH t])   if key0 + i < min((p + 1) / r, klen)
//   score = -inf                                                                    otherwise
// slots (8, S) i32 per slot: [group, qcol0, qpos0, key0, klen, qtok0, ratio, 0] (group -1: padding)
// tensors: 0 S (C, NH * Q, S) bf16  1 w (NH, T) f32  2 slots  3 score (K, T) f32  4 sq (NH Q, S) f32  5 sk (C, S) f32
//        | 6 sink (64, 1) i32
// params: scale. index space: [C / 1024, Q / TQ, S]; member (0, 0, 0) writes the sink. NH = 32.
#include "common.h"

#define NINF (-3.0e38f)
#define NH 32
#define TQ 4  // tokens per member (the index space's second axis is Q / TQ)
#define NB 16

#ifdef SCORE_OUT
void main(tensor S, tensor w, tensor slots, tensor sq, tensor sk, tensor sink, tensor score, float scale)
#else
void main(tensor S, tensor w, tensor slots, tensor score, tensor sq, tensor sk, tensor sink, float scale)
#endif
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    scalar_cache_reset();
    for (int s = off[2]; s < end[2]; s++) {
        int5 fc = {0, s, 0, 0, 0};
        if (s_i32_ld_g(gen_addr(fc, slots)) < 0)
            continue;
        fc[0] = 2;
        const int qpos0 = s_i32_ld_g(gen_addr(fc, slots));
        fc[0] = 3;
        const int key0 = s_i32_ld_g(gen_addr(fc, slots));
        fc[0] = 4;
        const int klen = s_i32_ld_g(gen_addr(fc, slots));
        fc[0] = 5;
        const int tok0 = s_i32_ld_g(gen_addr(fc, slots));
        fc[0] = 6;
        int ratio = s_i32_ld_g(gen_addr(fc, slots));
        ratio = ratio > 0 ? ratio : 1;
        for (int g = off[0]; g < end[0]; g++) {
            for (int tq = off[1]; tq < end[1]; tq++)
                for (int t = TQ * tq; t < TQ * tq + TQ; t++) {
                    const int col = tok0 + t;
                    const int seen = (qpos0 + t + 1) / ratio;
                    const int lim = seen < klen ? seen : klen;
                    // HEAD-OUTER, bit-exact with the original accumulation order: per 64-key vector two
                    // accumulators, even heads (h = 0, 2, ..) and odd heads (h = 1, 3, ..), each summed in
                    // increasing h order and combined as (even + odd) before the key scale -- the original
                    // kernel's order. 512 keys (4 key-pairs = 16 f64 registers) per pass, two passes per
                    // group. Per 256-byte load: set_indx + ld_tnsr + max.bf16 (the relu, exact before the
                    // widen) + convert + one mac.f32 x2 (both 64-key halves in one instruction).
                    int5 sc = {64 * NB * g, NH * t, s, 0, 0};
                    #pragma unroll 1
                    for (int p = 0; p < 2; p++) {
                        float128 ae[NB / 4], ao[NB / 4];  // even-head and odd-head sums, 4 pairs (512 keys)
                        #pragma unroll
                        for (int j = 0; j < NB / 4; j++) {
                            ae[j] = (float128){0.0f, 0.0f};
                            ao[j] = (float128){0.0f, 0.0f};
                        }
                        #pragma unroll 2
                        for (int h = 0; h < NH; h += 2) {  // even heads
                            int5 wc = {h, col, 0, 0, 0};
                            int5 qc = {h + NH * t, s, 0, 0, 0};
                            const float wh =
                                s_f32_ld_g(gen_addr(wc, w)) * scale * s_f32_ld_g(gen_addr(qc, sq));
                            sc[1] = h + NH * t;
                            #pragma unroll
                            for (int j = 0; j < NB / 4; j++) {
                                sc[0] = 64 * (NB * g + p * (NB / 2) + 2 * j);
                                const bfloat128 raw = v_bf16_ld_tnsr_b(sc, S);
                                const float128 x = convert_bfloat128_to_float128(
                                    v_bf16_max_b(raw, (bfloat128)0), SW_LINEAR);
                                ae[j] = v_f32_mac_x2_svv_b(wh, x.v1, x.v2, ae[j]);
                            }
                        }
                        #pragma unroll 2
                        for (int h = 1; h < NH; h += 2) {  // odd heads
                            int5 wc = {h, col, 0, 0, 0};
                            int5 qc = {h + NH * t, s, 0, 0, 0};
                            const float wh =
                                s_f32_ld_g(gen_addr(wc, w)) * scale * s_f32_ld_g(gen_addr(qc, sq));
                            sc[1] = h + NH * t;
                            #pragma unroll
                            for (int j = 0; j < NB / 4; j++) {
                                sc[0] = 64 * (NB * g + p * (NB / 2) + 2 * j);
                                const bfloat128 raw = v_bf16_ld_tnsr_b(sc, S);
                                const float128 x = convert_bfloat128_to_float128(
                                    v_bf16_max_b(raw, (bfloat128)0), SW_LINEAR);
                                ao[j] = v_f32_mac_x2_svv_b(wh, x.v1, x.v2, ao[j]);
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < NB / 4; j++) {
                            const int b = NB * g + p * (NB / 2) + 2 * j;
                            int5 kc = {64 * b, s, 0, 0, 0};
                            int5 oc = {key0 + 64 * b, col, 0, 0, 0};
                            const float64 key = lanef + (float)(key0 + 64 * b);
                            v_f32_st_tnsr(oc, score,
                                          v_f32_sel_less_f32_b(
                                              key, (float)lim,
                                              (ae[j].v1 + ao[j].v1) * v_f32_ld_tnsr_b(kc, sk), NINF));
                            kc[0] = 64 * (b + 1);
                            oc[0] = key0 + 64 * (b + 1);
                            v_f32_st_tnsr(oc, score,
                                          v_f32_sel_less_f32_b(
                                              key + 64.0f, (float)lim,
                                              (ae[j].v2 + ao[j].v2) * v_f32_ld_tnsr_b(kc, sk), NINF));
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
