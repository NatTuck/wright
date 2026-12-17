// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DSA index keys of one slot's CANDIDATE entries, fp4 KV (DeepSeek-V4.1): FUSED page-vectorized gather +
// dequant, the candidate path's ds_ix_keys_f4.
//
// The sparse decode arm scores each column's candidate entries: the candidate source's top cand_list blocks
// of 8 (cand_list/cand_slots), gathered into the compact staging the score GEMM consumes, with each entry's
// real position (cpos).  This is ds_ix_keys_f4's body over the candidate blocks: a member owns ONE block
// (8 keys, grid [1, C / 8, S]):
//   * the block's index P = cand[u, c] is a NATURAL block index (ds_ix_bmax_nat): its keys are positions
//     8P .. 8P+7, i.e. page P >> 4, row (P & 15) of the fp4 index page
//   * its 8 keys' codes are one 512-byte row: 4 SW_UNPACK|SW_UNPCK_4_TO_8 loads of 128 code bytes give the
//     256 nibbles of each key pair in v1 (lanes 0..127 key 2i, 128..255 key 2i+1)
//   * its 8 keys' scales are 32 contiguous bytes at byte offset 32 * (P & 15) of the page's scale row
//   * the decode is ds_ix_keys_f4's (mx4_common's T0/T1/mask/sel0 with the pair's scale bytes and bsv/base
//     from the replicated scale vector), one 256-byte store per key pair into the GEMM's own key operand
//     (2 * INDEX_DIM, C / 2, S), sk stored 8 lanes
//   * cpos[key0 + 8j .. +7] = 8P + e, the entry's position
// Blocks past the column's count (u >= cslots[4, c]) gather block 0's keys at positions 0..7, as
// ix_cgather_f4 did (the sparse arm's ix_visc is kc, so with sparse on the list is full; padding slots are
// skipped).
//
// tensors: 0 arena (512, PR, NB) u8  1 cand (KB, T) i32  2 cslots (8, T) i32  3 blocks (P, T) i32
//          4 loff (64,) i32  5 slots (8, S) i32  6 after (unread)
//        | 7 keys (2 * INDEX_DIM, C / 2, S) F8  8 sk (C, S) f32  9 cpos (KC, T) i32
// params: page_rows (rows of a fp4 latent page = CMP_PAGE_ROWS), shared.  index space: [1, C / 8, S]
#include "common.h"
#include "mx4_common.h"
#pragma clang diagnostic ignored "-Wuninitialized"

#define KEYS 8
#define ROW(r) (r) & pm, (r) >> psh
#define SH(off) v_u8_or_b(v_u8_or_b((uchar256)0x80, v_u8_and_b(lane, (uchar256)0x20)), v_u8_and_b((off), (uchar256)0x1F))

void main(tensor arena, tensor cand, tensor cslots, tensor blocks, tensor loff, tensor slots, tensor after,
          tensor keys, tensor sk, tensor cpos, int page_rows, int shared)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int PR = get_dim_size(arena, 1);
    const int C = get_dim_size(keys, 1) * 2;  // keys is (2 * INDEX_DIM, C / 2, S)
    int psh = 0;
    while ((1 << psh) < PR)
        psh++;
    const int pm = PR - 1;
    const uchar256 zero8 = 0;
    const uchar256 lane = read_lane_id_1b_b();
    const int64 lane4 = (int64)read_lane_id_4b_b();
    const uchar256 e = v_u8_and_b(lane, MASK32);
    const uchar256 T0 = build_T0(e);
    const uchar256 T1 = build_T1(e);
    const uchar256 bf = build_basef2(e);
    const bool256 isf = v_u8_cmp_eq_b(v_u8_and_b(bf, (uchar256)0x20), (uchar256)0x20);
    const uchar256 hi = v_u8_and_b(bf, (uchar256)0x1F);
    const uchar256 e15 = v_u8_and_b(e, (uchar256)15);
    const uchar256 mask = v_u8_sel_eq_u8_b(v_u8_and_b(e15, (uchar256)7), (uchar256)0, (uchar256)0,
                          v_u8_sel_grt_u8_b(e15, (uchar256)8, (uchar256)0xFF, (uchar256)0x7F));
    const uchar256 sel0 = v_u8_or_b(v_u8_and_b(lane, (uchar256)0x20), (uchar256)0x80);
    const uchar256 blk = v_u8_and_b(v_u8_shr_b(lane, (char256)5), (uchar256)3);
    const uchar256 hidx = v_u8_or_b(v_u8_shl_b(v_u8_shr_b(lane, (char256)7), (char256)2), blk);
    const uchar256 sh1 = SH(v_u8_add_b(lane, (uchar256)1));
    const uchar256 sh2 = SH(v_u8_add_b(lane, (uchar256)2));
    const uchar256 shb = v_u8_or_b(v_u8_or_b((uchar256)0x80, v_u8_and_b(lane, (uchar256)0x20)),
                                   v_u8_and_b(lane, (uchar256)0x1C));
    const uchar256 role = v_u8_and_b(lane, (uchar256)3);
    const uchar256 role2 = v_u8_sel_eq_u8_b(role, (uchar256)2, (uchar256)1, (uchar256)0);
    const uchar256 role3 = v_u8_sel_eq_u8_b(role, (uchar256)3, (uchar256)1, (uchar256)0);
    scalar_cache_reset();
    int5 lc = {0, 0, 0, 0, 0};
    const int ioff = s_i32_ld_g(gen_addr(lc, loff)) + page_rows;
    for (int s = off[2]; s < end[2]; s++) {
        int5 sc0 = {0, s, 0, 0, 0};
        if (s_i32_ld_g(gen_addr(sc0, slots)) < 0)  // padding slot
            continue;
        int5 kc = {3, s, 0, 0, 0};
        const int key0 = s_i32_ld_g(gen_addr(kc, slots));
        kc[0] = 5;
        const int col = s_i32_ld_g(gen_addr(kc, slots));
        int5 nc = {4, col, 0, 0, 0};
        const int n = s_i32_ld_g(gen_addr(nc, cslots));
        for (int j = off[1]; j < end[1]; j++) {
            const int u = (key0 >> 3) + j;           // the block's index in the column's candidate list
            int5 cc = {u < n ? u : 0, col, 0, 0, 0};
            const int P = s_i32_ld_g(gen_addr(cc, cand));
            const int p0 = 8 * P;                    // the block's first key position
            const int page = p0 >> 7;
            const int row_in_page = (p0 & 127) >> 3;
            int5 bc = {page, shared ? 0 : col, 0, 0, 0};
            const int r0 = s_i32_ld_g(gen_addr(bc, blocks)) + ioff;
            const int ar = r0 + row_in_page;
            const int c0 = j * KEYS;
            const int cp0 = j * (KEYS / 2);
            // ---- scales: the block's 8 keys' 4 bytes each are 32 contiguous bytes at 32 * row_in_page
            const uchar256 sv = v_u8_ld_tnsr_b((int5){32 * row_in_page, ROW(r0 + 16), 0, 0}, arena);
            const uchar256 m1 = v_u8_max_b(sv, v_u8_shuffle_b(sv, sh1, 0, zero8));
            const uchar256 m2 = v_u8_max_b(m1, v_u8_shuffle_b(m1, sh2, 0, zero8));
            uchar256 mx = v_u8_shuffle_b(m2, shb, 0, zero8);
            mx = v_u8_max_b(mx, (uchar256)6);
            const uchar256 exp = v_u8_sub_b(mx, (uchar256)5);
            const uchar256 skb = v_u8_sel_eq_u8_b(
                role2, (uchar256)1, v_u8_shl_b(v_u8_and_b(exp, (uchar256)1), (char256)7),
                v_u8_sel_eq_u8_b(role3, (uchar256)1, v_u8_shr_b(exp, (char256)1), zero8));
            v_f32_st_tnsr_partial((int5){c0, s, 0, 0, 0}, sk, __builtin_bit_cast(float64, skb), 7, 0);
            const uchar256 srep = BCAST_DG0(sv);
            const uchar256 mrep = BCAST_DG0(mx);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const uchar256 byte_i = (uchar256)(8 * i);
                const uchar256 mxv = v_u8_shuffle_b(
                    mrep, v_u8_or_b((uchar256)0x80, v_u8_or_b(byte_i, v_u8_shl_b(v_u8_shr_b(lane, (char256)7), (char256)2))),
                    0, zero8);
                const uchar256 sc_ = v_u8_shuffle_b(
                    srep, v_u8_or_b((uchar256)0x80, v_u8_or_b(byte_i, hidx)), 0, zero8);
                const uchar256 bsv = v_u8_sel_geq_u8_b(mxv, (uchar256)18, v_u8_sub_b(mxv, (uchar256)18), (uchar256)0);
                const uchar256 offi = v_u8_sel_less_u8_b(mxv, (uchar256)18, v_u8_sub_b((uchar256)18, mxv), (uchar256)0);
                const uchar256 base = v_u8_add_b(v_u8_or_b(hi, (uchar256)0xE0), offi, SW_SAT);
                const uchar256 vv = v_u8_add_b(base, v_u8_sub_b(sc_, bsv, SW_SAT), SW_SAT);
                uchar256 tb = v_u8_shuffle_b(T0, vv, 0, zero8);
                tb = v_u8_shuffle_vb(T1, vv, 0, tb, isf);
                tb = v_u8_and_b(tb, mask);
                const uchar256 ctl = v_convert_u4_to_u8_all_b(
                    v_u8_ld_tnsr_b((int5){128 * i, ROW(ar), 0, 0}, arena, SW_UNPACK | SW_UNPCK_4_TO_8)).v1;
                const uchar256 dec = v_u8_shuffle_b(tb, v_u8_or_b(ctl, sel0), 0, zero8);
                v_u8_st_tnsr((int5){0, cp0 + i, s, 0, 0}, keys, dec);
            }
            // ---- cpos: the 8 entries' positions 8P .. 8P+7 at key0 + 8j
            int64 pv = 0;
            #pragma unroll
            for (int k = 0; k < 8; k++)
                pv = v_i32_sel_eq_i32_b(lane4, (int64)k, (int64)(p0 + k), pv);
            v_i32_st_tnsr_partial((int5){key0 + c0, col, 0, 0, 0}, cpos, pv, 7, 0);
        }
    }
}
