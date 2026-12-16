// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DSA index keys of one slot, fp4 KV (DeepSeek-V4.1): FUSED page-vectorized gather + dequant.
//
// This is ds_ix_gather_f4 + ds_ix_decs in ONE kernel: it reads the slot's fp4 index pages and writes the fp8
// key operand the score GEMM consumes, plus the per-key tensor scale sk = 2^k.  The staging tensors
// (codes/scales/ktab), their reshapes, the ds_ix_decs launch and its staging traffic disappear.
//
// An fp4 index page holds 128 keys: 16 code rows of 512 B (8 keys x 64 B) and one scale row (4 B e8m0 a
// key).  A member owns 8 keys (one code row, grid [1, C / 8, S]):
//   * codes: the SW_UNPACK|SW_UNPCK_4_TO_8 load of 128 code bytes gives 256 nibbles in v1 (the second 128
//     bytes of the 256-byte load are not unpacked -- measured, 0204217): keys 2i, 2i+1 are one 128-byte
//     pair, so ONE load feeds BOTH keys' decode (lanes 0..127 = key 2i, 128..255 = key 2i+1)
//   * scales: ONE 256 B load of the scale row at the 8-key group's byte offset (lanes 0..31 = the 8 keys'
//     4 bytes each); per-key maxS = two shuffles + two maxes + a broadcast; k = max(6, maxS) - 132
//   * the mx4_dec arithmetic (mx4_common.h's T0/T1/basef2/mask/sel0, ds_ix_decs.c's KEY_DECODE) per lane:
//     the pair's two keys differ only in their scale bytes (shuffled per 32-lane block), their bsv/base
//     (shuffled per 128-lane half) and their codes (the unpack)
//   * one 256-byte store writes BOTH keys' 128 fp8 rows: out is the (2 * INDEX_DIM, C / 2, S) key operand
//     (the GEMM's own layout, two keys a row), so no reshape is needed
//   * sk (C, S) f32: the 8 keys' 2^k built as little-endian bytes, one 8-lane store
// Dead keys (key >= klen, or a page of -1): codes zeroed (the table's code-0 entry is 0x00), sk = 2^-5 --
// the same bytes the gather+dequant pair wrote.
//
// tensors: 0 arena (512, PR, NB) u8  1 cmp_blocks (npages, T) i32  2 slots (8, S) i32  3 after (unread)
//          4 loff (64,) i32 | 5 keys (2 * INDEX_DIM, C / 2, S) F8  6 sk (C, S) f32
// params: page_rows (rows of a fp4 latent page = CMP_PAGE_ROWS), shared.  index space: [1, C / 8, S]
#include "common.h"
#include "mx4_common.h"
#pragma clang diagnostic ignored "-Wuninitialized"

#define KEYS 8
#define ROW(r) (r) & pm, (r) >> psh
// within the lane's own 32-byte half of its dual group: 0x80 enable | half (bit 5) | byte (0..31)
#define SH(off) v_u8_or_b(v_u8_or_b((uchar256)0x80, v_u8_and_b(lane, (uchar256)0x20)), v_u8_and_b((off), (uchar256)0x1F))

void main(tensor arena, tensor pages, tensor slots, tensor after, tensor loff, tensor keys, tensor sk,
          int page_rows, int shared)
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
    // mx4_common's per-lane decode constants (e = lane & 31)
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
    // scale-byte index of the lane's 32-element block within the pair: 4 * (lane >> 7) + ((lane >> 5) & 3)
    const uchar256 hidx = v_u8_or_b(v_u8_shl_b(v_u8_shr_b(lane, (char256)7), (char256)2), blk);
    // maxS helpers (lanes 0..31 = the 8 keys' 4 scale bytes each)
    const uchar256 sh1 = SH(v_u8_add_b(lane, (uchar256)1));
    const uchar256 sh2 = SH(v_u8_add_b(lane, (uchar256)2));
    const uchar256 shb = v_u8_or_b(v_u8_or_b((uchar256)0x80, v_u8_and_b(lane, (uchar256)0x20)),
                                   v_u8_and_b(lane, (uchar256)0x1C));
    // sk byte layout: role = lane & 3
    const uchar256 role = v_u8_and_b(lane, (uchar256)3);
    const uchar256 role2 = v_u8_sel_eq_u8_b(role, (uchar256)2, (uchar256)1, (uchar256)0);
    const uchar256 role3 = v_u8_sel_eq_u8_b(role, (uchar256)3, (uchar256)1, (uchar256)0);
    scalar_cache_reset();
    int5 lc = {0, 0, 0, 0, 0};
    const int ioff = s_i32_ld_g(gen_addr(lc, loff)) + page_rows;
    for (int s = off[2]; s < end[2]; s++) {
        int5 kc = {3, s, 0, 0, 0};
        const int key0 = s_i32_ld_g(gen_addr(kc, slots));
        kc[0] = 4;
        const int klen = s_i32_ld_g(gen_addr(kc, slots));
        kc[0] = 5;
        const int col = s_i32_ld_g(gen_addr(kc, slots));
        kc[0] = 7;
        const int pbase = s_i32_ld_g(gen_addr(kc, slots));
        for (int j = off[1]; j < end[1]; j++) {
            const int page = j / 16;         // 128 keys a page, 16 code rows of 8 keys
            const int q = j % 16;
            const int q0 = q * KEYS;
            int5 pc = {pbase + page, shared ? 0 : col, 0, 0, 0};
            const int row = s_i32_ld_g(gen_addr(pc, pages));
            const int row0 = row >= 0 ? row + ioff : -1;
            const int cnt = row0 >= 0 ? klen - key0 - page * 128 : 0;
            int live = cnt - q0;
            live = live < 0 ? 0 : (live > KEYS ? KEYS : live);
            const int c0 = j * KEYS;
            const int cp0 = c0 >> 1;         // pair index in the (2 * INDEX_DIM, C / 2, S) key operand
            // ---- scales: one 256 B load of the scale row at the group's byte offset (4 B a key)
            uchar256 sv = live > 0 ? v_u8_ld_tnsr_b((int5){4 * q0, ROW(row0 + 16), 0, 0}, arena) : zero8;
            if (live < KEYS)
                sv = v_u8_sel_less_u8_b(lane, (uchar256)(live * 4), sv, (uchar256)127);
            // ---- per-key maxS over each key's 4 scale bytes, clamped >= 6, dead -> 127
            const uchar256 m1 = v_u8_max_b(sv, v_u8_shuffle_b(sv, sh1, 0, zero8));
            const uchar256 m2 = v_u8_max_b(m1, v_u8_shuffle_b(m1, sh2, 0, zero8));
            uchar256 mx = v_u8_shuffle_b(m2, shb, 0, zero8);
            mx = v_u8_max_b(mx, (uchar256)6);
            if (live < KEYS)
                mx = v_u8_sel_less_u8_b(lane, (uchar256)(live * 4), mx, (uchar256)127);
            // ---- sk = 2^(mx - 132) as f32 bits = (mx - 5) << 23, stored for the 8 keys (lanes 0..7)
            const uchar256 exp = v_u8_sub_b(mx, (uchar256)5);
            const uchar256 skb = v_u8_sel_eq_u8_b(
                role2, (uchar256)1, v_u8_shl_b(v_u8_and_b(exp, (uchar256)1), (char256)7),
                v_u8_sel_eq_u8_b(role3, (uchar256)1, v_u8_shr_b(exp, (char256)1), zero8));
            v_f32_st_tnsr_partial((int5){c0, s, 0, 0, 0}, sk, __builtin_bit_cast(float64, skb), 7, 0);
            // ---- the 4 key pairs (2 keys a 256-byte output store)
            const uchar256 srep = BCAST_DG0(sv);
            const uchar256 mrep = BCAST_DG0(mx);
            const int ar = row0 + (q0 >> 3);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int lv0 = live - 2 * i;
                const int lv = lv0 < 0 ? 0 : (lv0 > 2 ? 2 : lv0);
                const uchar256 byte_i = (uchar256)(8 * i);
                const uchar256 mxv = v_u8_shuffle_b(
                    mrep, v_u8_or_b((uchar256)0x80, v_u8_or_b(byte_i, v_u8_shl_b(v_u8_shr_b(lane, (char256)7), (char256)2))),
                    0, zero8);
                const uchar256 sc_ = v_u8_shuffle_b(
                    srep, v_u8_or_b((uchar256)0x80, v_u8_or_b(byte_i, hidx)), 0, zero8);
                // ds_ix_decs.c's per-key bsv/base: bsi = BS + k = maxS' - 18
                const uchar256 bsv = v_u8_sel_geq_u8_b(mxv, (uchar256)18, v_u8_sub_b(mxv, (uchar256)18), (uchar256)0);
                const uchar256 offi = v_u8_sel_less_u8_b(mxv, (uchar256)18, v_u8_sub_b((uchar256)18, mxv), (uchar256)0);
                const uchar256 base = v_u8_add_b(v_u8_or_b(hi, (uchar256)0xE0), offi, SW_SAT);
                const uchar256 vv = v_u8_add_b(base, v_u8_sub_b(sc_, bsv, SW_SAT), SW_SAT);
                uchar256 tb = v_u8_shuffle_b(T0, vv, 0, zero8);
                tb = v_u8_shuffle_vb(T1, vv, 0, tb, isf);
                tb = v_u8_and_b(tb, mask);
                // the pair's 128 code bytes -> 256 nibbles in v1 (lanes 0..127 = key 2i, 128..255 = 2i+1)
                uchar256 ctl = zero8;
                if (lv > 0) {
                    ctl = v_convert_u4_to_u8_all_b(
                        v_u8_ld_tnsr_b((int5){128 * i, ROW(ar), 0, 0}, arena,
                                       SW_UNPACK | SW_UNPCK_4_TO_8)).v1;
                    if (lv < 2)
                        ctl = v_u8_sel_less_u8_b(lane, (uchar256)(lv * 128), ctl, zero8);
                }
                const uchar256 dec = v_u8_shuffle_b(tb, v_u8_or_b(ctl, sel0), 0, zero8);
                v_u8_st_tnsr((int5){0, cp0 + i, s, 0, 0}, keys, dec);
            }
        }
    }
}
