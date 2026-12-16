// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// MXFP4 -> FP8 for the INDEX dequant shapes: rows of INDEX_DIM = 128 elements (4 blocks of 32), one per
// key, M = C * S keys. This is mx4_dec.c's SLOTS decode (the same build_T0/build_T1/build_basef2/mask/
// sel0 arithmetic, the same per-key k = ktab[m] and the same e8m0 scale bytes) with the unit the index
// shape actually needs.
//
// WHY. mx4_dec.c's unit is 2048 elements along dim 0 (`geom_mx4`: is[0] = ceil(dim0 / 2048)). The index
// dequant is `dec (128, C * Sp)` -- dim 0 is 128 -- so every member ran a full 2048-element unit and stored
// only the first 128 rows (the store is capped at the tensor's dim 0), and loaded a 256-byte scale chunk
// for a key that has 4 scale bytes: 16x the work. Measured at 58a4c8d: index_score dequant 89 us for 2.1 MB
// out (33.5 M elements processed -> 376 GB/s of wasted elements, 24 GB/s of useful output); chain dequant
// 7.5 + 7.9 us (two bundle ops) per tile for 0.26 MB. This kernel decodes exactly 128 rows a key.
//
// LAYOUT. codes (64, M) u8 packed low nibble first, scales (4, M) u8 e8m0, ktab (M,) i32 = the per-key
// tensor scale k (the gather writes ids as the identity c + C * s, so no ids tensor is needed), out (128, M)
// fp8. Four keys' codes are 256 contiguous bytes (one load; SW_UNPACK|SW_UNPCK_4_TO_8 gives v1 = keys
// m, m+1 and v2 = keys m+2, m+3 in natural order), and a key's 128 output bytes are rows 0..127 of its
// column. A member handles 4 keys: one code load, then per pair (lanes 0..127 = key A, 128..255 = key B)
// one table build with the pair's two k's and scale bytes selected per lane, and two 128-byte stores
// (v_u8_st_tnsr_partial from lanes 0 and 128).
//
// tensors: 0 codes (64, M) u8  1 scales (4, M) u8  2 ktab (M,) i32 | 3 out (128, M) fp8
// params: none. index space: [ceil(M / 4)]
#include "common.h"
#include "mx4_common.h"
#pragma clang diagnostic ignored "-Wuninitialized"  // undef8: lanes whose contents do not matter

// the per-key (bsv, base) of mx4_dec.c's SLOTS path: bs = BS + k; offi = min(-bs, 31) when bs < 0;
// bsc = clamp(bs, 0, 255); base = (0xE0 | (bf & 0x1F)) + offi (saturating)
#define KEY_OFFI(kk) ((BS + (kk)) < 0 ? (-(BS + (kk)) < 31 ? -(BS + (kk)) : 31) : 0)
#define KEY_BSC(kk) ((BS + (kk)) < 0 ? 0 : ((BS + (kk)) > 255 ? 255 : (BS + (kk))))
#define KEY_BASE(kk) v_u8_add_b(v_u8_or_b(hi, (uchar256)0xE0), (uchar256)(unsigned char)KEY_OFFI(kk), SW_SAT)

// one key's decoded 128 bytes in lanes 0..127 (a key is 4 blocks of 32: lanes 0..31 = block 0, ...).
// The arithmetic is mx4_dec.c's: base = (0xE0 | (bf & 0x1F)) + offi; vv = sat(base + sat(scale - bsv));
// tb = shuffle(T0, vv) / shuffle_vb(T1, vv, tb, isf) & mask; out = shuffle(tb, codes | sel0).
#define SWAP_HALVES8(x) v_u8_mov_dual_group_all_b((x), 0xFFFFFFFF, 2, 3, 0, 1, WR_ALL, (x))
#define KEY_DECODE(kk, pk, ctl_in, oc_in)                                                        \
    {                                                                                            \
        const uchar256 base_ = KEY_BASE(kk);                                                     \
        const uchar256 bsv_ = (uchar256)(unsigned char)KEY_BSC(kk);                              \
        const uchar256 sc_ =                                                                     \
            v_u8_sel_eq_u8_b(blk, (uchar256)0, (uchar256)(unsigned char)((pk) & 0xFF),           \
                v_u8_sel_eq_u8_b(blk, (uchar256)1, (uchar256)(unsigned char)(((pk) >> 8) & 0xFF), \
                    v_u8_sel_eq_u8_b(blk, (uchar256)2,                                           \
                                     (uchar256)(unsigned char)(((pk) >> 16) & 0xFF),             \
                                     (uchar256)(unsigned char)(((pk) >> 24) & 0xFF))));          \
        const uchar256 vv_ = v_u8_add_b(base_, v_u8_sub_b(sc_, bsv_, SW_SAT), SW_SAT);           \
        uchar256 tb_ = v_u8_shuffle_b(T0, vv_, 0, undef8);                                       \
        tb_ = v_u8_shuffle_vb(T1, vv_, 0, tb_, isf);                                             \
        tb_ = v_u8_and_b(tb_, mask);                                                             \
        const uchar256 dec_ = v_u8_shuffle_b(tb_, v_u8_or_b((ctl_in), sel0), 0, undef8);         \
        int5 oc_ = {0, (oc_in), 0, 0, 0};                                                        \
        v_u8_st_tnsr_partial(oc_, out, dec_, 127, 0);                                            \
    }

void main(tensor codes, tensor scales, tensor ktab, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int M = get_dim_size(out, 1);
    const uchar256 lane = read_lane_id_1b_b();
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
    // the lane's 32-element block within a 128-element key: lanes 0..31 = block 0, .. 96..127 = block 3
    const uchar256 blk = v_u8_and_b(v_u8_shr_b(lane, (char256)5), (uchar256)3);
    uchar256 undef8;
    scalar_cache_reset();
    for (int j = off[0]; j < end[0]; j++) {
        const int m = j * 4;
        if (m + 3 >= M)
            break;  // M = C * S is a multiple of 4 for every index shape (C = 2048)
        // one 256-byte load = the 4 keys' 64 code bytes each; natural-order nibbles: v1 = keys m, m+1
        // (lanes 0..127 = m, 128..255 = m+1), v2 = keys m+2, m+3
        int5 cc = {0, m, 0, 0, 0};
        const uchar512 u = v_convert_u4_to_u8_all_b(
            v_u8_ld_tnsr_b(cc, codes, SW_UNPACK | SW_UNPCK_4_TO_8));
        int5 kc = {m, 0, 0, 0, 0};
        int5 sc = {0, m, 0, 0, 0};
        const int k0 = s_i32_ld_g(gen_addr(kc, ktab));
        const int p0 = s_i32_ld_g(gen_addr(sc, scales));
        kc[0] = m + 1;
        sc[1] = m + 1;
        const int k1 = s_i32_ld_g(gen_addr(kc, ktab));
        const int p1 = s_i32_ld_g(gen_addr(sc, scales));
        kc[0] = m + 2;
        sc[1] = m + 2;
        const int k2 = s_i32_ld_g(gen_addr(kc, ktab));
        const int p2 = s_i32_ld_g(gen_addr(sc, scales));
        kc[0] = m + 3;
        sc[1] = m + 3;
        const int k3 = s_i32_ld_g(gen_addr(kc, ktab));
        const int p3 = s_i32_ld_g(gen_addr(sc, scales));
        const uchar256 v1b = SWAP_HALVES8(u.v1);  // lanes 0..127 = key m+1's codes
        const uchar256 v2b = SWAP_HALVES8(u.v2);  // lanes 0..127 = key m+3's codes
        KEY_DECODE(k0, p0, u.v1, m)
        KEY_DECODE(k1, p1, v1b, m + 1)
        KEY_DECODE(k2, p2, u.v2, m + 2)
        KEY_DECODE(k3, p3, v2b, m + 3)
    }
}
