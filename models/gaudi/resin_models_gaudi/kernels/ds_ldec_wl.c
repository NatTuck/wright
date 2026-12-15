// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 unified 640-key dequant producer for the ONE-SHOT attention tile: decode the mixed staging
// slab ds_gather_winlist_blk writes into a dense bf16 key slab, EXACTLY (the same arithmetic as the two
// producers it replaces, so the key slab is bit-for-bit the two-block path's):
//
//   keys 0..127   (k = m % B < 128): the 512 fp8 window latent bytes at codes[0..511, m] and the f32 scale
//                 in scales[0..3, m] -> bf16(code) * bf16(scale)   (ds_gather_win_blk's inline conversion);
//   keys 128..639: the 256 packed fp4 code bytes at codes[0..255, m] and the 32 e4m3 scale bytes at
//                 scales[0..31, m] -> fp4_to_bf16          (ds_ldec_f4's body verbatim).
//
// SEPARATE from the gather on purpose: the graph compiler SRAM-slices this compute producer feeding
// batch_gemm and overlaps TPC-dequant with MME-GEMM (the MoE mx4_decs / ds_ldec_f4 pattern). Fusing it into
// the gather was measured at -27 % (RESIN_DS41_FUSE_LDEC is dead, notes/prefill-4k-budget.md §17).
// m = k + B*q (the reshape's layout), so the branch is uniform per member.
//
// tensors: 0 codes (512, M) u8  1 scales (32, M) u8 | 2 out (512, M) bf16.
// params: B (keys a column: 640). index space: [1, M]
#include "common.h"
#include "fp4_common.h"

#define NW 128

void main(tensor codes, tensor scales, tensor out, int B)
{
    const int5 off = get_index_space_offset();
    const int5 end = get_index_space_size();
    for (int m = off[1]; m < end[1]; m++) {
        const int k = m % B;
        if (k < NW) {
            int5 cc = {0, m, 0, 0, 0};
            const bfloat256 a = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(cc, codes), SW_LINEAR);
            cc[0] = 256;
            const bfloat256 b = convert_minifloat256_to_bfloat256(v_f8_ld_tnsr_b(cc, codes), SW_LINEAR);
            int5 sc = {0, m, 0, 0, 0};
            const bf16 sv = (bf16)s_f32_ld_g((__global float*)gen_addr(sc, scales));
            int5 oc = {0, m, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, a.v1 * sv);
            oc[0] = 128;
            v_bf16_st_tnsr(oc, out, a.v2 * sv);
            oc[0] = 256;
            v_bf16_st_tnsr(oc, out, b.v1 * sv);
            oc[0] = 384;
            v_bf16_st_tnsr(oc, out, b.v2 * sv);
        } else {
            int5 cc = {0, m, 0, 0, 0};
            const uchar512 nib = v_convert_u4_to_u8_all_b(v_u8_ld_tnsr_b(cc, codes, SW_UNPACK | SW_UNPCK_4_TO_8));
            int5 sc = {0, m, 0, 0, 0};
            const uchar256 sb0 = v_u8_ld_tnsr_b(sc, scales);
            sc[0] = 16;
            const uchar256 sb1 = v_u8_ld_tnsr_b(sc, scales);
            const bfloat256 a = fp4_to_bf16_256(nib.v1, sb0);
            const bfloat256 b = fp4_to_bf16_256(nib.v2, sb1);
            int5 oc = {0, m, 0, 0, 0};
            v_bf16_st_tnsr(oc, out, a.v1);
            oc[0] = 128;
            v_bf16_st_tnsr(oc, out, a.v2);
            oc[0] = 256;
            v_bf16_st_tnsr(oc, out, b.v1);
            oc[0] = 384;
            v_bf16_st_tnsr(oc, out, b.v2);
        }
    }
}
