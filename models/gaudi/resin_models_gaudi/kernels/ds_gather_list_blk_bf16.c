// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 fp4 listed-latent BLOCK gather WITH the dequant fused (D=512): one key-block of B listed
// compressed latents for a query-tile of Q columns, written as BF16 keys instead of an fp4 staging slab.
//
// ds_gather_list_blk_f4 + ds_ldec_f4 in one kernel. The f4 gather already loads BOTH the 256 packed code
// bytes and the 32 e4m3 scale bytes of every (key, column) -- the dequant's entire input is in registers --
// so the separate ldec pass was re-reading what the gather had just written. Fusing them
//   * removes the codes/scales round-trip (94 MB of the ~640 MB a launch moves at Q=256), and
//   * collapses two launches into one per block, so per the TPC model (intra-TPC time is MAX(ALU, memory),
//     not a sum) the dequant's ALU hides under the gather's memory latency instead of adding to it.
//
// EXACTNESS: bit-for-bit the same chain ds_ldec_f4 runs -- e2m1_to_fp8 -> convert_minifloat256_to_bfloat256
// -> e4m3_scale_to_bf16 -> mul_scale128 -- on the same bytes, so the gate is `fused == codes+scales
// dequantized` with ZERO tolerance (not an fp4 tolerance). fp4_to_bf16_256 consumes 16 scale bytes per call,
// which is why the scales are loaded twice, at offset 0 and offset 16, exactly as ds_ldec_f4 does; no
// lane-shift intrinsic is needed.
//
// Key k of column s is position list[b0*B+k, s] of column s's sequence: block row blocks[p>>7, s] + latent
// offset, entry p&127. Keys at/past the column's count (slots[4, s]) are zeros. A fp4 latent page holds 128
// entries: 256B codes (2/row, rows 0..63) + 32B e4m3 scales (8/row, rows 64..79).
//
// tensors: 0 arena (512, PR, NB) u8  1 list (C, T) i32  2 blocks (P, T) i32  3 loff (64,) i32
//          4 slots (8, T) i32 (ix_lslots)  5 tile_off (1,) i32  6 after (unread)
//        | 7 ks (512, B, Q) bf16  8 idx (B, Q) i32 (source key index, -1 = invalid)
// params: b0 (key-block index), B (keys/block), Q (tile columns). index space: [1, B/16, Q]
#include "common.h"
#include "fp4_common.h"

#define KEYS 16
#define ROW(r) (r) & pm, (r) >> psh

void main(tensor arena, tensor list, tensor blocks, tensor loff, tensor slots, tensor tile_off,
          tensor after, tensor ks, tensor idx, int b0, int B, int Q)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int PR = get_dim_size(arena, 1);
    int psh = 0;
    while ((1 << psh) < PR)
        psh++;
    const int pm = PR - 1;
    const uchar256 zero8 = 0;
    const bfloat128 zero128 = 0;
    scalar_cache_reset();
    int5 tc = {0, 0, 0, 0, 0};
    const int s0 = s_i32_ld_g(gen_addr(tc, tile_off));   // the tile's first column
    int5 lc = {0, 0, 0, 0, 0};
    const int lat_off = s_i32_ld_g(gen_addr(lc, loff));
    const int kbase = b0 * B;                            // first global key of this block
    for (int q = off[2]; q < end[2]; q++) {
        const int s = s0 + q;                            // the global column
        int5 kc = {4, s, 0, 0, 0};
        const int cnt = s_i32_ld_g(gen_addr(kc, slots));
        for (int j = off[1]; j < end[1]; j++) {
            const int k0 = j * KEYS;                     // local key within the block
            int p[KEYS], lat[KEYS];
            #pragma unroll
            for (int u = 0; u < KEYS; u++) {
                const int gk = kbase + k0 + u;           // global key index
                int5 pc = {gk, s, 0, 0, 0};
                p[u] = s_i32_ld_g(gen_addr(pc, list));
                p[u] = gk < cnt ? p[u] : 0;
            }
            #pragma unroll
            for (int u = 0; u < KEYS; u++) {
                int5 bc = {p[u] >> 7, s, 0, 0, 0};
                lat[u] = s_i32_ld_g(gen_addr(bc, blocks)) + lat_off;
            }
            // UNROLL 4, NOT 16: the full 16-key unroll of the dequant body (fp4_to_bf16_256 twice a key)
            // exceeds the vector register file once the scale broadcast keeps a few live vectors --
            // measured 1243 spills at 16 against 23 at 4 -- and at that pressure the kernel was both slower
            // and miscompiled (test_ds41_fused_ldec.py's bit-exact arm: 1.7 M of 4.2 M words differed).
            // Four keys a step keeps the loads overlapped and the h vectors in registers.
            #pragma unroll 4
            for (int u = 0; u < KEYS; u++) {
                const int gk = kbase + k0 + u;
                const int r = p[u] & 127;
                const int live = gk < cnt;
                // the 256 packed code bytes, expanded to 512 e2m1 nibbles (ds_ldec_f4's load)
                int5 ac = {(r & 1) * 256, ROW(lat[u] + (r >> 1)), 0, 0};
                // unconditional loads: ROW() masks the row into the arena, so a dead key's address is
                // still in range (ds_ldec_f4 loads unguarded for the same reason); `live` guards the STORE
                const uchar512 nib =
                    v_convert_u4_to_u8_all_b(v_u8_ld_tnsr_b(ac, arena, SW_UNPACK | SW_UNPCK_4_TO_8));
                // the 32 e4m3 group scales: 16 for each 256-nibble half, as two loads 16 bytes apart
                int5 sc0 = {(r & 7) * 32, ROW(lat[u] + 64 + (r >> 3)), 0, 0};
                int5 sc1 = sc0;
                sc1[0] += 16;
                const uchar256 s_lo = v_u8_ld_tnsr_b(sc0, arena);
                const uchar256 s_hi = v_u8_ld_tnsr_b(sc1, arena);
                const bfloat256 bf = fp4_to_bf16_256(nib.v1, s_lo);
                const bfloat256 bh = fp4_to_bf16_256(nib.v2, s_hi);
                int5 oc = {0, k0 + u, q, 0, 0};
                v_bf16_st_tnsr(oc, ks, live ? bf.v1 : zero128);
                oc[0] = 128;
                v_bf16_st_tnsr(oc, ks, live ? bf.v2 : zero128);
                oc[0] = 256;
                v_bf16_st_tnsr(oc, ks, live ? bh.v1 : zero128);
                oc[0] = 384;
                v_bf16_st_tnsr(oc, ks, live ? bh.v2 : zero128);
                int5 ic = {k0 + u, q, 0, 0, 0};
                v_i32_st_tnsr_partial(ic, idx, (int64)(live ? gk : -1), 0, 0);
            }
        }
    }
}
