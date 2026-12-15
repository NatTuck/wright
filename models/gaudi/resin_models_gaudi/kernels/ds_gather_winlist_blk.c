// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 unified 640-key BLOCK gather for the ONE-SHOT attention tile: ONE node gathers both key
// sets of the unified stream into a contiguous staging slab for the separate dequant producer
// (ds_ldec_wl), and writes the per-key validity index idx (B, Q):
//
//   keys 0..127   (members 0..7, 16 keys a member): WINDOW keys -- positional fp8 latents of the arena
//                 (pos = pos0 + s - 127 + k, valid iff 0 <= pos < wslots[4, s] and the page lat_pages[pos>>7]
//                 is resident), written as the 512 raw fp8 latent bytes (codes rows 0..511) + the f32 scale
//                 (scales bytes 0..3);
//   keys 128..639 (members 8..39): LISTED compressed keys -- fp4 latents indexed by ix_list / ix_lslots
//                 (gk = k - 128, valid iff gk < ix_lslots[4, s]), written as the 256 packed fp4 code bytes
//                 (codes rows 0..255) + the 32 e4m3 scale bytes (scales rows 0..31).
//
// idx: a window key carries its absolute position, a listed key its listed index gk; -1 = invalid.
// ds_attn_online masks lanes with idx < 0 and reads only the sign (i32 -> f32; positions <= ~516k are exact).
// Invalid keys ALSO write zero codes/scales, so the dequant yields exactly 0 and never a NaN from
// uninitialised fp8/e4m3 bytes (an e4m3 0x7F is a NaN).
//
// The arithmetic is the two gathers this replaces, merged: the window half is ds_gather_win_blk's
// (b0=0, B=WINDOW, positional), the listed half is ds_gather_list_blk_f4's (b0=0, B=INDEX_TOP, shared=0).
// The split is by MEMBER (16 keys a member, 128 = 8 members), so there is no per-key divergence.
//
// TWO ARENAS on a CP4 round (window = the round's linear staging, listed = the replicated compressed pool)
// and ONE arena on the ordinary path (both in the KV arena). Binding two tensor inputs to one address range
// is refused by Synapse (status 30), so the one-arena form is the ONE_ARENA include variant
// (ds_gather_winlist_blk_local.c) -- the repo's `#define ... + #include` pattern.
//
// tensors (two-arena form): 0 arena (512, PR, NB) u8  1 cmp_arena (512, PR, NB) u8  2 lat_pages (WP,) i32
//   3 tile_off (1,) i32  4 wslots (8, T) i32  5 meta (4,) i32  6 list (INDEX_TOP, T) i32
//   7 blocks (P, T) i32  8 loff (64,) i32  9 lslots (8, T) i32  10 after (unread)
//   | 11 codes (512, B, Q) u8  12 scales (32, B, Q) u8  13 idx (B, Q) i32
// ONE_ARENA drops cmp_arena (inputs 0 arena, 1 lat_pages ... 9 after | 10 codes 11 scales 12 idx).
// params: none. index space: [1, B/16, Q] (16 keys a member, geom_gather16). D = 512, WINDOW = 128.
#include "common.h"

#define VG_KEYS 16
#define NW 128
#define ROW(r) (r) & pm, (r) >> psh

#ifndef ONE_ARENA
#define LISTED_ARENA cmp_arena
#else
#define LISTED_ARENA arena
#endif

void main(
#ifndef ONE_ARENA
    tensor arena, tensor cmp_arena,
#else
    tensor arena,
#endif
    tensor lat_pages, tensor tile_off, tensor wslots, tensor meta, tensor list, tensor blocks, tensor loff,
    tensor lslots, tensor after, tensor codes, tensor scales, tensor idx)
{
    const int5 off = get_index_space_offset();
    const int5 end = get_index_space_size();
    const int PR = get_dim_size(arena, 1);
    int psh = 0;
    while ((1 << psh) < PR)
        psh++;
    const int pm = PR - 1;
    const uchar256 zero8 = 0;
    scalar_cache_reset();
    int5 tc = {0, 0, 0, 0, 0};
    const int co = s_i32_ld_g(gen_addr(tc, tile_off));   // the tile's first step-column
    const int pos0 = meta_i32(meta, 0);                  // the step's first absolute position
    int5 lc = {0, 0, 0, 0, 0};
    const int lat_off = s_i32_ld_g(gen_addr(lc, loff));
    for (int q = off[2]; q < end[2]; q++) {
        const int s = co + q;                            // the step-column (tables are (., T))
        int5 kc = {4, s, 0, 0, 0};
        const int wlen = s_i32_ld_g(gen_addr(kc, wslots));   // the window's visible key count
        const int lcnt = s_i32_ld_g(gen_addr(kc, lslots));   // the listed count
        for (int j = off[1]; j < end[1]; j++) {
            const int k0 = j * VG_KEYS;
            if (k0 < NW) {
                // window member: keys k0 .. k0+15, positional fp8 latents (the 512 raw bytes + f32 scale)
                for (int u = 0; u < VG_KEYS; u++) {
                    const int k = k0 + u;
                    const int pos = pos0 + s - 127 + k;  // window [c-127, c], includes the column itself
                    int ixv = -1;
                    uchar256 c0 = zero8, c1 = zero8;
                    float sv = 0.0f;
                    if (pos >= 0 && pos < wlen) {
                        int5 pc = {pos >> 7, 0, 0, 0, 0};
                        const int lat0 = s_i32_ld_g(gen_addr(pc, lat_pages));
                        if (lat0 >= 0) {
                            const int r = pos & 127;
                            int5 ac = {0, ROW(lat0 + r), 0, 0};
                            c0 = v_u8_ld_tnsr_b(ac, arena);
                            ac[0] = 256;
                            c1 = v_u8_ld_tnsr_b(ac, arena);
                            int5 sc = {4 * r, ROW(lat0 + 128), 0, 0};
                            sv = s_f32_ld_g((__global float*)gen_addr(sc, arena));
                            ixv = pos;
                        }
                    }
                    int5 oc = {0, k, q, 0, 0};
                    v_u8_st_tnsr(oc, codes, c0);
                    oc[0] = 256;
                    v_u8_st_tnsr(oc, codes, c1);
                    int5 scc = {0, k, q, 0, 0};
                    s_f32_st_g((__global float*)gen_addr(scc, scales), sv);
                    int5 ic = {k, q, 0, 0, 0};
                    v_i32_st_tnsr_partial(ic, idx, (int64)ixv, 0, 0);
                }
            } else {
                // listed member: keys k0 .. k0+15 -> listed indices gk = k - NW
                int p[VG_KEYS], lat[VG_KEYS];
                #pragma unroll
                for (int u = 0; u < VG_KEYS; u++) {
                    const int gk = k0 + u - NW;
                    int5 pc = {gk, s, 0, 0, 0};
                    p[u] = s_i32_ld_g(gen_addr(pc, list));
                    p[u] = gk < lcnt ? p[u] : 0;
                }
                #pragma unroll
                for (int u = 0; u < VG_KEYS; u++) {
                    int5 bc = {p[u] >> 7, s, 0, 0, 0};
                    lat[u] = s_i32_ld_g(gen_addr(bc, blocks)) + lat_off;
                }
                #pragma unroll
                for (int u = 0; u < VG_KEYS; u++) {
                    const int gk = k0 + u - NW;
                    const int k = k0 + u;
                    const int r = p[u] & 127;
                    const int live = gk < lcnt;
                    int5 ac = {(r & 1) * 256, ROW(lat[u] + (r >> 1)), 0, 0};
                    const uchar256 c256 = live ? v_u8_ld_tnsr_b(ac, LISTED_ARENA) : zero8;
                    int5 oc = {0, k, q, 0, 0};
                    v_u8_st_tnsr_partial(oc, codes, c256, 255, 0);
                    int5 sc = {(r & 7) * 32, ROW(lat[u] + 64 + (r >> 3)), 0, 0};
                    const uchar256 s32 = live ? v_u8_ld_tnsr_b(sc, LISTED_ARENA) : zero8;
                    v_u8_st_tnsr_partial(oc, scales, s32, 31, 0);
                    int5 ic = {k, q, 0, 0, 0};
                    v_i32_st_tnsr_partial(ic, idx, (int64)(live ? gk : -1), 0, 0);
                }
            }
        }
    }
}
