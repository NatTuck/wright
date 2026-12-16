// DeepSeek-V4.1 tiled index chain: the per-tile stats of the running top-KS merge in ONE kernel -- the chain's
// gvis + ix_thr + ix_bcnt fused, reading the running set and the tile DIRECTLY instead of the assembled merge
// buffer `m`.
//
// WHY. Measured after the staging window (perf/ixchain-200k, 96e9bff): the 200k decode step 34.05 -> 28.90 ms,
// the index chain still ~11 ms over 34 launches = ~40 us a tile, and the sequential merge chain (assemble,
// gvis, thr, bcnt, merge -- 5 nodes of 1-48 items each, pure dispatch latency at ~6-7 us a node) is that ~40 us.
// This kernel is three of those nodes and the merge's input: `assemble` disappears too because
// `ds_ix_tile_merge` reads the virtual buffer m[r] = r < run ? run_scores[r] : tile_scores[r - run] directly.
// One chain tile is now 2 nodes (tile_stats + tile_merge) where it was 5.
//
// The arithmetic is the three kernels' own: vis/exact from ix_vis + gbase (ds_ix_gvis), the u32-key bisection
// (ix_thr; keys cached in the VLM local array, <= NV * 64 = 20480 visible rows -- the chain's K = run + rows is
// at most 2560), the packed strict | ties << 16 block counts and group sums (ix_bcnt). Bit-exact by
// construction.
//
// tensors: 0 run_scores (run, T) f32  1 tile_scores (rows, T) f32  2 ix_vis (T,) i32  3 gbase (1,) i32
//        | 4 vis (T,) i32  5 exact (T,) i32  6 thr (64, T) i32  7 cnt (K / 64, T) i32  8 gsum (K / 4096, T) i32
// params: run (the assemble's run: 0 for the first tile of a non-carry recipe), rows, KS.
// index space: [T]
#include "common.h"

#define NV 320  // 20480 visible rows cached in the VLM local array

__local__ uint64 KEYS[NV];

static inline uint64 mkey(float64 v)
{
    const uint64 b = as_uint64(v);
    return as_uint64(v_f32_sel_less_f32_b(v, 0.0f, as_float64(~b), as_float64(b | (uint64)0x80000000u)));
}

// the virtual merge buffer's 64-row block at row r of column c: the running set below `run`, the tile above
// it (r - run >= rows is past the tile, which the callers' `lim` mask excludes). run is a multiple of 64, so a
// block never straddles the two buffers.
#define VROW(r)                                                                                  \
    ((r) < run ? v_f32_ld_tnsr_b((int5){(r), c, 0, 0, 0}, run_scores)                            \
               : ((r) - run < rows ? v_f32_ld_tnsr_b((int5){(r) - run, c, 0, 0, 0}, tile_scores)  \
                                   : as_float64((int64)0)))

void main(tensor run_scores, tensor tile_scores, tensor ixvis, tensor gbase,
          tensor vis, tensor exact, tensor thr, tensor cnt, tensor gsum, int run, int rows, int KS)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    int5 zc = {0, 0, 0, 0, 0};
    const int base = s_i32_ld_g(gen_addr(zc, gbase));
    const int tile_row0 = base < run ? base : run;  // the running rows actually filled (ds_ix_gvis's row0)
    const int64 lane = (int64)read_lane_id_4b_b();
    const float64 lanef = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    const uint64 one = as_uint64((float64)1.0f);
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int c = off[0]; c < end[0]; c++) {
        int5 vc = {c, 0, 0, 0, 0};
        const int seen = s_i32_ld_g(gen_addr(vc, ixvis));
        int keys = seen - base;
        keys = keys < 0 ? 0 : (keys > rows ? rows : keys);
        const int lim = keys + tile_row0;
        const int want = seen < KS ? seen : KS;
        const int nb = (lim + 63) >> 6;
        const float limf = (float)lim;
        int5 oc = {c, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(oc, vis), lim);
        s_i32_st_g(gen_addr(oc, exact), want);
        // the visible rows' keys, from the virtual merge buffer m[r] = r < run ? run_scores[r] : tile[r - run]
        // (rows past run + rows are past lim and masked to key 0 anyway)
        const int cached = lim <= NV * 64;
        const int nv = ((lim + 511) >> 9) << 3;
        if (cached) {
            #pragma unroll 4
            for (int j = 0; j < nv; j++) {
                const int r = 64 * j;
                const uint64 k = mkey(VROW(r));
                KEYS[j] = as_uint64(v_f32_sel_less_f32_b(lanef + (float)r, limf, as_float64(k), as_float64((uint64)0)));
            }
        }
        // the threshold (ix_thr's bisection; 1 when the column sees at most KS keys)
        uint64 lo = 1;
        if (lim > KS) {
            uint64 hi = (uint64)0xFFFFFFFFu;
            for (int it = 0; it < 32; it++) {
                const uint64 d = hi - lo;
                const uint64 mid = lo + v_u32_shr_b(d, (int64)1) + (d & (uint64)1);
                float64 tot;
                if (cached) {
                    uint64 n[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (int j = 0; j < nv; j += 8) {
                        #pragma unroll
                        for (int u = 0; u < 8; u++)
                            n[u] += v_u32_sel_less_u32_b(KEYS[j + u], mid, (uint64)0, (uint64)1);
                    }
                    const uint64 all = ((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7]));
                    NL_REDUCE_ADD(v_convert_i32_to_f32_b(as_int64(all), SW_RHNE, 0, 1, 0), IDX, tot);
                } else {  // > NV * 64 visible rows: re-read the virtual buffer each pass (ix_thr's branch)
                    // (not reachable from the chain, whose K = run + rows is at most 2560)
                    float64 c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    for (int j = 0; j < nv; j += 4) {
                        const int r = 64 * j;
                        #define CNT(rr)                                                                       \
                            v_f32_sel_less_f32_b(lanef + (float)(rr), limf,                                  \
                                as_float64(v_u32_sel_less_u32_b(mkey(VROW(rr)), mid, (uint64)0, one)), 0.0f)
                        c0 += CNT(r);
                        c1 += CNT(r + 64);
                        c2 += CNT(r + 128);
                        c3 += CNT(r + 192);
                        #undef CNT
                    }
                    NL_REDUCE_ADD((c0 + c1) + (c2 + c3), IDX, tot);
                }
                const float64 ok = v_f32_sel_less_f32_b(tot, (float)KS, 0.0f, 1.0f);
                lo = as_uint64(v_f32_sel_eq_f32_b(ok, 1.0f, as_float64(mid), as_float64(lo)));
                hi = as_uint64(v_f32_sel_eq_f32_b(ok, 1.0f, as_float64(hi), as_float64(mid - (uint64)1)));
            }
        }
        {  // thr (64, T): every lane holds the column's threshold
            int5 tc = {0, c, 0, 0, 0};
            v_i32_st_tnsr(tc, thr, __builtin_bit_cast(int64, lo));
        }
        // the counts (ix_bcnt: strict | ties << 16 a 64-row block, one output vector of 64 blocks a group)
        const int nq = (nb + 63) >> 6;
        for (int q = 0; q < nq; q++) {
            int64 acc = 0;
            for (int i = 0; i < 64; i++) {
                const int b = q * 64 + i;
                if (b >= nb)
                    break;
                const int r0 = 64 * b;
                const uint64 k = cached ? KEYS[b] : mkey(VROW(r0));
                const float64 live = v_f32_sel_less_f32_b(lanef + (float)(64 * b), limf, 1.0f, 0.0f);
                const float64 lt = as_float64(v_u32_sel_less_u32_b(k, lo, one, (uint64)0));
                const float64 eq = as_float64(v_u32_sel_eq_u32_b(k, lo, one, (uint64)0));
                const float64 packed = live * ((1.0f - lt - eq) + 65536.0f * eq);
                float64 tot;
                NL_REDUCE_ADD(packed, IDX, tot);
                acc = v_i32_sel_eq_i32_b(lane, (int64)i, v_convert_f32_to_i32_b(tot, SW_RHNE, 0, 1, 0), acc);
            }
            int5 cc = {q * 64, c, 0, 0, 0};
            v_i32_st_tnsr(cc, cnt, acc);
            int64 sum;
            NL_REDUCE_I32(acc, IDX, sum, v_i32_add_b);
            cc[0] = q;
            v_i32_st_tnsr_partial(cc, gsum, sum, 0, 0);
        }
    }
}
