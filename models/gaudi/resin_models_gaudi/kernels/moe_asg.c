// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 3: rows for the pairs. Pooled rows r = PS p + i (page p, row i; PS = 2^psh). Token block j
// continues each expert's running row from po[e] * PS + (pairs of earlier blocks), so the rows of an
// expert are in token order. gidx[r] = token (unused rows: T, the zero column); bm[k, t] = r, or -1
// when the expert is not local or its pages were not allocated (overflow), and for every route of a padding column. Unused rows are filled by member e % NW
// (padding of expert e's last page) and by all members (unallocated pages, split by rows).
// tensors: 0 ids (64,T) i32  1 meta i32  2 cntm (E, NW) i32  3 po (E,) i32  4 pe (P,) i32
//        | 5 tot (E,) i32 (from rg_moe_pages: each expert's pair count over all blocks)
//        | 6 gidx (PS P,) i32  7 bm (64, T) i32
//        | 8 cur (E, NW) i32 (scratch: member j's prefix sum over blocks < j, in its own column j)
// params: lo, K, psh. index space: [NW]
#include "common.h"

#define NW 24
#define MAXE 512

// acc += t[b..b+63, jj..jj+3]: four independent 64-lane loads (one load's latency is exposed otherwise)
#define ACC4(acc_, t_, b_, jj_)                                                                  \
    do {                                                                                         \
        const int5 ca_ = {b_, (jj_), 0, 0, 0}, cb_ = {b_, (jj_) + 1, 0, 0, 0};                   \
        const int5 cc_ = {b_, (jj_) + 2, 0, 0, 0}, cd_ = {b_, (jj_) + 3, 0, 0, 0};               \
        const int64 va_ = v_i32_ld_tnsr_b(ca_, t_), vb_ = v_i32_ld_tnsr_b(cb_, t_);              \
        const int64 vc_ = v_i32_ld_tnsr_b(cc_, t_), vd_ = v_i32_ld_tnsr_b(cd_, t_);              \
        (acc_) = v_i32_add_b((acc_), v_i32_add_b(v_i32_add_b(va_, vb_), v_i32_add_b(vc_, vd_))); \
    } while (0)

// gidx[a, b) = v: aligned vector stores in the middle, scalar ends
static void fill_rows(tensor gidx, int a, int b, int v)
{
    int a64 = (a + 63) & ~63, b64 = b & ~63;
    if (a64 > b64) { a64 = b; b64 = b; }
    for (int r = a; r < a64; r++) {
        int5 gc = {r, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(gc, gidx), v);
    }
    for (int r = a64; r < b64; r += 64) {
        int5 gc = {r, 0, 0, 0, 0};
        v_i32_st_tnsr(gc, gidx, (int64)v);
    }
    for (int r = b64 > a64 ? b64 : a64; r < b; r++) {
        int5 gc = {r, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(gc, gidx), v);
    }
}

void main(tensor ids, tensor meta, tensor cntm, tensor po, tensor pe, tensor tot, tensor gidx, tensor bm,
          tensor cur, int lo, int K, int psh)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int T = get_dim_size(ids, 1), E = get_dim_size(cntm, 0), P = get_dim_size(pe, 0);
    const int PS = 1 << psh, R = PS * P;
    scalar_cache_reset();
    const int n_real = meta_i32(meta, 1);
    // per-expert state
    int curm[MAXE], lim[MAXE], totm[MAXE];
    for (int j = off[0]; j < end[0]; j++) {
        // THE PREFIX IS A VECTOR SCAN. The per-expert totals come from rg_moe_pages (`tot`); this
        // member only needs cur[e] = sum_{jj<j} cntm[e, jj] -- the pairs of the token blocks before
        // its own. cntm is (E, NW) with dim 0 (E) contiguous (Synapse sizes are FCD-first), so a
        // 64-lane i32 load takes 64 experts of one block at once: j loads per 64-expert block
        // instead of the old 9 216-iteration scalar scan (one load + two local RMWs per iteration,
        // ~113 cycles a load, every member redoing all of it). The vectors go to this member's own
        // column of `cur` (all 24 members run at once: a shared scratch would race) and are read
        // back as scalars below (scalar_cache_reset first: vector stores do not go through the
        // scalar cache). The tail experts (E % 64) stay scalar. Same values as the scalar scan.
        const int efull = E & ~63;
        for (int b = 0; b < efull; b += 64) {
            int64 c_ = (int64)0;
            int jj = 0;
            for (; jj + 3 < j; jj += 4) ACC4(c_, cntm, b, jj);
            for (; jj < j; jj++) {
                int5 cj = {b, jj, 0, 0, 0};
                c_ = v_i32_add_b(c_, v_i32_ld_tnsr_b(cj, cntm));
            }
            int5 oc = {b, j, 0, 0, 0};
            v_i32_st_tnsr(oc, cur, c_);
        }
        for (int e = efull; e < E; e++) {
            int c_ = 0;
            for (int jj = 0; jj < j; jj++) {
                int5 c = {e, jj, 0, 0, 0};
                c_ += s_i32_ld_g(gen_addr(c, cntm));
            }
            int5 oc = {e, j, 0, 0, 0};
            s_i32_st_g(gen_addr(oc, cur), c_);
        }
        scalar_cache_reset();
        for (int e = 0; e < E; e++) {
            int5 cc = {e, j, 0, 0, 0};
            curm[e] = s_i32_ld_g(gen_addr(cc, cur));
            int5 oc = {e, 0, 0, 0, 0};
            totm[e] = s_i32_ld_g(gen_addr(oc, tot));
        }
        int used = 0;                                   // pages in use (= first unallocated page)
        for (int e = 0; e < E; e++) {
            int5 oc = {e, 0, 0, 0, 0};
            const int p0 = s_i32_ld_g(gen_addr(oc, po));
            int last = p0 + ((totm[e] + PS - 1) >> psh);        // one past expert e's last allocated page
            last = last < P ? last : P;
            used = last > used ? last : used;
            curm[e] += PS * p0;
            lim[e] = PS * last;                         // rows of expert e: [PS p0, lim)
            if (e % NW == j)                            // padding rows of expert e's last page
                fill_rows(gidx, PS * p0 + totm[e], PS * last, T);
        }
        // unallocated pages: rows [PS used, R) split over the members
        const int r0 = PS * used + (R - PS * used) * j / NW, r1 = PS * used + (R - PS * used) * (j + 1) / NW;
        fill_rows(gidx, r0, r1, T);
        const int t0 = T * j / NW;
        int t1 = T * (j + 1) / NW;
        t1 = t1 < n_real ? t1 : n_real;
        const int64 lane = (int64)read_lane_id_4b_b();
        // padding columns route nowhere
        for (int t = t0 > t1 ? t0 : t1; t < T * (j + 1) / NW; t++) {
            int5 bc = {0, t, 0, 0, 0};
            v_i32_st_tnsr(bc, bm, (int64)-1);
        }
        for (int t = t0; t < t1; t++) {
            int64 row = -1;                             // bm row of token t, one vector store (slots in lanes)
            for (int k = 0; k < K; k++) {
                int5 ic = {k, t, 0, 0, 0};
                const int e = s_i32_ld_g(gen_addr(ic, ids)) - lo;
                if (e < 0 || e >= E)
                    continue;
                const int r = curm[e]++;
                if (r < lim[e]) {
                    int5 gc = {r, 0, 0, 0, 0};
                    s_i32_st_g(gen_addr(gc, gidx), t);
                    row = v_i32_sel_eq_i32_b(lane, (int64)k, (int64)r, row);
                }
            }
            int5 bc = {0, t, 0, 0, 0};
            v_i32_st_tnsr(bc, bm, row);
        }
    }
}
