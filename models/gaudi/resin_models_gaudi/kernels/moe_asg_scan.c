// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 3a: each token block's running row offset per expert, cur[e, j] = sum_{jj < j}
// cntm[e, jj].  A VECTOR scan over the contiguous E dim (cntm is (E, NW), Synapse sizes FCD-first, so a
// 64-lane i32 load takes 64 experts of one block at once: j loads per 64-expert block per member
// instead of the old 9 216-iteration scalar scan every member redid).  Member j writes its own column j
// of cur (all 24 members run at once: a shared scratch would race).
//
// A SEPARATE KERNEL because a vector store's data is not visible to the same kernel's scalar loads (see
// moe_pages_scan.c); rg_moe_asg reads cur back across the kernel boundary.
//
// tensors: 0 cntm (E, NW) i32 | 1 cur (E, NW) i32.  index space: [NW]
#include "common.h"

// acc += t[b..b+63, jj..jj+3]: four independent 64-lane loads (one load's latency is exposed otherwise)
#define ACC4(acc_, t_, b_, jj_)                                                                  \
    do {                                                                                         \
        const int5 ca_ = {b_, (jj_), 0, 0, 0}, cb_ = {b_, (jj_) + 1, 0, 0, 0};                   \
        const int5 cc_ = {b_, (jj_) + 2, 0, 0, 0}, cd_ = {b_, (jj_) + 3, 0, 0, 0};               \
        const int64 va_ = v_i32_ld_tnsr_b(ca_, t_), vb_ = v_i32_ld_tnsr_b(cb_, t_);              \
        const int64 vc_ = v_i32_ld_tnsr_b(cc_, t_), vd_ = v_i32_ld_tnsr_b(cd_, t_);              \
        (acc_) = v_i32_add_b((acc_), v_i32_add_b(v_i32_add_b(va_, vb_), v_i32_add_b(vc_, vd_))); \
    } while (0)

void main(tensor cntm, tensor cur)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int E = get_dim_size(cntm, 0);
    scalar_cache_reset();
    const int efull = E & ~63;
    for (int j = off[0]; j < end[0]; j++) {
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
        for (int i = 0; i < E - efull; i++) {  // immediate-0 loop start: see moe_pages_scan
            const int e = efull + i;
            int c_ = 0;
            for (int jj = 0; jj < j; jj++) {
                int5 c = {e, jj, 0, 0, 0};
                c_ += s_i32_ld_g(gen_addr(c, cntm));
            }
            int5 oc = {e, j, 0, 0, 0};
            s_i32_st_g(gen_addr(oc, cur), c_);
        }
    }
}
