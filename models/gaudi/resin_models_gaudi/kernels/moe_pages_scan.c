// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 2a: per-expert pair totals from cntm (E, NW) -> tot (E,).  A VECTOR scan over the
// contiguous E dim: cntm is (E, NW) and Synapse sizes are FCD-first, so dim 0 (E) is the contiguous one
// and a 64-lane i32 load takes 64 experts of one token block at once (6 blocks x 24 loads instead of the
// 9 216 scalar loads with a local-memory RMW each the old j-outer/e-inner scan did on this one core,
// ~160 us a launch).  Integer adds commute, so the values are the same.
//
// A SEPARATE KERNEL because a vector store's data is not visible to the same kernel's scalar loads: the
// allocation readback saw stale values on warm launches even after cache_flush (measured: uniform po
// correct on launch 1, stale zeros for the first 32 experts on launches 2-3).  Across a kernel boundary
// the stores are flushed (the kernel's cache_flush) and the next kernel's scalar loads see them.
//
// tensors: 0 cntm (E, NW) i32 | 1 tot (E,) i32.  index space: [1]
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

void main(tensor cntm, tensor tot)
{
    const int E = get_dim_size(cntm, 0), NW = get_dim_size(cntm, 1);
    scalar_cache_reset();
    const int efull = E & ~63;
    for (int b = 0; b < efull; b += 64) {
        int64 acc = (int64)0;
        int j = 0;
        for (; j + 3 < NW; j += 4) ACC4(acc, cntm, b, j);
        for (; j < NW; j++) {
            int5 cj = {b, j, 0, 0, 0};
            acc = v_i32_add_b(acc, v_i32_ld_tnsr_b(cj, cntm));
        }
        int5 oc = {b, 0, 0, 0, 0};
        v_i32_st_tnsr(oc, tot, acc);
    }
    // the tail experts (E % 64): an immediate-0 loop counter (a nonzero `loop` start register that the
    // body also uses as its accumulator did not iterate from efull)
    for (int i = 0; i < E - efull; i++) {
        const int e = efull + i;
        int t_ = 0;
        for (int j = 0; j < NW; j++) {
            int5 c = {e, j, 0, 0, 0};
            t_ += s_i32_ld_g(gen_addr(c, cntm));
        }
        int5 oc = {e, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(oc, tot), t_);
    }
}
