// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 2: 2^psh-row pages per local expert (ceil(count / 2^psh)), allocated in expert order:
// po[e] = first page of expert e, pe[p] = expert of page p (-1: unused). Pages beyond P are not
// allocated (their pairs overflow to the per-token kernels). tot[e] is the expert's pair count over all
// token blocks, left for rg_moe_asg to read.
// tensors: 0 cntm (E, NW) i32 | 1 po (E,) i32  2 pe (P,) i32  3 tot (E,) i32. params: psh. index space: [1]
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

void main(tensor cntm, tensor po, tensor pe, tensor tot, int psh)
{
    const int E = get_dim_size(cntm, 0), NW = get_dim_size(cntm, 1), P = get_dim_size(pe, 0);
    scalar_cache_reset();
    // TOTALS PER EXPERT ARE A VECTOR SCAN. cntm is (E, NW) and Synapse sizes are FCD-first, so dim 0
    // (E) is the contiguous one: a 64-lane i32 load takes 64 experts of one token block at once. The
    // old j-outer / e-inner scalar scan did 9 216 scalar loads with a local-memory RMW each, on ONE
    // core (index space [1]) and latency-bound on the loads -- ~160 us a launch. This is 6 blocks x
    // 24 vector loads + adds, and the same values (per-expert sum over j; integer adds commute).
    // The totals are stored to `tot` and read back below (scalar_cache_reset first: vector stores do
    // not go through the scalar cache). The tail experts (E % 64) stay scalar.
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
    for (int e = efull; e < E; e++) {
        int t_ = 0;
        for (int j = 0; j < NW; j++) {
            int5 c = {e, j, 0, 0, 0};
            t_ += s_i32_ld_g(gen_addr(c, cntm));
        }
        int5 oc = {e, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(oc, tot), t_);
    }
    scalar_cache_reset();
    int next = 0;
    for (int e = 0; e < E; e++) {
        int5 oc = {e, 0, 0, 0, 0};
        const int t_ = s_i32_ld_g(gen_addr(oc, tot));
        s_i32_st_g(gen_addr(oc, po), next);
        const int pg = (t_ + (1 << psh) - 1) >> psh;
        for (int q = 0; q < pg && next < P; q++, next++) {
            int5 pc = {next, 0, 0, 0, 0};
            s_i32_st_g(gen_addr(pc, pe), e);
        }
    }
    for (int p = next; p < P; p++) {
        int5 pc = {p, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(pc, pe), -1);
    }
}
