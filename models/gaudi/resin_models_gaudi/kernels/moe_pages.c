// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 2: 2^psh-row pages per local expert (ceil(count / 2^psh)), allocated in expert order:
// po[e] = first page of expert e, pe[p] = expert of page p (-1: unused). Pages beyond P are not
// allocated (their pairs overflow to the per-token kernels).
// tensors: 0 cntm (E, NW) i32 | 1 po (E,) i32  2 pe (P,) i32. params: psh. index space: [1]
#include "common.h"

#define MAXE 512

void main(tensor cntm, tensor po, tensor pe, int psh)
{
    const int E = get_dim_size(cntm, 0), NW = get_dim_size(cntm, 1), P = get_dim_size(pe, 0);
    scalar_cache_reset();
    // totals per expert
    // e OUTER, j INNER, unrolled over the constant NW: `tot[e]` is a SCALAR accumulator (register), so the
    // inner loop has no local-memory read-modify-write and its NW independent global loads overlap. The old
    // j-outer form was one serialised `s_i32_ld_g` plus a local RMW per (e, j) -- the same latency-bound
    // shape `moe_asg.c` had (that scan is 6x fewer bundles this way). Same values, same sum order.
    int tot[MAXE];
    for (int e = 0; e < E; e++) {
        int t_ = 0;
        #pragma unroll
        for (int j = 0; j < NW; j++) {
            int5 c = {e, j, 0, 0, 0};
            t_ += s_i32_ld_g(gen_addr(c, cntm));
        }
        tot[e] = t_;
    }
    int next = 0;
    for (int e = 0; e < E; e++) {
        int5 oc = {e, 0, 0, 0, 0};
        s_i32_st_g(gen_addr(oc, po), next);
        const int pg = (tot[e] + (1 << psh) - 1) >> psh;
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
