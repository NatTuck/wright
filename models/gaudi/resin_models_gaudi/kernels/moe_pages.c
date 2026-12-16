// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// Prefill MoE, pass 2b: 2^psh-row pages per local expert (ceil(count / 2^psh)), allocated in expert
// order: po[e] = first page of expert e, pe[p] = expert of page p (-1: unused).  Pages beyond P are not
// allocated (their pairs overflow to the per-token kernels).  `tot` is rg_moe_pages_scan's per-expert
// pair count (a previous kernel: its vector stores are flushed across the kernel boundary).
// tensors: 0 tot (E,) i32 | 1 po (E,) i32  2 pe (P,) i32. params: psh. index space: [1]
#include "common.h"

void main(tensor tot, tensor po, tensor pe, int psh)
{
    const int E = get_dim_size(tot, 0), P = get_dim_size(pe, 0);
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
