// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 ONLINE-softmax over one key block of the unified 640-key stream (window 128 + listed
// 512, streamed as 2 blocks of B = 128 / 512), matching the official sparse_attn_kernel recurrence exactly
// (bf16 compute, f32 accumulate; the global-max ds_slot_fused matches it only for <= 64 keys). One
// member per (head h, query-tile column c) (index space [nh, Q]); vector lanes are the block's keys.
// Per block, with the RAW (unscaled) QK scores sc and the persisted running max / sum:
//   s        = sc * scale                       (f32, scale BEFORE the max, as the official kernel)
//   new_max  = max(prev_max, max_valid_keys s)  (prev_max init -1e30; invalid keys masked to NINF)
//   sscale   = exp(prev_max - new_max)
//   P        = bf16(exp(s - new_max))           (natural key order, P_LINEAR; cast BEFORE the PV GEMM)
//   new_sum  = prev_sum * sscale + sum_valid_keys exp(s - new_max)   (f32 sum of the UNCAST exps)
// A key is invalid when its gather index is -1 (the gather wrote kv = 0, so QK gives 0 there): the
// idx table (B, Q) i32 holds the block's per-column key indices, head-independent like lslots; lanes
// with idx < 0 are masked to NINF for the max and their exp is forced to exactly 0 for P and the sum. A
// block with no valid key leaves max / sum untouched (sscale = 1, P = 0).
// The acc_o rescale + add of the block's fresh PV output is ds_attn_acc (MME batch_gemm has no beta).
// tensors: 0 sc (B, nh, Q) f32 [raw QK, unscaled]  1 max (nh, Q) f32 [block i state, read-only input]
//          2 sum (nh, Q) f32 [block i state, read-only input]  3 idx (B, Q) i32 [key indices, -1 = invalid]
//          | 4 P (B, nh, Q) bf16  5 sscale (nh, Q) f32  6 max_out (nh, Q) f32  7 sum_out (nh, Q) f32
//          (max_out/sum_out = block i+1 state, FRESH outputs — the loop-carried max/sum are SSA across the
//          blocks of ONE recipe: Synapse treats input-only tensors as immutable within a recipe, so each
//          block produces the next state as a fresh single-producer output; reads of max/sum stay inputs)
// params: scale, nh, B. index space: [nh, Q]
// B MUST BE A MULTIPLE OF 64 (128 = ATTN_WIN_BLK, 512 = ATTN_LIST_BLK, 640 in bench_ds41_out_tile): every
// 64-lane vector is then a full block, so there is no lane >= B to mask. `assert B % 64 == 0` in layers.py.
#include "common.h"

#define NINF (-3.0e38f)

// exp via exp2 with a degree-4 minimax polynomial on f in [-0.5, 0.5]: max relative error 7.3e-6, which is
// 540x BELOW bf16's ulp (2^-8 = 3.9e-3) — the bar the old degree-8 Taylor + Cody-Waite exp8 met at 1e-7 for
// 27 bundles. Round-to-nearest range reduction (n = round(x/ln2)) leaves |f| <= 0.5, which is what lets a
// degree-4 polynomial reach 7e-6; the 2^n scale is an integer add into the exponent field (as_float of
// as_int(p) + (n << 23)) instead of a separate exponent vector and a multiply.
// MEASURED (tpc-clang -S bundles, ds_attn_online with all three cuts, /tmp/managerial-jay/expc/):
//   B = 512 (listed):  745 -> 514 bundles/member (-31%)
//   B = 128 (window):  325 -> 187 bundles/member (-42%)
static inline float64 exp4(float64 x)
{
    x = v_f32_max_b(v_f32_min_b(x, 88.0f), -87.0f);
    const float64 t = x * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, 0, 1, 0);   // round to nearest, NOT floor
    const float64 nf = v_convert_i32_to_f32_b(n, SW_RHNE, 0, 1, 0);
    const float64 f = t - nf;                                      // [-0.5, 0.5]
    float64 p = 0.00967076313f;
    p = v_f32_mac_b(p, f, 0.0558755016f);
    p = v_f32_mac_b(p, f, 0.240222117f);
    p = v_f32_mac_b(p, f, 0.693127266f);
    p = v_f32_mac_b(p, f, 1.00000005f);
    return as_float64(as_int64(p) + v_i32_shl_b(n, (int64)23));
}

void main(tensor sc, tensor mx, tensor sm, tensor idx, tensor P, tensor sscale, tensor mx_out,
          tensor sm_out, float scale, int nh, int B)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    DECL_IDX(IDX)
    scalar_cache_reset();
    for (int c = off[1]; c < end[1]; c++) {
        for (int h = off[0]; h < end[0]; h++) {
            int5 stc = {h, c, 0, 0, 0};
            const float pm = s_f32_ld_g(gen_addr(stc, mx));
            const float ps = s_f32_ld_g(gen_addr(stc, sm));
            // pass 1: the block max over the valid scaled scores, then the running max
            float64 mb = NINF;
            int5 cc = {0, h, c, 0, 0};
            int5 ic = {0, c, 0, 0, 0};
            for (int i = 0; i < B; i += 64) {
                cc[0] = i;
                ic[0] = i;
                // idx < 0 <=> (u32)idx > 0x7fffffff: one integer compare-select instead of a
                // convert.i32->f32 (5-cycle latency) plus an f32 compare-select
                const uint64 iv = v_u32_ld_tnsr_b(ic, idx);
                const float64 s = v_f32_ld_tnsr_b(cc, sc) * scale;
                const float64 v = v_f32_sel_grt_u32_b(iv, 0x7fffffffu, NINF, s);
                mb = v_f32_max_b(mb, v);
            }
            NL_REDUCE_MAX(mb, IDX, mb);
            const float64 nm = v_f32_max_b((float64)pm, mb);
            const float64 ss = exp4((float64)pm - nm);
            // pass 2: bf16 probabilities (natural key order) and the f32 sum of the UNCAST exps
            float64 sv = 0.0f;
            int5 pc = {0, h, c, 0, 0};
            for (int i = 0; i < B; i += 128) {
                cc[0] = i;
                ic[0] = i;
                uint64 iv = v_u32_ld_tnsr_b(ic, idx);
                float64 s = v_f32_ld_tnsr_b(cc, sc) * scale;
                float64 ea = v_f32_sel_grt_u32_b(iv, 0x7fffffffu, 0.0f, exp4(s - nm));
                float64 eb = 0.0f;
                if (i + 64 < B) {
                    cc[0] = i + 64;
                    ic[0] = i + 64;
                    iv = v_u32_ld_tnsr_b(ic, idx);
                    s = v_f32_ld_tnsr_b(cc, sc) * scale;
                    eb = v_f32_sel_grt_u32_b(iv, 0x7fffffffu, 0.0f, exp4(s - nm));
                }
                sv = sv + ea + eb;
                pc[0] = i;
                const int rem = B - i;
                if (rem >= 128)
                    v_bf16_st_tnsr(pc, P, cvt_bf16_lin(ea, eb));
                else
                    v_bf16_st_tnsr_partial(pc, P, cvt_bf16_lin(ea, eb), rem - 1, 0);
            }
            float64 ts;
            NL_REDUCE_ADD(sv, IDX, ts);
            const float64 ns = v_f32_mac_b((float64)ps, ss, ts);
            v_f32_st_tnsr_partial(stc, sscale, ss, 0, 0);
            v_f32_st_tnsr_partial(stc, mx_out, nm, 0, 0);
            v_f32_st_tnsr_partial(stc, sm_out, ns, 0, 0);
        }
    }
}
