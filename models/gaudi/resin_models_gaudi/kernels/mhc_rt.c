// SPDX-License-Identifier: MPL-2.0
// Copyright Aaron Botsis
// mHC site's r, alone: rt[:, t] = 1 / sqrt(mean(X[:, t]^2) + eps) over the NS*H lanes of one token.
//
// This is the arithmetic `rg_mhc_post_f32` already does inline ("Also rt[:, t] = 1 / rms(Xo_t flattened over
// the 4 streams)"), lifted into its own producer so `site()` can take the MME `gemm` branch for `mixT` at the
// sites that never call `residual()` (`residual=False`, deepseek_v41/layers.py:342). Those sites currently
// fall to the TPC `rg_mhc_mix_f32` ONLY because that kernel is the one that produces `rt` as a side output;
// `rg_mhc_mix_f32` measures ~1 TFLOP/s where the `gemm` branch runs the same product on the MME.
//
// tensors: 0 X (NS*H, T) f32  1 out rt (64, T) f32
// params: eps (f32). index space: [1, T]  (the same as rg_mhc_post_f32: glue.cpp geom_tok1, "mhc_rt")
//
// `rt` is (64, T) because the consumers read it as a 64-lane row per token (`mhc_coef` takes (64, T) and
// uses lane t); every lane of a column carries the SAME value, which is what `mhc_post` writes.
//
// The index space is NOT derived from this file -- the glue's geometry table (glue.cpp geom_glm) assigns it
// by kernel name. An entry for "mhc_rt" (geom_tok1) is what makes this loop see [1, T]; without it the
// default geometry gave a flattened 512-wide grid and get_dim_size(X, 1) == 0.
#include "common.h"

#define NS 4

void main(tensor X, tensor rt, float eps)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int lanes = get_dim_size(X, 0);          // NS*H
    const float inv_n = 1.0f / (float)lanes;
    scalar_cache_reset();
    DECL_IDX(IDX)
    for (int t = off[1]; t < end[1]; t++) {
        float64 acc = 0.0f;
        for (int i = 0; i < lanes; i += 64) {
            int5 ic = {i, t, 0, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(ic, X);
            acc = v_f32_mac_b(v, v, acc);
        }
        float64 ss;
        NL_REDUCE_ADD(acc, IDX, ss);
        int5 rc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(rc, rt, nl_rsqrt(ss * inv_n + eps));
    }
}
