// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_xsum over a BF16 shared-expert product (Y16) and an F32 routed product already in NATURAL row order
// (Y32). The CP4 round's combine needs this: its routed term comes out of `ds_xcomb`, which stores through
// `v_f32_st_tnsr` in natural order, and the reduce-scatter and the f32->bf16 cast preserve that -- so the
// bf16 widening (which un-permutes `even_odd_rows`) would scramble it a second time. The ordinary path's `y2`
// is a `batch_gemm` product still in `even_odd_rows` order, so it keeps the bf16 split load.
#define Y16
#define Y32
#include "ds_xsum.c"
