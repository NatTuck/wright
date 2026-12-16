// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// mhc_res + mhc_pre8_p2 in one kernel: the residual update (Xo written) and the collapse/norm/FP8 of the same
// block, from the Xo values just computed (see mhc_pre.c, RES).
//
// POW2 MUST BE DEFINED, as mhc_pre8_p2.c defines it: without it `token_scale`/`token_inv` come from common.h's
// non-POW2 arm (amax/240 and the Newton reciprocal) and the `q`/`qs` outputs are the wrong quantization --
// Xo/h16/h32 matched the two-kernel graph while q differed at byte 0.
#define POW2
#define Q8 1
#define RES
#include "mhc_pre.c"
