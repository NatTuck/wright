// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// mhc_res + mhc_pre8_p2 in one kernel: the residual update (Xo written) and the collapse/norm/FP8 of the same
// block, from the Xo values just computed (see mhc_pre.c, RES).
#define Q8 1
#define RES
#include "mhc_pre.c"
