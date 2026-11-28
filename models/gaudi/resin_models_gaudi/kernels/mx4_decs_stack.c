// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// mx4_dec stacked: the decoded keys written NH times along dim 0 (out (D*NH, K)), for a GEMM that sums the
// head axis into K. See the STACK note in mx4_dec.c.
#define STACK
#include "mx4_dec.c"
