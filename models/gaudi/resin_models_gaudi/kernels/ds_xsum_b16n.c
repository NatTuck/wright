// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_xsum over BF16 products (Y16) with the routed product in NATURAL-order BF16 (Y16N): the CP4 combine
// after a bf16 reduce-scatter. See ds_xsum.c for the three `y` arms.
#define Y16
#define Y16N
#include "ds_xsum.c"
