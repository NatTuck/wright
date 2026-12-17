// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_xcomb over BF16 products (Y16) writing a BF16 output (BF16_OUT): the CP4 round's routed product, whose
// consumer is a bf16 reduce-scatter. The reference's own path (dsv41_cp4_prefill.cpp: f32->bf16 cast, then
// hccl reduce_scatter_bf16, then a bf16 routed+shared add) -- and half the bytes on the wire.
#define Y16
#define BF16_OUT
#include "ds_xcomb.c"
