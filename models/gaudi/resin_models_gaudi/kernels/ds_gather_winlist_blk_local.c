// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// ds_gather_winlist_blk with ONE_ARENA: the ordinary prefill path's window keys and listed keys are both in
// the KV arena, and binding two tensor inputs to one address range is refused by Synapse (status 30), so the
// one-arena form takes a single arena input (the same `#define ... + #include` pattern as
// ix_cgather_f4_local.c). The two-arena form is the CP4 round's: window = the linear staging, listed = the
// replicated compressed pool.
#define ONE_ARENA
#include "ds_gather_winlist_blk.c"
