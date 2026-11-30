// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// Splice image rows into the prompt embedding, in place: for every span s with
// first_s <= t < first_s + count_s, x[c, t] = img[c, off_s + t - first_s]. Every other column is
// left alone. Several spans, because a prompt can carry several images.
//
// The vision tower's features replace the embedding of the image_pad tokens, and they have to be
// in place before the input norm runs, so this sits between the embedding cast and add_rms8 (a
// host-side write into the carry afterwards is too late - the norm has already been computed
// from the un-spliced rows).
//
// Out of place, because Synapse will not take one tensor as both the input and the output
// of a node (synNodeCreate returns status 26), so an in-place version cannot exist and the
// text path cannot be skipped by returning early: y has to be written either way. That is
// why the embed graph only carries this node when the request actually has an image.
//
// `img` is packed: span s's features are `img[:, off_s : off_s + count_s]`, in span order, so
// one (hidden, tokens) buffer serves any number of spans whose total is at most the chunk. The
// host computes `off_s` (a running sum of the earlier counts) and hands it over as the span
// table's third column, so the kernel never sums.
//
// The span table is flat: (3 * (S_MAX + 1),) i32, [nspans, 0, 0] then [first, count, off] per
// span. Flat on purpose: a device tensor's dim 0 is contiguous, so a 2-D (rows, 3) table would
// take a transposed host array and read wrong in a way that still looks like a table. The count
// is a runtime input rather than a node parameter so one compiled graph serves any number of
// images - a parameter would be baked in and every count would be its own recipe.
//
// tensors: 0 x (n, T) f32 | 1 img (n, T) f32 | 2 span (3 * (S_MAX + 1),) i32 | 3 y (n, T) f32.
// index space: [T].
#include "common.h"

void main(tensor x, tensor img, tensor span, tensor y)
{
    const int nspans = meta_i32(span, 0);
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(y, 0);
    for (int t = off[0]; t < end[0]; t++) {
        // which span, if any, holds this column: a few spans at most, so a scan
        int src = -1;
        for (int s = 0; s < nspans; s++) {
            const int first = meta_i32(span, 3 * (s + 1));
            const int count = meta_i32(span, 3 * (s + 1) + 1);
            if (count > 0 && t >= first && t < first + count) {
                src = meta_i32(span, 3 * (s + 1) + 2) + t - first;
                break;
            }
        }
        const int src_t = src >= 0 ? src : t;
        for (int i = 0; i < n; i += 64) {
            int5 c = {i, t, 0, 0, 0}, sc = {i, src_t, 0, 0, 0};
            v_f32_st_tnsr(c, y, src >= 0 ? v_f32_ld_tnsr_b(sc, img) : v_f32_ld_tnsr_b(sc, x));
        }
    }
}
