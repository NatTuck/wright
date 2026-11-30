// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// The DeepSeek-V4.1 vision aligner's 3x3 gather: (C, patches) -> (9*C, merged), patch-major.
//
// y[j*C + c, k] = x[c, (3*ki + di)*w + (3*kj + dj)], with k = ki*cells_w + kj, j = di*3 + dj,
// and 0 where the source patch is outside the h x w grid. That is `F.unfold(grid, 3, stride=3)`
// on the feature grid padded to whole cells (the reference pads on the right and the bottom
// with zeros), with the window index *outside* the channel.
//
// The reference's order is channel-major (`F.unfold` puts the window inside the channel, so its
// input lane is c*9 + j). Writing that order here is not possible with a vector store: the rows
// c*9 + j for 64 consecutive c are 9 apart, and a 64-lane `st_tnsr` writes 64 consecutive
// elements. So the kernel writes the patch-major order, whose rows c + C*j for 64 consecutive c
// are contiguous and 64-aligned, and the *host* permutes the aligner's w1 rows once at load time
// to match (`weights.prepare_vision`). A permutation of a weight's K axis costs nothing at run
// time, and it is checked against the oracle's aligner output rather than assumed.
//
// tensors: 0 x (C, patches) f32 | 1 y (9*C, merged) f32
// params: w (int, patch grid width), h (int, patch grid height), cells_w (int). index space:
// [merged] (the default geom_out_tokens, from the output tensor's token count).
//
// C must be a multiple of 64. Nine block copies per output column per 64 channels, so the kernel
// is memory-bound on the output: 9*C*merged*4 bytes, once.
#include "common.h"

void main(tensor x, tensor y, int w, int h, int cells_w)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int C = get_dim_size(x, 0);
    const float64 zero = 0.0f;
    for (int k = off[0]; k < end[0]; k++) {
        const int ki = k / cells_w;
        const int kj = k - ki * cells_w;
        for (int j = 0; j < 9; j++) {
            const int di = j / 3;
            const int dj = j - di * 3;
            const int row = 3 * ki + di;
            const int col = 3 * kj + dj;
            // a padded slot contributes zero, exactly like the reference's F.pad
            const int inside = row < h && col < w;
            const int src_col = row * w + col;
            for (int c = 0; c < C; c += 64) {
                int5 dst = {c + C * j, k, 0, 0, 0};
                if (inside) {
                    int5 src = {c, src_col, 0, 0, 0};
                    v_f32_st_tnsr(dst, y, v_f32_ld_tnsr_b(src, x));
                } else {
                    v_f32_st_tnsr(dst, y, zero);
                }
            }
        }
    }
}
