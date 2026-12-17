// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 Nat Tuck
// The DeepSeek vision aligner's 3x3 gather on bf16: (C, patches) -> (9*C, merged), patch-major.
// A pure copy, so no conversion: the bf16 vector moves as it is. `merge9.c` is the f32 version and
// documents why the order is patch-major rather than F.unfold's channel-major (the aligner's w1
// rows are permuted to match, once, at load).
// tensors: 0 x (C, patches) bf16 | 1 y (9*C, merged) bf16
// params: w, h, cells_w (int). index space: [merged]. C a multiple of 128.
#include "common.h"

void main(tensor x, tensor y, int w, int h, int cells_w)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int C = get_dim_size(x, 0);
    const bfloat128 zero = pack_sigma(0.0f, 0.0f);
    for (int k = off[0]; k < end[0]; k++) {
        const int ki = k / cells_w;
        const int kj = k - ki * cells_w;
        for (int j = 0; j < 9; j++) {
            const int di = j / 3;
            const int dj = j - di * 3;
            const int row = 3 * ki + di;
            const int col = 3 * kj + dj;
            const int inside = row < h && col < w;
            const int src_col = row * w + col;
            for (int c = 0; c < C; c += 128) {
                int5 dst = {c + C * j, k, 0, 0, 0};
                if (inside) {
                    int5 src = {c, src_col, 0, 0, 0};
                    v_bf16_st_tnsr(dst, y, v_bf16_ld_tnsr_b(src, x));
                } else {
                    v_bf16_st_tnsr(dst, y, zero);
                }
            }
        }
    }
}
