"""The CP4 top-k forwarding: build `ForwardOutput`'s three top arrays from the sampler's own output.

WHY THIS EXISTS AT ALL. `top_logprobs > 0` fails the Engine's validation above 8,192 tokens
(`crates/resin-py/src/lib.rs:2221-2233`) because `_forward_cp4` builds `ForwardOutput` without
`top_indptr`/`top_token_ids`/`top_logprobs`. The sampler **already produces** them — `samp_select.c:183-210` and
`samp_full.c:47-49,140-149` write `top_idx`/`top_lp`, `model.py:232-238` allocates them, `native.py:219-229`
stages them, and `gaudi_ds41.rs:1596-1604` reads them out of the staging buffer. They are then **dropped at the
binding**: `cp4_sample` returns only `(tokens, lp)` (`gaudi_ds41.rs:2369-2399`).

So this is a plumbing problem, not a computation. This module is the pure half: given what the sampler wrote and
the per-row parameter lanes, produce the three arrays, or `{}` when nothing is requested. It touches no device and
no serving path, which is what makes it testable before any boot.

THE SHAPE IS PER ROW, NOT UNIFORM. `top_indptr` is the running sum of each row's own count, and the count is the
row's `top_logprobs` lane (`params[r, 5]`) — clamped to `TOP`, and zero for a row the sampler did not score. An
`arange(rows+1) * top_n` is only right when every scored row asks for the same `top_n`, and that is exactly the
assumption that breaks on a mixed batch.
"""
from __future__ import annotations

import numpy as np

TOP = 64  # the sampler's cap (`check_cache`, gaudi_ds41.rs:1690-1698)


def row_counts(params: np.ndarray, rows: int) -> np.ndarray:
    """Each row's top-k count: the `top_logprobs` lane, clamped to `TOP`, zero when the row is not scored.

    Lane 5 is `top_logprobs` (`common/sampling.py:118,128` sets `ntop` from it, and only for a scored row); lane 6
    is the logprobs flag. A row with the flag clear asks for nothing, and `ntop` is left at 0 rather than being
    filled with whatever the previous request left in the lane.
    """
    out = np.zeros(rows, dtype=np.int64)
    if params is None or rows <= 0:
        return out
    lanes = np.asarray(params, dtype=np.float64).reshape(-1, params.shape[-1] if params.ndim > 1 else 1)
    for r in range(min(rows, lanes.shape[0])):
        row = lanes[r]
        if row.size <= 5:
            continue
        scored = row.size > 6 and row[6] > 0.5
        if not scored:
            continue
        out[r] = int(max(0, min(int(row[5]), TOP)))
    return out


def top_fields(idx, lp, params, rows: int, top_logprobs: int, *, vocab=None, emitted=None) -> dict:
    """`{}` when nothing is requested, else the three arrays `ForwardOutput` takes together.

    `idx`/`lp` are the sampler's own `top_idx`/`top_lp` **read off the device** as (TOP, rows) -- the sampler
    stores row `b` at `{0, b}` (`samp_select.c`), so the flat buffer is `j*B + b` and the per-row slice is
    `flat[j*rows + r]`. Passing `m.sampled` itself would be passing device ADDRESSES; the caller d2h's first.

    `vocab` and `emitted` turn on the padding guard: an unfilled entry is `-1`, and casting that to `uint32` gives
    4294967295 -- an id the Engine's validator does NOT check (it validates the COUNT, not the ids,
    `lib.rs:2221-2233`), so a mis-filled row would be served as data. With both given, every requested entry must
    be a real id and the sampled row's top-1 must be the token that was emitted; otherwise this raises.
    """
    if top_logprobs <= 0:
        return {}
    counts = row_counts(np.asarray(params), rows)
    if not counts.any():
        return {}
    idx = np.asarray(idx, dtype=np.int64)
    lp = np.asarray(lp, dtype=np.float32)
    if idx.shape != (TOP, rows) or lp.shape != (TOP, rows):
        raise ValueError(f"top buffers are {idx.shape}/{lp.shape}, not {(TOP, rows)} in (TOP, rows) order")
    if vocab is not None and emitted is not None:
        for r in range(rows):
            if counts[r] <= 0:
                continue
            ids = idx[: counts[r], r]
            if not np.all((ids >= 0) & (ids < int(vocab))):
                raise ValueError(
                    f"row {r} asks for {counts[r]} top ids but the sampler filled {ids.tolist()}: an unfilled "
                    f"entry is -1 and would be forwarded as {2**32 - 1}"
                )
        if counts[0] > 0 and int(idx[0, 0]) != int(emitted[0]):
            raise ValueError(
                f"the sampler's own top-1 is {int(idx[0, 0])} but it emitted {int(emitted[0])}: refusing to "
                f"forward a top list that disagrees with the sampled token"
            )
    keep = counts > 0
    ids = np.concatenate([idx[: counts[r], r] for r in range(rows) if keep[r]]).astype(np.uint32)
    vals = np.concatenate([lp[: counts[r], r] for r in range(rows) if keep[r]]).astype(np.float32)
    indptr = np.concatenate(([0], np.cumsum(counts[keep]))).astype(np.uint32)
    return {"top_indptr": indptr, "top_token_ids": ids, "top_logprobs": vals}
