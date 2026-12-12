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


def top_fields(sampled, params: np.ndarray, rows: int, top_logprobs: int) -> dict:
    """`{}` when nothing is requested, else the three arrays `ForwardOutput` takes together.

    `sampled` is the model's sampled dict (`model.py:232-238`) whose `top_idx`/`top_lp` are the sampler's own
    output. `top_logprobs` is the request's ask; when it is 0 the sampler writes `-1`/`0.0` and this returns `{}`,
    which is what keeps the default path byte-identical to today's behaviour.
    """
    if top_logprobs <= 0:
        return {}
    counts = row_counts(params, rows)
    if not counts.any():
        return {}
    # (NMAX, B) row-major, i.e. `flat[j * rows + r]` -- reshape as (TOP, rows) and transpose, NEVER (rows, TOP)
    idx = (
        np.asarray(sampled["top_idx"], dtype=np.int32).reshape(TOP, rows).T
        if rows
        else np.zeros((0, TOP), np.int32)
    )
    lp = (
        np.asarray(sampled["top_lp"], dtype=np.float32).reshape(TOP, rows).T
        if rows
        else np.zeros((0, TOP), np.float32)
    )
    keep = counts > 0
    if not keep.any():
        return {}
    # uint32, because `ForwardOutput` stores these as PyArray1<u32> and REJECTS int32/int64 with a
    # TypeError -- a real rejection, reproduced before wiring, not a shape nicety
    ids = np.concatenate([idx[r, : counts[r]] for r in range(rows) if keep[r]]).astype(np.uint32)
    vals = np.concatenate([lp[r, : counts[r]] for r in range(rows) if keep[r]]).astype(np.float32)
    indptr = np.concatenate(([0], np.cumsum(counts[keep]))).astype(np.uint32)
    return {"top_indptr": indptr, "top_token_ids": ids, "top_logprobs": vals}
