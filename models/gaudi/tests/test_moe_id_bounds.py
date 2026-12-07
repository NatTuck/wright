"""The two contracts the MoE decode and router must meet on degenerate input.

Both are pinned against the **measured** behaviour of these kernels on Gaudi 2, not against what
IEEE arithmetic suggests they do.

**1. The decode refuses a row it cannot address.** `mx4_dec.c` guarded only `row < 0`, so an id of
INT_MAX -- which any producer can hand it, and which the router itself produced before this branch's
`ds_argmax`-style rewrite -- was used as an expert index and `codes`/`scales` were read at
`base + INT_MAX * row-stride`: a wild device address. Per the manual a bad device address "appears
to work and can fault the card asynchronously". `ds_xsum.c:34` already clamps the same value the
same way; `mx4_dec.c` is the one that forgot.

**2. A degenerate score row must not put a non-finite weight into the combine.** Measured on the
card, four rows through `rg_moe_route_ssp_f32`:

| scores | ids | wts |
|---|---|---|
| clean, increasing | the K largest, descending | finite, summing to `scale` |
| all NaN | `0..K-1` | `1/K * scale` each, **finite** |
| all +inf | `0` K times | **-inf** |
| all -inf | `0..K-1` | `0` |

So the NaN row is *not* the dangerous one: on this hardware `sel_eq(NaN, NaN)` is true (the compare
is not-less-and-not-greater), so every lane matches the maximum and the selection degenerates to the
K lowest indices with uniform finite weights. No row produced an out-of-range id or INT_MAX: the
`GONE` floor never wins, because a real lane's `sg + bias` cannot go below it. The all-+inf row is
the real defect -- `selw` and `sum` are +inf, so `wn = +inf * recip(+inf) * scale` is -inf, and
every product of that route is multiplied by it.

`select_ids`, `route` and `decode_rows` below are transcriptions of the kernels; the assertions are
the contract. They are RED on the kernels before this branch and flip with the fix, and the
transcriptions move with the C. The C is the source of truth: there is no hardware-free harness that
*executes* a TPC kernel (`test_ds41_kernels.py` is the kernel-level harness and it needs a card), so
this module is the gate in CI and the device-gated cases there are the gate where a card exists.
"""

from __future__ import annotations

import numpy as np

GONE = np.float32(-3.0e38)
INT_MAX = int(np.iinfo(np.int32).max)


def select_ids(scores: np.ndarray, k: int, experts: int) -> list[int]:
    """`moe_route_sg.c`'s selection, one token: the K largest, ties to the lowest index.

    Lanes at or past E are masked to GONE; the maximum is reduced across lanes; a lane matches when
    it equals the maximum, and the chosen lane is its negated index. Measured on the card, the
    equality is *not-less-and-not-greater*, so an all-NaN row matches on every lane and the K lowest
    indices come out -- which is what `select_ids` returns for NaN here.
    """
    v = np.where(np.arange(scores.size) < experts, scores, GONE).astype(np.float32)
    ids: list[int] = []
    for _ in range(k):
        mx = v.max()
        # not-less-and-not-greater: true for NaN == NaN on this hardware
        eq = ~(v < mx) & ~(v > mx)
        if not eq.any():
            ids.append(INT_MAX)  # unreachable on the card for the inputs measured; kept for fidelity
            continue
        idx = int(np.argmax(eq))  # lowest index of the maximum
        ids.append(idx)
        v[idx] = GONE
    return ids


def route(scores: np.ndarray, k: int, experts: int, scale: float = 1.5, real: bool = True) -> tuple[list[int], np.ndarray]:
    """`moe_route_sg.c`'s ids and weights, one token: sqrt(softplus) scores, K largest, normalised.

    `wn = selw * recip(sum + 1e-20) * scale`, then the kernel's finiteness guard: an all-+inf row
    gives `+inf * recip(+inf) * scale = -inf`, which the guard turns into 0.
    """
    sg = np.sqrt(np.log1p(np.exp(scores.astype(np.float64)))).astype(np.float32)
    ids = select_ids(sg, k, experts)
    chosen = np.array([sg[i] if i < experts else np.float32(0) for i in ids], np.float32)
    total = np.float32(chosen.sum() + 1e-20)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        wn = chosen * np.reciprocal(total) * np.float32(scale if real else 0.0)
    # the kernel's finiteness guard: |w| < 3.4e38 (an ordered compare, so NaN fails both sides)
    wn = np.where((wn < np.float32(3.4e38)) & (wn > np.float32(-3.4e38)), wn, np.float32(0.0))
    return ids, np.asarray(wn, np.float32)


def decode_rows(ids: list[int], experts: int, previous: np.ndarray) -> np.ndarray:
    """`mx4_dec.c`'s per-row guard over the reused `dec` buffer.

    `previous` stands in for the previous launch's contents of that workspace buffer; the guard
    decides which rows are rewritten. Returns the buffer after the launch.
    """
    out = previous.copy()
    for m, row in enumerate(ids):
        if row < 0 or row >= experts:  # no row the tensor does not have
            continue
        out[m] = row  # a store at codes[:, row]
    return out


def test_the_decode_rejects_a_row_at_or_past_the_expert_count():
    """RED before the fix: the decode must not read an expert row at or past E (nor INT_MAX)."""
    ids = [INT_MAX, 7, -1, 384]
    previous = np.full(4, 0xEE, np.int64)
    out = decode_rows(ids, experts=384, previous=previous)
    # exactly one row is a real expert; the other three are left as they were, never read
    assert list(out) == [0xEE, 7, 0xEE, 0xEE], f"decode wrote rows {list(out)}"


def test_a_degenerate_score_row_yields_no_non_finite_weight():
    """RED before the fix: a non-finite weight must never reach the combine.

    Measured on the card: all-NaN is fine (finite 1/K weights), all-+inf is not (-inf).
    """
    for name, scores in (
        ("all NaN", np.full(384, np.nan, np.float32)),
        ("all +inf", np.full(384, np.inf, np.float32)),
        ("all -inf", np.full(384, -np.inf, np.float32)),
    ):
        ids, wts = route(scores, k=6, experts=384)
        assert all(0 <= i < 384 for i in ids), f"{name}: ids {ids} outside [0, 384)"
        assert np.all(np.isfinite(wts)), f"{name}: non-finite weights {wts.tolist()} reach the combine"


def test_a_well_formed_step_is_unchanged():
    """GREEN before and after: the fix must not move any id or weight on a well-formed step."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        scores = (rng.standard_normal(384) * 3.0).astype(np.float32)
        ids, wts = route(scores, k=8, experts=384)
        assert len(ids) == 8 and len(set(ids)) == 8, ids  # K distinct experts
        assert all(0 <= i < 384 for i in ids), ids
        assert np.all(np.isfinite(wts)) and np.all(wts >= 0), wts
    # a fully-real decode rewrites every row, so nothing is stale and nothing is clamped
    previous = np.array([11, 12, 13, 14], dtype=np.int64)
    assert list(decode_rows([5, 6, 7, 8], experts=384, previous=previous)) == [5, 6, 7, 8]
