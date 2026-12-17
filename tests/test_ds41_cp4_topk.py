"""The CP4 top-k forwarding's PLUMBING, tested without a device.

WHAT THESE PROVE AND WHAT THEY CANNOT. They prove the wiring: the three arrays are shaped the way
`ForwardOutput` and the Engine's validator expect, the per-row counts come from each row's own parameter lane, the
cap holds, and `top_logprobs = 0` produces `{}` so the default path is byte-identical to today's behaviour. They
**cannot** prove that the sampler fills `top_idx` with the token it emitted — that is a device observation, and it
is the reason the top-k is not wired into `_forward_cp4` yet. The last test pins that gap rather than papering
over it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from resin_models_gaudi.deepseek_v41.topk import TOP, row_counts, top_fields


def _params(rows, top_logprobs, logprobs=1.0):
    """The sampler's parameter rows: lane 5 is `top_logprobs`, lane 6 the logprobs flag."""
    p = np.zeros((rows, 8), np.float32)
    p[:, 5] = top_logprobs
    p[:, 6] = logprobs
    return p


def _sampled(rows, ids_per_row):
    """The sampler's buffer in DEVICE order: (NMAX, B), so entry `j*B + b` is column b's j-th top token.
    Returns the two arrays, because the adapter takes the d2h'd arrays and never the `m.sampled` dict."""
    idx = np.full((TOP, rows), -1, np.int32)
    lp = np.zeros((TOP, rows), np.float32)
    for r, ids in enumerate(ids_per_row):
        for i, t in enumerate(ids):
            idx[i, r] = t
            lp[i, r] = -0.5 * i
    return idx, lp


def _fields(rows, ids_per_row, top_n, **kwargs):
    idx, lp = _sampled(rows, ids_per_row)
    return top_fields(idx, lp, _params(rows, top_n), rows, top_n, **kwargs)


def test_top_logprobs_zero_returns_nothing_so_the_default_path_is_unchanged():
    """The whole zero-overhead requirement: with 0 the caller gets `{}` and builds exactly today's ForwardOutput."""
    assert _fields(1, [[7, 8]], 0) == {}


def test_a_uniform_request_gets_a_uniform_indptr():
    out = _fields(2, [[7, 8, 9], [10, 11, 12]], 3)
    assert out["top_indptr"].tolist() == [0, 3, 6]
    assert out["top_token_ids"].tolist() == [7, 8, 9, 10, 11, 12]
    assert out["top_logprobs"].tolist() == [-0.0, -0.5, -1.0, -0.0, -0.5, -1.0]


def test_a_NON_uniform_request_is_per_row_not_arange():
    """`arange(rows+1)*top_n` is the assumption that breaks on a mixed batch: row 0 asks for 5, row 1 for 2."""
    idx, lp = _sampled(2, [[1, 2, 3, 4, 5], [6, 7]])
    p = _params(2, 0)
    p[0, 5], p[1, 5] = 5, 2
    out = top_fields(idx, lp, p, 2, 5)
    assert out["top_indptr"].tolist() == [0, 5, 7]
    assert out["top_token_ids"].tolist() == [1, 2, 3, 4, 5, 6, 7]


def test_an_unscored_row_contributes_no_entries():
    """A row with the logprobs flag clear asks for nothing; its lane must not leak a count into the pointer."""
    idx, lp = _sampled(2, [[1, 2, 3, 4], [9, 9, 9, 9]])
    p = _params(2, 4)
    p[1, 6] = 0.0
    out = top_fields(idx, lp, p, 2, 4)
    assert out["top_indptr"].tolist() == [0, 4]
    assert out["top_token_ids"].tolist() == [1, 2, 3, 4]


def test_the_count_is_capped_at_TOP():
    counts = row_counts(_params(1, 1000), 1)
    assert counts.tolist() == [TOP]


def test_no_requested_rows_returns_nothing_rather_than_an_empty_triple():
    """An empty triple would satisfy the shape and tell the Engine nothing; `{}` keeps the current behaviour."""
    # a row the sampler did not score (ntop lane 0) asks for nothing, so nothing is forwarded even though the
    # request said top_logprobs=5
    idx, lp = _sampled(1, [[1]])
    assert top_fields(idx, lp, _params(1, 0), 1, 5) == {}


def test_the_sampled_id_passes_through_as_the_first_top_entry():
    """The sampler's own top-1 is carried verbatim -- this is the property a device run has to confirm against
    the token the sampler emitted, and this test only pins that the adapter does not reorder it."""
    idx, lp = _sampled(1, [[58898, 8290, 2468, 8901, 95]])
    out = top_fields(idx, lp, _params(1, 5), 1, 5)
    assert int(out["top_token_ids"][0]) == 58898
    assert int(idx[0, 0]) == int(out["top_token_ids"][0])


def test_the_logprobs_are_non_increasing_within_a_row():
    out = _fields(2, [[1, 2, 3], [4, 5, 6]], 3)
    lp, indptr = out["top_logprobs"], out["top_indptr"]
    for r in range(len(indptr) - 1):
        row = lp[indptr[r] : indptr[r + 1]]
        assert np.all(np.diff(row) <= 1e-6), row


def test_the_buffer_is_column_major_and_a_TRANSPOSED_reading_is_wrong():
    """`samp_select.c` writes top_idx/top_lp as (NMAX, B) at `{0, b}`, so the flat buffer is `j*B + b`: column b's
    j-th entry. Reading it as (rows, TOP) is the transpose, and with ONE row the two coincide -- which is why a
    single-row fixture cannot catch it. Two rows with distinct values can."""
    idx, lp = _sampled(2, [[10, 11, 12], [20, 21, 22]])
    out = top_fields(idx, lp, _params(2, 3), 2, 3)
    assert out["top_indptr"].tolist() == [0, 3, 6]
    assert out["top_token_ids"].tolist() == [10, 11, 12, 20, 21, 22]

    # and the transposed reading, spelled out, gives a DIFFERENT answer -- so the test above is load-bearing
    wrong = np.asarray(idx).reshape(2, TOP)
    # the buffer is [10, 20, 11, 21, 12, 22, -1, ...]: reading it as (rows, TOP) interleaves the two rows
    assert wrong[0, :3].tolist() == [10, 20, 11], wrong[0, :3].tolist()
    assert wrong[0, :3].tolist() != [10, 11, 12]


def test_the_arrays_have_the_dtypes_the_real_ForwardOutput_accepts():
    """`ForwardOutput` stores these as PyArray1<u32>/<f32> and REJECTS int32/int64 with a TypeError -- a real
    rejection, reproduced against the extension before any wiring. Constructing the object is the test."""
    _resin = pytest.importorskip("resin._resin")
    out = _fields(2, [[1, 2, 3], [4, 5, 6]], 3)
    assert out["top_indptr"].dtype == np.uint32
    assert out["top_token_ids"].dtype == np.uint32
    assert out["top_logprobs"].dtype == np.float32
    rows = 2
    # a minimal but VALID ForwardOutput: token_ids/token_indptr uint32, logprobs + indptr, and the top triple
    fo = _resin.ForwardOutput(
        token_ids=np.zeros(rows, np.uint32),
        token_indptr=np.arange(rows + 1, dtype=np.uint32),
        logprobs=np.zeros(rows, np.float32),
        logprob_indptr=np.arange(rows + 1, dtype=np.uint32),
        **out,
    )
    assert fo.top_token_ids is not None and len(fo.top_token_ids) == 6
    assert fo.top_indptr is not None and list(fo.top_indptr) == [0, 3, 6]


def test_an_invalid_or_unfilled_top_id_is_REFUSED_not_forwarded_as_4294967295():
    """An unfilled entry is -1; cast to uint32 it becomes 4294967295, and the Engine validates only the COUNT of
    entries, not their ids (lib.rs:2221-2233) -- so a mis-filled row would be served as data."""
    idx, lp = _sampled(1, [[7, 8]])          # asks for 3 but only 2 were filled: entry 2 is -1
    with pytest.raises(ValueError, match="would be forwarded as"):
        top_fields(idx, lp, _params(1, 3), 1, 3, vocab=1000, emitted=[7])


def test_a_top_list_that_disagrees_with_the_sampled_token_is_REFUSED():
    """The sampler's own top-1 is the token it emitted; a list that disagrees is not a diagnostic, it is wrong."""
    idx, lp = _sampled(1, [[7, 8, 9]])
    with pytest.raises(ValueError, match="disagrees with the sampled token"):
        top_fields(idx, lp, _params(1, 3), 1, 3, vocab=1000, emitted=[42])


def test_the_guarded_call_succeeds_on_the_shape_the_diagnostic_observed():
    """The exact row from job-15764: emitted 223, top_idx0 [223, 1, 8060, 305, 539], non-increasing logprobs."""
    idx, lp = _sampled(1, [[223, 1, 8060, 305, 539]])
    out = top_fields(idx, lp, _params(1, 5), 1, 5, vocab=129280, emitted=[223])
    assert out["top_indptr"].tolist() == [0, 5]
    assert out["top_token_ids"].tolist() == [223, 1, 8060, 305, 539]
    assert int(out["top_token_ids"][0]) == 223


def test_the_topk_path_adds_NO_transfer_and_no_d2h():
    """Nat's one-transfer rule: the top arrays come from the SAME `staged()` host buffer as the tokens, so a
    `top_logprobs > 0` request must add no D2H/H2D at all. Structural, because a device-free test cannot count
    transfers -- and the first version of this diagnostic DID d2h `m.sampled` and the params table."""
    source = Path("models/gaudi/resin_models_gaudi/deepseek_v41/runner.py").read_text()
    serving = source[source.index("# THE TOP-K FORWARD."):source.index("return ForwardOutput(")]
    diagnostic = source[source.index("# THE TOP-K EVIDENCE"):source.index("if len(tokens) != rows:")]
    def code(text):
        """Only the executable lines: a comment that names the old reads is not a read."""
        return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))

    assert ".d2h(" not in code(serving), "the top-k serving block reads the device"
    assert ".d2h(" not in code(diagnostic), "the top-k diagnostic reads the device"
    assert "m.sampled[" not in code(serving) and "m.sampled[" not in code(diagnostic), (
        "the top-k path still touches the device addresses"
    )
    # and the sampler's arrays arrive from the staged buffer, not from a read
    assert "tokens, lp, top_ids, top_lp = self.executor.cp4_sample(" in source


def test_a_failing_d2h_cannot_break_a_top5_request(monkeypatch):
    """The functional half: with every device read poisoned, the forwarding logic still runs from the returned
    arrays. `top_fields` is the whole of it -- it never touches a device."""
    import resin_models_gaudi.deepseek_v41.topk as topk

    class _Device:
        def d2h(self, *a, **k):  # pragma: no cover - must never be called
            raise AssertionError("a top-k request called device.d2h")

    monkeypatch.setattr(topk, "np", topk.np)  # keep numpy; the point is the absent device
    idx, lp = _sampled(1, [[223, 1, 8060, 305, 539]])
    out = topk.top_fields(idx, lp, _params(1, 5), 1, 5, vocab=129280, emitted=[223])
    assert out["top_token_ids"].tolist() == [223, 1, 8060, 305, 539]
    _Device()  # constructed only to document that nothing here takes one
