"""DeepSeek-V4.1's native step fill (``resin._resin.Ds41Fill``, the ``gaudi`` feature) writes the same host tables,
byte for byte, and returns the same op counts as the numpy fill it replaced (``ds41_reference``:
``_fill_positions``, ``_fill_tokens``, ``_fill_draft``), on CPU: a model object with the checkpoint's geometry and every bucket's tables, no card. Decode
and verify steps, prefill chunks, the tokens of a prepared step, and DSpark drafts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import resin._resin as native
from resin_models_gaudi.deepseek_v41.model import _native_rows

CHECKPOINT = Path(os.environ.get("DS41_CHECKPOINT", ""))
pytestmark = [
    pytest.mark.skipif(
        not os.environ.get("DS41_CHECKPOINT") or not (CHECKPOINT / "config.json").exists(),
        reason="DS41_CHECKPOINT is not set",
    ),
    pytest.mark.skipif(
        not hasattr(native, "Ds41Fill"), reason="resin built without the gaudi feature"
    ),
]


def model(max_seq_len: int = 40_000, cfg=None):
    """The reference model with every bucket's tables. ``cfg`` lets a caller pass the geometry itself, which
    is how `tests/test_ds41_table_coverage.py` runs this fixture with no checkpoint on the box."""
    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin.models.deepseek_v41.engram import EngramHash
    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS, CacheGeometry
    from resin_models_gaudi.deepseek_v41.rope import cs_table, layer_frequencies

    if cfg is None:
        cfg = DeepSeekV41Config.from_hugging_face(
            json.loads((CHECKPOINT / "config.json").read_text())
        )
    from ds41_reference import ReferenceModel

    m = object.__new__(ReferenceModel)
    m.cfg, m.engram = cfg, "card"
    m.n_layers = cfg.num_hidden_layers
    m.stages, m.block = cfg.num_nextn_predict_layers, cfg.dspark_block_size
    m.geo = CacheGeometry.from_config(
        cfg, layers=m.n_layers, max_write=M.TMAX, draft_layers=m.stages
    )
    # the fill reads only the head count
    setattr(m, "d", SimpleNamespace(heads=cfg.num_attention_heads // 8))
    m.engram_layers = tuple(e for e in cfg.engram_layer_ids if e < m.n_layers)
    m.freqs = {r: layer_frequencies(cfg, r) for r in (0, 1)}
    m.max_seq_len = max_seq_len
    m.kmax = -(-(max_seq_len + M.TMAX) // 4096) * 4096
    m._cs_all = {r: cs_table(np.arange(m.kmax), m.freqs[r]) for r in (0, 1)}
    m.pages = m.kmax // PAGE_TOKENS
    m.kb = -(-m.kmax // 8 // 4096) * 4096
    m.kc = cfg.candidate_topk_blocks * 8 if cfg.candidate_source_layer >= 0 else 0
    rng = np.random.default_rng(0)
    n = cfg.engram_max_ngram_size
    layers = len(cfg.engram_layer_ids)
    m._hash = EngramHash(
        token_map=rng.integers(0, 100_000, cfg.vocab_size, dtype=np.int64),
        pad_id=7,
        pad_token=0,  # any token the map holds; only the runner's record reads it
        multipliers=rng.integers(1, 1 << 62, (layers, n), dtype=np.int64),
        primes=rng.integers(1000, 1 << 20, (layers, n - 1, cfg.engram_n_heads), dtype=np.int64),
        offsets=rng.integers(0, 1 << 20, (layers, (n - 1) * cfg.engram_n_heads), dtype=np.int64),
    )
    m.tables = {s: M._Tables(s, m) for s in m.shapes}
    size = max(tb.nbytes for tb in m.tables.values())
    m.host = [np.zeros(size, np.uint8) for _ in range(2)]
    for tb in m.tables.values():
        for h in m.host:
            tb.bind(h)
    m._layer_rows = np.array(
        [m.geo.layer_offset(k) for k in range(m.n_layers + m.stages)], np.int64
    )
    m._native = m._native_fill()
    assert m._native is not None
    return m


def plan(m, t: int, rng, far: bool):
    """A random decode step of ``t`` columns: rows of one column (plain decode) or of several (verify)."""
    from resin_models_gaudi.deepseek_v41.cache import HISTORY_TOKENS, PAGE_TOKENS
    from resin_models_gaudi.deepseek_v41.model import Row

    reals = []
    while sum(reals) < t:
        reals.append(int(rng.choice([1, 1, 1, 2, 4])))
    reals[-1] -= sum(reals) - t
    if reals[-1] == 0:
        reals.pop()
    if rng.random() < 0.5:  # a step need not fill its bucket
        reals = reals[: max(1, len(reals) - int(rng.integers(0, 2)))]
    rows, positions, column = [], [], 0
    span = (17_000, m.max_seq_len - 64) if far else (0, 9_000)
    for real in reals:
        pos0 = int(rng.integers(*span))
        last = (pos0 + real - 1) // PAGE_TOKENS
        first = max(0, last - int(rng.integers(1, 18)))
        blocks = last - first + 1
        history = (pos0 + real - 1) // HISTORY_TOKENS + 1
        before = rng.integers(0, m.cfg.vocab_size, min(3, pos0))
        rows.append(
            Row(
                column,
                pos0,
                real,
                rng.integers(0, 1 << 20, blocks) * 2 + 1,
                rng.integers(0, 1 << 16, blocks),
                first,
                rng.integers(0, 1 << 22, history),
                before,
            )
        )
        positions.extend(range(pos0, pos0 + real))
        column += real
    tokens = rng.integers(0, m.cfg.vocab_size, len(positions))
    return rows, np.array(positions, np.int64), tokens


@pytest.mark.parametrize("far", [False, True], ids=["near", "far"])
def test_native_fill_matches_numpy(far):
    from resin_models_gaudi.deepseek_v41.model import DECODE_BUCKETS, Shape

    m = model()
    rng = np.random.default_rng(1 + far)
    for t in DECODE_BUCKETS:
        tb = m.tables[Shape(t, False)]
        for case in range(12):
            rows, positions, tokens = plan(m, t, rng, far)
            single = all(r.real == 1 for r in rows)
            for with_tokens in (True, False):
                # the device's tokens (None) only for rows of one column
                for given in (tokens, None) if single else (tokens,):
                    noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
                    for h in m.host:
                        h[:] = noise
                    want = m._fill_positions(0, tb, positions, rows)
                    if with_tokens:
                        m._fill_tokens(0, tb, given, len(positions), rows)
                    got = native_fill(m, 1, tb, given, positions, rows, with_tokens)
                    same(m, tb, f"T={t} case {case}")
                    same_counts(want, got)


def test_native_fill_mixed_batch_writes_the_per_column_prefilter_count():
    """The prefiltered selection scans `ix_visc` packed entries per column; that count is
    min(8 * ceil(vis / 8), 8 * PREFILTER_BLOCKS) for a live column of the candidate ratio's step (0 for a dead
    one, `kc` for the sparse arm). It used to be the constant 8 * PREFILTER_BLOCKS for every column, so a column
    with fewer visible entries than INDEX_TOP had its threshold fall to the -3e38 padding and its list filled
    with padding positions (the c01edf0 bug).

    The production case is a MIXED-LENGTH batch at long context: one long row turns the step's `pfsel` on
    (>= PREFILTER_MIN_CHUNKS tiles), while a short row keeps `sparse` false (sparse needs EVERY column past
    `kc`). Nothing else reaches the non-sparse prefilter branch -- a single-row step past the gate is sparse --
    which is why no other fill test covered it."""
    from resin_models_gaudi.deepseek_v41.cache import HISTORY_TOKENS, PAGE_TOKENS
    from resin_models_gaudi.deepseek_v41.model import PREFILTER_BLOCKS, Row, Shape

    def row(column: int, pos0: int) -> Row:
        last = pos0 // PAGE_TOKENS
        first = max(0, last - 2)
        blocks = last - first + 1
        history = pos0 // HISTORY_TOKENS + 1
        return Row(
            column, pos0, 1,
            rng.integers(0, 1 << 20, blocks) * 2 + 1, rng.integers(0, 1 << 16, blocks), first,
            rng.integers(0, 1 << 22, history), rng.integers(0, m.cfg.vocab_size, 3),
        )  # fmt: skip

    m = model()
    rng = np.random.default_rng(11)
    t = 2
    tb = m.tables[Shape(t, False)]
    rows = [row(0, 40_000), row(1, 100)]
    positions = np.array([40_000, 100], np.int64)
    tokens = rng.integers(0, m.cfg.vocab_size, t)
    noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
    for h in m.host:
        h[:] = noise
    want = m._fill_positions(0, tb, positions, rows)
    m._fill_tokens(0, tb, tokens, t, rows)
    got = native_fill(m, 1, tb, tokens, positions, rows, True)
    same(m, tb, "mixed batch")
    same_counts(want, got)
    # the step is in the non-sparse prefilter branch, and the short column's count is its OWN blocks
    assert want["pfsel", 1] == 1 and want["sparse"] is False
    assert want["pfsel", 2] == 0  # ratio 2 sees half the keys: 10 tiles, below the gate
    # the write is the candidate ratio's only (ratio 1), and it is ONE table for both ratios
    visc = np.frombuffer(m.host[0], np.int32, count=t, offset=tb.off["ix_visc"])
    assert visc.tolist() == [8 * PREFILTER_BLOCKS, 8 * ((101 + 7) // 8)]


def native_fill(m, k: int, tb, tokens, positions, rows, with_tokens: bool) -> dict:
    """``Ds41Fill.fill`` of host copy ``k``, its counts as the reference fill returns them."""
    out = m._native.fill(
        tb.shape.T, m.host[k], *_native_rows(rows), np.asarray(positions, np.int64),
        None if tokens is None else np.asarray(tokens, np.int64), with_tokens, tb.shape.prefill,
    )  # fmt: skip
    sparse, cand, ixc, pfsel1, pfsel2, ix1, ix2, pf1, pf2, dense1, dense2 = out
    counts = {"sparse": sparse, "cand": cand, 1: ix1, 2: ix2}
    if sparse:
        counts["ixc"] = ixc
    for ratio, pfsel, pf, dense in ((1, pfsel1, pf1, dense1), (2, pfsel2, pf2, dense2)):
        counts["pfsel", ratio], counts["pf", ratio], counts["dense", ratio] = pfsel, pf, dense
    return counts


def same(m, tb, case: str) -> None:
    a, b = m.host[0][: tb.nbytes], m.host[1][: tb.nbytes]
    if not np.array_equal(a, b):
        bad = int(np.flatnonzero(a != b)[0])
        name = max((o, n) for n, o in tb.off.items() if o <= bad)[1]
        raise AssertionError(f"{case}: first byte {bad} differs, in table {name}")


def same_counts(want: dict, got: dict) -> None:
    keys = {"sparse", "cand", 1, 2} | {
        (kind, r) for kind in ("pfsel", "pf", "dense") for r in (1, 2)
    }
    if want["sparse"]:
        keys.add("ixc")
    assert {key: want[key] for key in keys} == {key: got[key] for key in keys}


def prefill_row(m, rng, n: int, pos0: int):
    """One prefill chunk of ``n`` tokens from ``pos0``: its WINDOW blocks from the oldest a window can reach."""
    from resin_models_gaudi.deepseek_v41.cache import HISTORY_TOKENS, PAGE_TOKENS
    from resin_models_gaudi.deepseek_v41.model import Row

    last = (pos0 + n - 1) // PAGE_TOKENS
    first = max(0, pos0 // PAGE_TOKENS - int(rng.integers(1, 3)))
    blocks = last - first + 1
    history = (pos0 + n - 1) // HISTORY_TOKENS + 1
    return Row(
        0, pos0, n,
        rng.integers(0, 1 << 20, blocks) * 2 + 1, rng.integers(0, 1 << 16, blocks), first,
        rng.integers(0, 1 << 22, history), rng.integers(0, m.cfg.vocab_size, min(3, pos0)),
    )  # fmt: skip


@pytest.mark.parametrize("span", ["start", "dense", "listed", "prefiltered"])
def test_native_prefill_fill_matches_numpy(span):
    """Prefill chunks of every bucket: from the sequence's start, while the compressed entries fit the dense
    attention, past it, and past the prefilter's threshold."""
    from resin_models_gaudi.deepseek_v41.model import PREFILL_BUCKETS, Shape

    m = model()
    rng = np.random.default_rng(["start", "dense", "listed", "prefiltered"].index(span))
    lo, hi = {"start": (0, 1), "dense": (1, 1500), "listed": (4500, 9000),
              "prefiltered": (24_000, 36_000)}[span]  # fmt: skip
    seen = set()
    for t in PREFILL_BUCKETS:
        tb = m.tables[Shape(t, True)]
        for case in range(6):
            n = int(rng.integers(max(1, t // 4 + 1), t + 1)) if t > 32 else int(rng.integers(1, 33))
            pos0 = int(rng.integers(lo, hi))
            row = prefill_row(m, rng, n, pos0)
            positions = pos0 + np.arange(n)
            tokens = rng.integers(0, m.cfg.vocab_size, n)
            noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
            for h in m.host:
                h[:] = noise
            want = m._fill_positions(0, tb, positions, [row])
            m._fill_tokens(0, tb, tokens, n, [row])
            got = native_fill(m, 1, tb, tokens, positions, [row], True)
            same(m, tb, f"{span} T={t} case {case}")
            same_counts(want, got)
            # the bucketed chain's recipes this step needs (its index arm takes ceil(chunks/G) recipe launches)
            used = want[1]
            seen.add((used > 1, want["dense", 1], want["dense", 2]))
    # each span reaches the variant it names
    if span == "prefiltered":
        assert (True, False, False) in seen
    if span == "dense":
        assert any(dense for _, dense, _ in seen)


def test_native_tokens_of_a_prepared_step_match_numpy():
    """A verify step's tables come in two parts: positions while the device drafts, then the tokens."""
    from resin_models_gaudi.deepseek_v41.model import Shape

    m = model()
    rng = np.random.default_rng(5)
    for t in (4, 8, 16):
        tb = m.tables[Shape(t, False)]
        for case in range(6):
            rows, positions, tokens = plan(m, t, rng, far=bool(case % 2))
            noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
            for h in m.host:
                h[:] = noise
            m._fill_positions(0, tb, positions, rows)
            m.host[1][:] = m.host[0]
            m._fill_tokens(0, tb, tokens, len(positions), rows)
            m._native.fill_tokens(
                tb.shape.T, m.host[1], *_native_rows(rows), len(positions),
                np.asarray(tokens, np.int64), tb.shape.prefill,
            )  # fmt: skip
            same(m, tb, f"T={t} case {case}")


def test_native_draft_fill_matches_numpy():
    from resin_models_gaudi.deepseek_v41.model import Shape, bucket

    m = model()
    rng = np.random.default_rng(6)
    K = m.block
    for B in (1, 2):
        tb = m.tables[Shape(bucket(B * K, False), False)]
        for case in range(8):
            rows = [prefill_row(m, rng, 1, int(rng.integers(0, 30_000) if case else 0)) for _ in range(B)]
            anchors = rng.integers(0, m.cfg.vocab_size, B)
            noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
            for h in m.host:
                h[:] = noise
            m._fill_draft(0, tb, anchors, rows)
            from resin_models_gaudi.deepseek_v41.model import _native_rows

            _, pos0, _, first, window_indptr, window, *_ = _native_rows(rows)
            m._native.fill_draft(tb.shape.T, m.host[1], pos0, first, window_indptr, window,
                                 anchors.astype(np.int64), K, m.cfg.dspark_noise_token_id, m.stages)  # fmt: skip
            same(m, tb, f"B={B} case {case}")


def test_verify_rows_store_every_even_pending_state():
    """A verify row (several columns) stores the pending state of each even position in its slot, and a row
    starting at an odd position reads the slot of the position before it."""
    from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS, PENDING_SLOTS
    from resin_models_gaudi.deepseek_v41.model import Row, Shape

    m = model()
    tb = m.tables[Shape(8, False)]
    geo = m.geo
    # row 0: positions 1000 .. 1003 (even start); row 1: positions 1537 .. 1540 (odd start, after block 11)
    rows = []
    for column, pos0 in ((0, 1000), (4, 1537)):
        first = pos0 // PAGE_TOKENS - 2
        rows.append(Row(column, pos0, 4, np.arange(3) + 7, np.arange(3) + 100 * (column + 1), first,
                        np.arange(8) + 3, np.zeros(3, np.int64)))  # fmt: skip
    positions = np.concatenate([np.arange(p, p + 4) for p in (1000, 1537)])
    m._fill_positions(0, tb, positions, rows)
    npend = len(geo.pending_owners)
    for i, o in enumerate(geo.pending_owners):
        pend = tb.v[0][f"cmp_rows.{o}"]
        groups = tb.v[0][f"cmp_groups.{o}"]
        for c, p in enumerate(positions):
            block = rows[c // 4].window_id(p)
            want = (
                (block * npend + i) * PENDING_SLOTS + p // 2 % PENDING_SLOTS
                if p % 2 == 0
                else -1
            )
            assert pend[c] == want, (c, p)
        # row 1's first group (1536, 1537): token a from the slot of 1536 in the block of 1536
        g = [k for k in range(groups.shape[0]) if groups[k, 1] == 4][0]
        assert groups[g, 0] == -1
        prev = rows[1].window_id(1536)
        assert (
            groups[g, 2]
            == (prev * npend + i) * PENDING_SLOTS + 1536 // 2 % PENDING_SLOTS
        )
        # row 0's groups are inside the step
        for k in range(groups.shape[0]):
            if groups[k, 1] in (1, 3):
                assert groups[k, 0] == groups[k, 1] - 1 and groups[k, 2] == 0


def _untouched(m, tb, poison_runs):
    """The bytes the fill leaves untouched, exactly: two fills of the same plan over host copies poisoned with
    different values. A written byte holds the same value in both runs, so only a byte the fill skipped can
    still hold run A's poison in A and run B's poison in B — no false positives."""
    a, b = poison_runs
    return (a == _POISON[0]) & (b == _POISON[1])


_POISON = (0xAB, 0x5A)


def _poisoned_fill(m, tb, plan, poison):
    for h in m.host:
        h[: tb.nbytes] = poison
    positions, rows, tokens, with_tokens, draft = plan
    if draft is None:
        m._native.fill(
            tb.shape.T, m.host[0], *_native_rows(rows), np.asarray(positions, np.int64),
            None if tokens is None else np.asarray(tokens, np.int64), with_tokens,
            tb.shape.prefill,
        )  # fmt: skip
    else:
        anchors, K = draft
        _, pos0, _, first, windptr, window, *_ = _native_rows(rows)
        m._native.fill_draft(
            tb.shape.T, m.host[0], pos0, first, windptr, window, np.asarray(anchors, np.int64),
            K, m.cfg.dspark_noise_token_id, m.stages,
        )  # fmt: skip
    return m.host[0][: tb.nbytes].copy()


def test_the_zero_ranges_are_never_written():
    """The invariant a device-side clear rests on: **no byte of `Tables::zero` is ever written by the fill.**

    `zero` names the byte ranges the step's table image is cleared in, and on this engine the clear runs on the
    device, after the upload that carries the fill's writes. So a byte of `zero` that the fill writes is a byte
    the clear erases — which is exactly what `f07d5dc` shipped: `zero` was the complement of the wholly-written
    table families, i.e. most of the image, so every step erased its own `meta`, rope tables, row tables and
    query-block records, and every prompt answered 'cccccccc'. This gate is the one that would have caught it.

    Two poisons, so a written byte cannot be mistaken for an untouched one: a byte is untouched iff it still
    holds poison A after the A run and poison B after the B run (a written byte holds the same value in both).

    WHAT IT COVERS TODAY: NOTHING. `_Tables.zero` is `[]` (the fill writes every byte the device reads), so
    the loop below `continue`s for every shape and this test passes without measuring anything. It stays
    because the invariant it states is the one a non-empty `zero` list would rest on -- it would fire on a
    `zero` range the fill writes, which is what `f07d5dc` shipped -- and deleting it would leave that
    unguarded for the day a range comes back. The coverage that replaces it while the list is empty is
    `tests/test_ds41_table_coverage.py`, which is CHECKPOINT-FREE and therefore runs in CI; this file is
    skipped there by its module-level `pytestmark`.
    """
    from resin_models_gaudi.deepseek_v41.model import (
        DECODE_BUCKETS,
        PREFILL_BUCKETS,
        Shape,
        bucket,
    )

    m = model()
    rng = np.random.default_rng(11)
    plans = {}
    for t in DECODE_BUCKETS:
        for case in range(2):
            rows, positions, tokens = plan(m, t, rng, far=bool(case))
            single = all(r.real == 1 for r in rows)
            plans.setdefault(Shape(t, False), []).append(
                (positions, rows, tokens, True, None)
            )
            if single:  # a prepared step's tokens come from the device
                plans[Shape(t, False)].append((positions, rows, None, False, None))
    for t in PREFILL_BUCKETS:
        for case in range(2):
            n = int(rng.integers(max(1, t // 4 + 1), t + 1)) if t > 32 else int(rng.integers(1, 33))
            pos0 = int(rng.integers(0, 30_000))
            plans.setdefault(Shape(t, True), []).append(
                (pos0 + np.arange(n), [prefill_row(m, rng, n, pos0)],
                 rng.integers(0, m.cfg.vocab_size, n), True, None)  # fmt: skip
            )
    for b in (1, 2):  # a draft step writes less of the same shape
        shape = Shape(bucket(b * m.block, False), False)
        for case in range(2):
            rows = [prefill_row(m, rng, 1, int(rng.integers(0, 30_000)) if case else 0) for _ in range(b)]
            plans.setdefault(shape, []).append(
                (None, rows, None, False, (rng.integers(0, m.cfg.vocab_size, b), m.block))
            )

    for shape, cases in plans.items():
        tb = m.tables[shape]
        if not tb.zero:
            continue
        cleared = np.zeros(tb.nbytes, bool)
        for a, b in tb.zero:
            cleared[a:b] = True
        for case, p in enumerate(cases):
            untouched = _untouched(m, tb, [
                _poisoned_fill(m, tb, p, _POISON[0]),
                _poisoned_fill(m, tb, p, _POISON[1]),
            ])  # fmt: skip
            erased = cleared & ~untouched
            if erased.any():
                first = int(np.flatnonzero(erased)[0])
                name = max((o, n) for n, o in tb.off.items() if o <= first)[1]
                raise AssertionError(
                    f"T={shape.T} prefill={shape.prefill} case {case}: {int(erased.sum())} bytes of the "
                    f"cleared range are written by the fill, so the clear erases them; first at {first} "
                    f"in table {name}"
                )


def test_the_cmp_groups_table_is_written_whole():
    """`ds_cpool.c`'s index space is `[G]` with `G = shape.groups2`, so it reads EVERY ratio-2 group -- and a
    group this step does not complete must be a padded `[-1, 0, 0, 0]`, never the previous step's indices.

    Before the fill wrote the tail, the only thing discarding the stale read was `cmp_store`'s -1 plus
    `ds_store_f4.c`'s `if (lat0 < 0) continue`: one table's read safety enforced by another table's sentinel,
    so a change to that sentinel would have started consuming stale latents with nothing to notice. Two
    assertions, in that order: the table is written whole (no byte of it is untouched by the fill), and a
    padded group is the padded value.
    """
    from resin_models_gaudi.deepseek_v41.model import Shape

    m = model()
    rng = np.random.default_rng(21)
    for t in (8, 16):
        tb = m.tables[Shape(t, False)]
        cases = []
        for case in range(3):
            rows, positions, tokens = plan(m, t, rng, far=bool(case % 2))
            cases.append((positions, rows, tokens, True, None))
        untouched = np.zeros(tb.nbytes, bool)
        for case in cases:
            untouched |= _untouched(
                m,
                tb,
                [
                    _poisoned_fill(m, tb, case, _POISON[0]),
                    _poisoned_fill(m, tb, case, _POISON[1]),
                ],
            )
        # the last fill's own values are what the views hold now, so re-run one case unpoisoned
        _poisoned_fill(m, tb, cases[0], 0x00)
        for owner in m.geo.pending_owners:
            name = f"cmp_groups.{owner}"
            dims = tb.spec[name][1]
            lo = tb.off[name]
            hi = lo + 4 * int(np.prod(dims))
            assert not untouched[lo:hi].any(), (
                f"T={t} {name}: {int(untouched[lo:hi].sum())} of {hi - lo} bytes are never written by the "
                f"fill; `ds_cpool` reads all {dims[0]} groups, so the tail is a stale read"
            )
            # and the padded groups are the padded value, not a stale index
            groups = tb.v[0][name]
            odd = [c for c, position in enumerate(cases[0][0]) if int(position) % 2 == 1]
            for g in range(len(odd), dims[0]):
                assert groups[g].tolist() == [-1, 0, 0, 0], (t, name, g, groups[g].tolist())



def test_a_draft_step_is_media_INDEPENDENT():
    """The guard that replaces a retracted defect. v41-mechanisms first reported that `fill_draft` wrote real
    token ids where `fill_impl` writes the pad token, so a draft anchor inside an image span would hash a
    different Engram row than the target. That chain is broken at its second link: the Engram launches exist only
    at the backbone's `engram_layers` ([1, 14], `model.py:3849-3854`) and the DSpark stages are layers 40-42, so
    **no draft-stage graph reads `tables.engram`** and the draft never hashes.

    So the claim to pin is the opposite of the one that was retracted: a draft step's table image must be
    IDENTICAL whether or not a media span covers its positions. If this ever differs, some draft input IS
    image-sensitive and the mask question is live again -- which is exactly when someone must come back here
    rather than rediscover it in a serving number.
    """
    from resin_models_gaudi.deepseek_v41.model import Shape, _native_rows, bucket

    m = model()
    K = m.block
    tb = m.tables[Shape(bucket(K, False), False)]
    rng = np.random.default_rng(23)
    rows = [prefill_row(m, rng, 1, 0)]
    anchors = np.array([4242], np.int64)
    _, pos0, _, first, windptr, window, *_ = _native_rows(rows)

    def fill(media):
        for h in m.host:
            h[: tb.nbytes] = 0
        m._native.fill_draft(
            tb.shape.T, m.host[0], pos0, first, windptr, window, anchors, K,
            m.cfg.dspark_noise_token_id, m.stages, media,
        )  # fmt: skip
        return m.host[0][: tb.nbytes].copy()

    empty = fill(None)
    # a span covering the row's own position: if any draft input were image-sensitive this changes the image
    span = np.array([0, int(pos0[0]), int(pos0[0]) + 1], np.int64)
    covered = fill(span)
    assert np.array_equal(empty, covered), (
        "a draft step's table image changed when a media span covered its position: some draft input is "
        "image-sensitive, so the media mask question is live again"
    )
