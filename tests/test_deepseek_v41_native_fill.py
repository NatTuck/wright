"""DeepSeek-V4.1's native step fill (``resin._resin.Ds41Fill``, the ``gaudi`` feature) writes the same host tables,
byte for byte, and returns the same op counts as the numpy fill it replaced (``ds41_reference``:
``_fill_positions``, ``_fill_tokens``, ``_fill_draft``), on CPU: a model object with the checkpoint's geometry and every bucket's tables, no card. Decode
and verify steps, prefill chunks (with bounded replay's floor), the tokens of a prepared step, and DSpark drafts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import resin._resin as native
from resin_models_gaudi.deepseek_v41.model import _R_ZERO, _REGISTERS, _native_rows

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


def model(max_seq_len: int = 40_000):
    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin.models.deepseek_v41.engram import EngramHash
    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS, CacheGeometry
    from resin_models_gaudi.deepseek_v41.rope import cs_table, layer_frequencies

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


def native_fill(m, k: int, tb, tokens, positions, rows, with_tokens: bool, floor=None) -> dict:
    """``Ds41Fill.fill`` of host copy ``k``, its counts as the reference fill returns them."""
    out = m._native.fill(
        tb.shape.T, m.host[k], *_native_rows(rows), np.asarray(positions, np.int64),
        None if tokens is None else np.asarray(tokens, np.int64), with_tokens, tb.shape.prefill, floor,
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
    attention, past it, and past the prefilter's threshold; with and without a replay floor."""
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
            floor = int(rng.integers(max(0, pos0 - 300), pos0 + 1)) if case % 2 else None
            noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
            for h in m.host:
                h[:] = noise
            want = m._fill_positions(0, tb, positions, [row])
            m._fill_tokens(0, tb, tokens, n, [row])
            if floor is not None:
                slots = tb.v[0]["slots"]
                slots[slots[:, 0] >= 0, 6] = floor
            got = native_fill(m, 1, tb, tokens, positions, [row], True, floor)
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
    positions, rows, tokens, with_tokens, floor, draft = plan
    if draft is None:
        m._native.fill(
            tb.shape.T, m.host[0], *_native_rows(rows), np.asarray(positions, np.int64),
            None if tokens is None else np.asarray(tokens, np.int64), with_tokens,
            tb.shape.prefill, floor,
        )  # fmt: skip
    else:
        anchors, K = draft
        _, pos0, _, first, windptr, window, *_ = _native_rows(rows)
        m._native.fill_draft(
            tb.shape.T, m.host[0], pos0, first, windptr, window, np.asarray(anchors, np.int64),
            K, m.cfg.dspark_noise_token_id, m.stages,
        )  # fmt: skip
    return m.host[0][: tb.nbytes].copy()


def _device_written(tb, layers: int) -> np.ndarray:
    """The tables the device writes itself, so the fill's leaving them untouched is by design: the
    compressed-page tables, the index chain's per-group records and group bases (`ds_ix_gslot`), and the
    window slots' key counts. Everything else the fill leaves untouched must be inside ``zero``."""
    mask = np.zeros(tb.nbytes, bool)
    names = ["cmp_blocks1", "cmp_blocks2", "ix1.rec", "ix2.rec", "ix1.gb", "ix2.gb"]
    names += [f"win_pos.{layer}" for layer in range(layers)]
    for n in names:
        if n in tb.off:
            off = tb.off[n]
            mask[off : off + 4 * int(np.prod(tb.spec[n][1]))] = True
    return mask


def test_the_zero_ranges_are_never_written():
    """The invariant a device-side clear rests on: **no byte of `Tables::zero` is ever written by the fill.**

    `zero` names the byte ranges the step's table image is cleared in, and on this engine the clear runs on the
    device, after the upload that carries the fill's writes. So a byte of `zero` that the fill writes is a byte
    the clear erases — which is exactly what `f07d5dc` shipped: `zero` was the complement of the wholly-written
    table families, i.e. most of the image, so every step erased its own `meta`, rope tables, row tables and
    query-block records, and every prompt answered 'cccccccc'. This gate is the one that would have caught it.

    Two poisons, so a written byte cannot be mistaken for an untouched one: a byte is untouched iff it still
    holds poison A after the A run and poison B after the B run (a written byte holds the same value in both).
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
                (positions, rows, tokens, True, None, None)
            )
            if single:  # a prepared step's tokens come from the device
                plans[Shape(t, False)].append((positions, rows, None, False, None, None))
    for t in PREFILL_BUCKETS:
        for case in range(2):
            n = int(rng.integers(max(1, t // 4 + 1), t + 1)) if t > 32 else int(rng.integers(1, 33))
            pos0 = int(rng.integers(0, 30_000))
            floor = int(rng.integers(max(0, pos0 - 300), pos0 + 1)) if case else None
            plans.setdefault(Shape(t, True), []).append(
                (pos0 + np.arange(n), [prefill_row(m, rng, n, pos0)],
                 rng.integers(0, m.cfg.vocab_size, n), True, floor, None)  # fmt: skip
            )
    for b in (1, 2):  # a draft step writes less of the same shape
        shape = Shape(bucket(b * m.block, False), False)
        for case in range(2):
            rows = [prefill_row(m, rng, 1, int(rng.integers(0, 30_000)) if case else 0) for _ in range(b)]
            plans.setdefault(shape, []).append(
                (None, rows, None, False, None, (rng.integers(0, m.cfg.vocab_size, b), m.block))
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


def test_every_skipped_position_of_a_replayed_chunk_has_its_window_rows_zeroed():
    """#8: whatever chunk of a request runs with bounded replay, the positions it skips have their upper-layer
    window rows ZEROED before the kept columns' windows read them -- never left to an earlier owner.

    Bounded replay runs "the layers after the cut" from `floor` on, so only the kept columns are computed by
    the attention/FFN stack, and the window KV of the layers at and after the cut for ``[pos0, floor)`` is
    never written. Every kept column's sliding window reaches back 127 positions over them, and after the
    first block reuse those rows hold a previous owner's bytes. Measured on the card (issue #8): chunk
    1,536..1,831 with the floor at 1,576 skipped 1,536..1,575; the kept span's window attention read a row
    there carrying e4m3 NaN codes in exactly the layer where the first non-finite residual appeared (layer
    20), and the request collapsed to token 0. The bytes were another owner's (the storm dump and the clean
    dump one step later are byte-identical on them), so the *read* is the bug.

    The upper layers' rows of the skipped span cannot be written without running those layers, so the replay
    requires them to be "nothing" -- a cold start's zero row -- and fix B restores that on every replayed
    chunk: ``Ds41Executor::replay_chunk`` zeroes the code rows AND their f32 scale words (``0.0 * NaN`` is
    NaN) with the startup memset's own primitive, before the kept pass.

    Both directions of the hole, so the rule cannot pass by disabling replay or by skipping only one chunk
    kind: a cache hit's tail chunk (the request's first chunk) and a cold prompt's second chunk replay
    alike. This is the fill-level view: the runs the executor takes (``Ds41Fill.zero_win``, the same
    function) cover every skipped position's code row and scale word of every layer from the cut on, of the
    block the row's own table names, and nothing else. The card runs the same program in
    ``models/gaudi/tests/test_ds41_replay_zero.py``.
    """
    from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS
    from resin_models_gaudi.deepseek_v41.model import (
        PREFILL_BUCKETS,
        Shape,
        _native_rows,
    )

    m = model()
    rng = np.random.default_rng(8)
    t = 1024  # the bucket a 700-column chunk lands in
    tb = m.tables[Shape(t, True)]
    # The SUFFIX boundary is `floor` (the last `replay` columns); the span the replay actually keeps starts
    # `sliding_window - 1` earlier, at `wfloor`, so that the suffix's first column has its whole window inside
    # real keys. The zero runs follow `wfloor`, not `floor` -- that is the fix this test now enforces.
    window = m.cfg.sliding_window
    replay = m.replay if hasattr(m, "replay") else 256
    chunk_start, n_chunk, floor = 1536, 700, 1536 + 700 - replay
    wfloor = floor - (window - 1)
    cut = next(i for i, r in enumerate(m.cfg.compress_ratios[: m.n_layers]) if r == 1)
    arena = 0x1_0000_0000
    # the fixture's block rows are arbitrary (up to 2^20 + the layers' pages): an arena that holds them
    arena_rows = (1 << 21) + (m.n_layers + m.stages) * 129 + 1024

    def chunk(computed_before, also_earlier):
        """The tail chunk as the driver builds it: with an earlier chunk of this request or without one."""
        if also_earlier:
            # the earlier chunk of the same request: a full 1,536-column fill from 0, in its own bucket
            tb_early = m.tables[Shape(min(b for b in PREFILL_BUCKETS if b >= chunk_start), True)]
            row = prefill_row(m, rng, chunk_start, 0)
            positions = np.arange(chunk_start)
            tokens = rng.integers(0, m.cfg.vocab_size, chunk_start)
            noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
            for h in m.host:
                h[:] = noise
            m._fill_positions(0, tb_early, positions, [row])
            m._fill_tokens(0, tb_early, tokens, chunk_start, [row])
            native_fill(m, 1, tb_early, tokens, positions, [row], True, None)
        return prefill_row(m, rng, n_chunk, chunk_start)

    def skipped_rows_zeroed(row):
        """The replayed chunk's fill (kept columns from ``wfloor``) and its zero runs, against the row's table."""
        kept_start = max(chunk_start, wfloor)
        kept = n_chunk - (kept_start - chunk_start)
        positions = np.arange(chunk_start, chunk_start + n_chunk)
        tokens = rng.integers(0, m.cfg.vocab_size, n_chunk)
        noise = rng.integers(0, 256, m.host[0].size, dtype=np.uint8)
        for h in m.host:
            h[:] = noise
        m._fill_positions(0, tb, positions, [row])
        m._fill_tokens(0, tb, tokens, n_chunk, [row])
        native_fill(m, 1, tb, tokens, positions, [row], True, wfloor)
        # the kept columns' window page table names the row's block for the skipped pages too: the kept
        # columns' windows READ them, which is why they must be zero
        win_pos = m.host[1][tb.off[f"win_pos.{cut}"]: tb.off[f"win_pos.{cut}"] + 4 * m.pages].view(np.int32)
        skipped_pages = range(chunk_start // PAGE_TOKENS, (wfloor - 1) // PAGE_TOKENS + 1)
        # each skipped page's block, from the row's own table (as the fill's win_pos names it)
        block_rows = {pg: int(row.window[pg - row.window_first]) for pg in skipped_pages}
        for pg, block in block_rows.items():
            assert win_pos[pg] == block + m._layer_rows[cut], f"page {pg}: the kept columns' window reads the row's block"
        built = m._native.zero_win(
            *_native_rows([row]), positions, wfloor, cut, arena, arena_rows, _REGISTERS, _R_ZERO
        )
        assert built is not None, "a replayed chunk that skips positions has runs"
        program, section, count = built
        # the register takes `count` ops (every other register is 0)
        registers = np.zeros(_REGISTERS, np.uint64)
        registers[_R_ZERO] = count
        calls = program.calls(registers, [section])
        memsets = [(dst - arena, words) for kind, (dst, _value, words) in calls if kind == "memset"]
        assert len(memsets) == count
        # every skipped position's code row (512 bytes) and scale word (4 bytes), per layer >= cut
        layers = m.n_layers + m.stages
        want = set()
        for pg, block_row in block_rows.items():
            for layer in range(cut, layers):
                page = block_row * 512 + int(m._layer_rows[layer]) * 512
                for p in range(max(chunk_start, pg * PAGE_TOKENS), min(wfloor, (pg + 1) * PAGE_TOKENS)):
                    r = p % PAGE_TOKENS
                    want.add((page + r * 512, 128))  # 128 words of codes
                # the scales: one run of this page's part of the span, in the page's 129th row
                r_first = max(chunk_start, pg * PAGE_TOKENS) % PAGE_TOKENS
                r_last = (min(wfloor, (pg + 1) * PAGE_TOKENS) - 1) % PAGE_TOKENS
                want.add((page + 128 * 512 + 4 * r_first, r_last - r_first + 1))
        assert set(memsets) == want, (
            f"{len(want - set(memsets))} runs missing, {len(set(memsets) - want)} extra; first missing "
            f"{sorted(want - set(memsets))[:2]}, first extra {sorted(set(memsets) - want)[:2]}"
        )
        assert all(value == 0 and kind == "memset" for kind, (_dst, value, _words) in calls)
        return kept, count

    # a cache hit's tail chunk is the request's FIRST chunk: nothing wrote the skipped span
    kept, count = skipped_rows_zeroed(chunk(computed_before=0, also_earlier=False))
    assert kept == n_chunk - (wfloor - chunk_start) and count > 0
    # the kept span is the suffix PLUS one sliding window behind it, which is what puts every kept column's
    # window inside real keys; and it is a bucket, or the kept pass needs a recipe the shape set does not build
    assert kept == replay + window - 1, (kept, replay, window)
    # and a cold prompt's second chunk replays the same way: same skipped span, same zero runs
    kept2, count2 = skipped_rows_zeroed(chunk(computed_before=chunk_start, also_earlier=True))
    assert (kept2, count2) == (kept, count)
    print(f"\nfill-level: {count} zero runs for {wfloor - chunk_start} skipped positions x {m.n_layers + m.stages - cut} layers")
