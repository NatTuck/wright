"""DeepSeek-V4.1 Engram hash ids against the checkpoint's own inference/engram.py, with DS41_CHECKPOINT set."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from resin.models.deepseek_v41.engram import is_prime, next_prime

CHECKPOINT = Path(os.environ.get("DS41_CHECKPOINT") or "/nonexistent")


def test_primes():
    assert [n for n in range(50) if is_prime(n)] == [
        2,
        3,
        5,
        7,
        11,
        13,
        17,
        19,
        23,
        29,
        31,
        37,
        41,
        43,
        47,
    ]
    assert is_prime(16000057) == all(16000057 % p for p in range(2, 4001))
    assert next_prime(13, {17}) == 19


def test_engram_expand_is_bit_identical_to_the_two_dimensional_lut():
    """`_engram_expand` gathers ONE flat 65,536-entry LUT (`(scale << 8) | code`) with `np.take` in row
    chunks; the 2-D advanced index it replaced broadcast two index arrays and was ~3x slower (18.3 ms
    against 6.0 ms for 12,288 rows). Bit-identical -- the same LUT, so the values (including the 254/255
    rows that overflow to inf/NaN) must match exactly, every shape and every scale byte."""
    from resin_models_gaudi.deepseek_v41.weights import _ENGRAM_LUT, _engram_expand

    rng = np.random.default_rng(7)
    for rows in (0, 1, 3, 255, 256, 257, 1000):
        w = rng.integers(0, 256, (rows, 256), dtype=np.uint8)
        s = rng.integers(0, 256, (rows, 8), dtype=np.uint8)
        want = _ENGRAM_LUT[s.reshape(rows, 8)[:, :, None], w.reshape(rows, 8, 32)].reshape(rows, 256)
        got = _engram_expand(w, s)
        assert got.dtype == np.float32 and got.shape == (rows, 256)
        np.testing.assert_array_equal(got, want)
    # every scale byte against every code, once: scale 254/255 rows carry inf/NaN and must match bit for bit
    w = np.tile(np.arange(256, dtype=np.uint8), (32, 1))
    s = np.arange(256, dtype=np.uint8).reshape(32, 8)
    want = _ENGRAM_LUT[s[:, :, None], w.reshape(32, 8, 32)].reshape(32, 256)
    got = _engram_expand(w, s)
    np.testing.assert_array_equal(got, want)
    assert got.view(np.uint32).tolist() == want.view(np.uint32).tolist()


@pytest.mark.skipif(
    not (CHECKPOINT / "inference/engram.py").exists(),
    reason="DS41_CHECKPOINT is not set",
)
def test_hash_ids_match_the_reference():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sympy")
    from tokenizers import Tokenizer

    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin.models.deepseek_v41.engram import EngramHash

    cfg = DeepSeekV41Config.from_hugging_face(
        json.loads((CHECKPOINT / "config.json").read_text())
    )
    backend = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json"))
    mine = EngramHash.build(cfg, backend)
    sys.path.insert(0, str(CHECKPOINT / "inference"))
    try:
        import engram as reference
    finally:
        sys.path.pop(0)

    class Tok:
        backend_tokenizer = backend

        def __len__(self):
            return backend.get_vocab_size(with_added_tokens=True)

    raw = json.loads((CHECKPOINT / "inference/config.json").read_text())
    args = types.SimpleNamespace(**raw, max_batch_size=1, max_seq_len=1024)
    state = reference.NgramHashState(
        args, reference.EngramLayout.from_args(args), Tok()
    )
    tokens = np.random.default_rng(0).integers(0, cfg.vocab_size, 260)
    want = state(torch.tensor(tokens[None, :250]), 0)[0].numpy()
    history = mine.compress(tokens)
    np.testing.assert_array_equal(mine.ids(history, np.arange(250)), want)
    for p in range(250, 260):
        step = state(torch.tensor([[int(tokens[p])]]), p)[0, 0].numpy()
        np.testing.assert_array_equal(mine.ids(history, np.array([p]))[0], step)


def test_the_rounds_engram_chunks_write_the_same_bytes_as_the_serial_gather():
    """A CP4 round's Engram gather is split into row chunks written straight into the pinned buffer view
    (`runner._cp4_engram_chunk`), so the 50 MB intermediate array and its copy are gone. A chunk only splits
    the ROW RANGE -- same rows, same LUT, same order -- so every byte, NaN payloads included, must match the
    serial `_engram_expand(weight[rows], scale[rows])` it replaced."""
    from resin_models_gaudi.deepseek_v41.runner import _cp4_engram_chunk
    from resin_models_gaudi.deepseek_v41.weights import _engram_expand

    rng = np.random.default_rng(11)
    table_rows, n = 5000, 12288
    weight = rng.integers(0, 256, (table_rows, 256), dtype=np.uint8)
    scale = rng.integers(0, 256, (table_rows, 8), dtype=np.uint8)
    rows = rng.integers(0, table_rows, n, dtype=np.int64)
    want = _engram_expand(weight[rows], scale[rows])
    buf = np.zeros((n, 256), np.float32)
    for a, b in ((0, 2048), (2048, 4096), (4096, 12288)):
        _cp4_engram_chunk(buf, weight, scale, rows, a, b)
    np.testing.assert_array_equal(buf, want)
    assert buf.view(np.uint32).tolist() == want.view(np.uint32).tolist()
