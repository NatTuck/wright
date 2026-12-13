"""What share of a decode step's host fill is the host-Engram gather?

Host only, no card, no engine: the real ``Ds41Fill`` (``resin._resin``, the gaudi feature), the real
checkpoint's Engram shards mmapped exactly as ``Model._load_host_tables`` maps them, and the production
table geometry (512 000-token capacity).

The arms differ in ONE thing: ``with_tokens``. ``fill(..., with_tokens=True)`` writes the step's tokens
and then gathers + dequantizes its Engram rows from the mmap tables (``ds41/mod.rs``: the
``tables.engram_emb`` block of ``fill``, which calls ``engram_gather_host``); ``with_tokens=False``
skips that block and nothing else. So the ON - OFF difference is the tokens write plus the Engram
gather -- an upper bound on the gather's share.

Every number is a *host fill* time on this box, not a step time: the step also submits to the device.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np

CHECKPOINT = Path(
    os.environ.get(
        "DS41_CHECKPOINT",
        "/data/nat/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017"
        "/snapshots/1bae0e1088993b9b82de08f59de5be5a34e42170",
    )
)
CAPACITY = int(os.environ.get("BENCH_CAPACITY", "512000"))


def mmap_host_tables(cfg):
    """The production host-Engram tables: a file-backed MAP_SHARED mmap of each layer's shard, in FILE
    format (256 OCP E4M3 codes + 8 E8M0 scale bytes per row), exactly as ``_load_host_tables`` builds
    them -- same open, same header parse, same offsets, same mincore residency check."""
    index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    page = os.sysconf("SC_PAGE_SIZE")
    libc = ctypes.CDLL(None, use_errno=True)
    held, tables, residency = [], {}, {}
    for layer in cfg.engram_layer_ids:
        name = f"layers.{layer}.engram.embed"
        shard = index[f"{name}.weight"]
        path = CHECKPOINT / shard
        fd = os.open(path, os.O_RDONLY)
        try:
            header_bytes = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            header = json.loads(os.pread(fd, header_bytes, 8))
            base = 8 + header_bytes
            mapping = mmap.mmap(fd, path.stat().st_size, prot=mmap.PROT_READ)
        finally:
            os.close(fd)
        raw = np.frombuffer(mapping, np.uint8)
        woff = base + header[f"{name}.weight"]["data_offsets"][0]
        soff = base + header[f"{name}.scale"]["data_offsets"][0]
        rows = header[f"{name}.weight"]["shape"][0]
        weight = raw[woff : woff + rows * 256].reshape(rows, 256)
        scale = raw[soff : soff + rows * 8].reshape(rows, 8)
        pages = (raw.nbytes + page - 1) // page
        vec = (ctypes.c_ubyte * pages)()
        if (
            libc.mincore(
                ctypes.c_void_p(raw.ctypes.data), ctypes.c_size_t(raw.nbytes), vec
            )
            != 0
        ):
            raise OSError(ctypes.get_errno(), f"mincore {shard}")
        residency[layer] = sum(1 for v in vec if v & 1) / pages
        tables[layer] = (weight, scale)
        held.append((mapping, raw, weight, scale))
        print(
            f"layer {layer}: {rows} rows from {shard} ({path.stat().st_size / 2**30:.1f} GiB), "
            f"{residency[layer]:.1%} resident",
            flush=True,
        )
    return tables, residency, held


def reference_model(max_seq_len: int, eg_host):
    """``tests/test_deepseek_v41_native_fill.py``'s fixture, with the Engram served from host mmap
    tables instead of the card (``engram="host"``) -- which is the production 4-HPU setting."""
    from ds41_reference import ReferenceModel

    from resin.models.deepseek_v41 import DeepSeekV41Config
    from resin.models.deepseek_v41.engram import EngramHash
    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.deepseek_v41.cache import PAGE_TOKENS, CacheGeometry
    from resin_models_gaudi.deepseek_v41.rope import cs_table, layer_frequencies

    cfg = DeepSeekV41Config.from_hugging_face(
        json.loads((CHECKPOINT / "config.json").read_text())
    )
    from types import SimpleNamespace

    m = object.__new__(ReferenceModel)
    m.cfg, m.engram = cfg, "host"
    m.n_layers = cfg.num_hidden_layers
    m.stages, m.block = cfg.num_nextn_predict_layers, cfg.dspark_block_size
    m.geo = CacheGeometry.from_config(
        cfg, layers=m.n_layers, max_write=M.TMAX, draft_layers=m.stages
    )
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
    # the hash parameters are NOT the gather: it reads the mmap rows its ids name, and the ids are a
    # uniform hash of prompt tokens. Random tables here keep the fixture's contract (shape and dtype)
    # and cost the gather nothing -- the row indices the bench feeds are uniform, as the hash's are.
    m._hash = EngramHash(
        token_map=rng.integers(0, 100_000, cfg.vocab_size, dtype=np.int64),
        pad_id=7,
        pad_token=0,
        multipliers=rng.integers(1, 1 << 62, (layers, n), dtype=np.int64),
        primes=rng.integers(
            1000, 1 << 20, (layers, n - 1, cfg.engram_n_heads), dtype=np.int64
        ),
        offsets=rng.integers(
            0, 1 << 20, (layers, (n - 1) * cfg.engram_n_heads), dtype=np.int64
        ),
    )
    m.eg_host = dict(eg_host)
    m._eg_host_maps = []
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


def decode_row(pos0: int, blocks: int, rng, vocab: int):
    from resin_models_gaudi.deepseek_v41.cache import HISTORY_TOKENS, PAGE_TOKENS
    from resin_models_gaudi.deepseek_v41.model import Row

    last = pos0 // PAGE_TOKENS
    first = max(0, last - blocks + 1)
    history = pos0 // HISTORY_TOKENS + 1
    return Row(
        0,
        pos0,
        1,
        rng.integers(0, 1 << 20, last - first + 1) * 2 + 1,
        rng.integers(0, 1 << 16, last - first + 1),
        first,
        rng.integers(0, 1 << 22, history),
        rng.integers(0, vocab, 3),
    )


def fill_once(m, shape, rows, positions, tokens, with_tokens):
    from resin_models_gaudi.deepseek_v41.model import _native_rows

    return m._native.fill(
        shape.T,
        m.host[0],
        *_native_rows(rows),
        np.asarray(positions, np.int64),
        None if tokens is None else np.asarray(tokens, np.int64),
        with_tokens,
        shape.prefill,
    )


def timed(m, shape, rows, positions, tokens, with_tokens, reps):
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fill_once(m, shape, rows, positions, tokens, with_tokens)
        out.append((time.perf_counter() - t0) * 1e3)
    out.sort()
    return {
        "median": statistics.median(out),
        "p95": out[int(0.95 * (len(out) - 1))],
        "min": out[0],
    }


def gate_gather_ran(m, shape, rows, positions, vocab, rng):
    """A gate that can fail: the Engram rows must be WRITTEN by a with_tokens fill, and must DIFFER
    between two fills of different tokens, and must be UNTOUCHED by with_tokens=False. If any of that
    fails, the ON - OFF delta is not the gather and the measurement is void."""
    eg = [o for n, o in m.tables[shape].off.items() if n.startswith("eg.")]
    if not eg:
        raise SystemExit(
            f"shape {shape}: no eg.* table -- this arm has no host Engram at all"
        )
    a = rng.integers(0, vocab, len(positions))
    b = rng.integers(0, vocab, len(positions))
    span = 256 * 24  # one column's f32 rows, enough to see the difference
    fill_once(m, shape, rows, positions, a, True)
    va = np.concatenate([m.host[0][o : o + 4 * span].copy() for o in eg])
    fill_once(m, shape, rows, positions, b, True)
    vb = np.concatenate([m.host[0][o : o + 4 * span].copy() for o in eg])
    m.host[0][:] = 0
    fill_once(m, shape, rows, positions, a, False)
    v0 = np.concatenate([m.host[0][o : o + 4 * span].copy() for o in eg])
    print(
        f"  gate: with_tokens writes the eg tables (nonzero={bool(va.any())}), "
        f"different tokens give different rows ({not np.array_equal(va, vb)}), "
        f"with_tokens=False leaves them zero ({not v0.any()})",
        flush=True,
    )
    assert va.any() and not np.array_equal(va, vb) and not v0.any(), (
        "the gather did not run"
    )


def main() -> int:
    from resin_models_gaudi.deepseek_v41.model import Shape

    cfg = json.loads((CHECKPOINT / "config.json").read_text())["text_config"]
    print(
        f"capacity {CAPACITY} tokens, engram layers {cfg['engram_layer_ids']}",
        flush=True,
    )
    eg_host, residency, held = mmap_host_tables(
        type("C", (), {"engram_layer_ids": cfg["engram_layer_ids"]})()
    )
    m = reference_model(CAPACITY, eg_host)
    rng = np.random.default_rng(7)
    vocab = int(cfg["vocab_size"])
    width = (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
    print(
        f"decode gather per step: {len(cfg['engram_layer_ids'])} layers x 1 column x {width} rows = "
        f"{len(cfg['engram_layer_ids']) * width} rows of 264 B = "
        f"{len(cfg['engram_layer_ids']) * width * 264 / 1024:.1f} KiB read",
        flush=True,
    )
    print(
        f"prefill T=4096 gather: {len(cfg['engram_layer_ids']) * 4096 * width} rows",
        flush=True,
    )

    cases = [("decode T=1 @16k", Shape(1, False), 16000, 4, 200, 200)]
    if os.environ.get("BENCH_WIDE"):
        cases.append(("decode T=8 @16k", Shape(8, False), 16000, 4, 100, 100))
    # 2048 is TMAX, the largest ORDINARY prefill bucket (`PREFILL_BUCKETS`); a CP4 round is 4096 tokens
    # but it runs its own tables and no fill, so it has no shape here.
    cases.append(("prefill T=2048 @14k", Shape(2048, True), 14336, 8, 4, 4))

    for label, shape, pos0, blocks, reps_on, reps_off in cases:
        row = decode_row(pos0, blocks, rng, vocab)
        positions = np.arange(pos0, pos0 + shape.T, dtype=np.int64)
        tokens = rng.integers(0, vocab, shape.T)
        print(
            f"\n{label}: shape T={shape.T} prefill={shape.prefill} pos0={pos0}",
            flush=True,
        )
        gate_gather_ran(m, shape, [row], positions, vocab, rng)
        on = timed(m, shape, [row], positions, tokens, True, reps_on)
        off = timed(m, shape, [row], positions, tokens, False, reps_off)
        on2 = timed(m, shape, [row], positions, tokens, True, reps_on)
        print(
            f"  fill with_tokens=True : median {on['median']:.3f} ms  p95 {on['p95']:.3f}  "
            f"min {on['min']:.3f}  (repeat {on2['median']:.3f})",
            flush=True,
        )
        print(
            f"  fill with_tokens=False: median {off['median']:.3f} ms  p95 {off['p95']:.3f}  "
            f"min {off['min']:.3f}",
            flush=True,
        )
        print(
            f"  engram + tokens delta : median {on['median'] - off['median']:.3f} ms "
            f"({100 * (on['median'] - off['median']) / on['median']:.1f} % of the fill)",
            flush=True,
        )
    del held
    return 0


if __name__ == "__main__":
    sys.exit(main())
