"""Host test of the mixed-length prefilter gate's arm sequence and verdicts (no device).

The device gate (scripts/mixed_prefilter_gate.py) compares a short row decoded ALONE (pfsel=0)
against the SAME short row decoded in a batch with a 40,000-token row (pfsel=1, sparse=false).
This test drives the full three-arm sequence against a fake engine with a simulated prefix cache
and a simulated `c01edf0` bug (the short row's tokens are poisoned only when a long row shares
its decode step), proving the gate is GREEN on the fixed behaviour and RED on the buggy one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import mixed_prefilter_gate as gate


class _Lease:
    def __init__(self, rid: int, cached: int):
        self.request_id = rid
        self.cached_tokens = cached
        self.failure = None
        self.done = False


class _Event:
    def __init__(self, rid: int, token: int, finished: bool):
        self.request_id = rid
        self.token_id = token
        self.finished = finished
        self.logprobs = None


class _FakeEngine:
    def __init__(self, prompts: dict[str, list[int]], buggy: bool):
        self.by_tuple = {tuple(v): k for k, v in prompts.items()}
        self.buggy = buggy
        self.cached: set[tuple[int, ...]] = set()
        self.pending: dict[int, tuple[str, int]] = {}
        self.next_id = 1
        self.batch_sizes: list[int] = []

    def clear_prefix_cache(self):
        self.cached.clear()

    def submit(self, ids, sampling_params=None):
        key = tuple(ids)
        name = self.by_tuple[key]
        hit = 256 if key in self.cached else 0
        self.cached.add(key)
        lease = _Lease(self.next_id, hit)
        self.next_id += 1
        self.pending[lease.request_id] = (name, 0)
        self.batch_sizes.append(len(self.pending))
        return lease

    def step(self):
        events = []
        for rid, (name, i) in list(self.pending.items()):
            poisoned = self.buggy and len(self.pending) > 1 and name == "short"
            token = (9000 if poisoned else 5000) + i
            events.append(_Event(rid, token, i + 1 >= 16))
            self.pending[rid] = (name, i + 1)
        if all(i >= 16 for _, i in self.pending.values()):
            self.pending.clear()
        return events


@pytest.fixture
def env(tmp_path, monkeypatch):
    prompts = {"long": list(range(40_000)), "short": list(range(100))}
    monkeypatch.setattr(
        gate, "_build_prompts", lambda checkpoint, corpus_dir, long_len, short_len: prompts
    )
    out = tmp_path / "report.json"
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_OUT", str(out))
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_LONG", "40000")
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_SHORT", "100")
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_N", "16")
    cfg = SimpleNamespace(candidate_source_layer=20, compress_ratios=[1] * 40, candidate_topk_blocks=2048)
    raw = SimpleNamespace(model=SimpleNamespace(cfg=cfg))
    return prompts, out, raw


def test_mixed_gate_passes_when_the_short_row_matches_solo(env):
    prompts, out, raw = env
    engine = _FakeEngine(prompts, buggy=False)
    rc = gate.run_mixed_prefilter_gate(engine, raw, None, "ckpt", {})
    report = json.loads(out.read_text())
    assert rc == 0 and report["verdict"] == "PASS"
    # step 0 sees vis=101 (104 packed); by the last of the 16 steps vis=116 -> 120 packed entries
    assert report["short_ix_visc"] == 120
    # arm order: long_solo, mixed (2 rows), short_solo; long was a 256-token replay hit in mixed
    # arm order: long_solo (1 submit), mixed (2 submits: in-flight 1 then 2), short_solo (1 submit)
    assert engine.batch_sizes == [1, 1, 2, 1]
    assert report["arms"]["long_mixed"]["cached_tokens"] == 256
    assert report["arms"]["short_mixed"]["cached_tokens"] == 0
    assert report["arms"]["short_mixed"]["generated"] == report["arms"]["short_solo"]["generated"]


def test_mixed_gate_is_red_on_the_pre_c01edf0_poison(env):
    prompts, out, raw = env
    engine = _FakeEngine(prompts, buggy=True)
    rc = gate.run_mixed_prefilter_gate(engine, raw, None, "ckpt", {})
    report = json.loads(out.read_text())
    assert rc == 1 and report["verdict"] == "DEFECT"
    assert report["short_first_diff"] == 0
    assert report["long_first_diff"] is None


def test_mixed_gate_refuses_geometries_that_miss_the_branch(env, monkeypatch):
    _, _, raw = env
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_LONG", "16384")
    with pytest.raises(RuntimeError, match="pfsel would be 0"):
        gate.run_mixed_prefilter_gate(_FakeEngine({}, False), raw, None, "ckpt", {})
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_LONG", "40000")
    monkeypatch.setenv("RESIN_MIXED_PREFILTER_SHORT", "500")
    with pytest.raises(RuntimeError, match="cannot see the padding poison"):
        gate.run_mixed_prefilter_gate(_FakeEngine({}, False), raw, None, "ckpt", {})
