"""Host test of the CP4 pool probe's arm sequence and verdicts (no device).

The probe (scripts/cp4_pool_probe.py) is the ONE-RUN plan for two questions: does the restored-prefix pool
seed (commit 404de13) fix a cache-hit prefill on a dirtied pool, and where does the intermittent decode flip
live. A fake engine that models the two things the plan turns on -- the prefix cache (a hit on a 16,384-token
prefix) and the compressed pool (which prompt's pages it holds) -- pins the sequence and the verdicts:
  * the arms run in the order the plan says, with the clear and seed flags the plan says;
  * the seed flag FILE is toggled per arm (the round runs on all four ranks, so the flag cannot be an env var
    in the driver's process);
  * a dirty pool + a hit + the seed OFF is a divergence (the negative control), and the same arm with the
    seed ON matches -> the verdict says B1 CONFIRMED.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from scripts import cp4_pool_probe as probe


class _Lease:
    def __init__(self, rid, cached):
        self.request_id = rid
        self.cached_tokens = cached
        self.failure = None
        self.done = False


class _Event:
    def __init__(self, rid, token, finished):
        self.request_id = rid
        self.token_id = token
        self.finished = finished
        self.logprobs = None


class _FakeEngine:
    """A prefix cache (by 16,384-token prefix) and a compressed pool (whose pages it holds)."""

    def __init__(self, names_by_prompt, refs, seed_file):
        self.names = names_by_prompt  # full ids tuple -> name
        self.refs = refs
        self.seed_file = seed_file
        self.cached = set()
        self.pool = None
        self.pending = {}
        self.next_id = 1
        self.log = []  # (name, cached, seed_on)

    def clear_prefix_cache(self):
        self.cached.clear()

    def submit(self, ids, sampling_params=None):
        key = tuple(ids[:16384])
        name = self.names[tuple(ids)]
        hit = key in self.cached
        lease = _Lease(self.next_id, 16384 if hit else 0)
        self.next_id += 1
        seed_on = Path(self.seed_file).read_text().strip() != "0"
        self.log.append((name, lease.cached_tokens, seed_on))
        tokens = list(self.refs[name])
        if hit and self.pool != name and not seed_on:
            # THE B1 FAILURE: the round read another document's compressed KV for the prefix
            tokens[0] = 999
        # the prefill writes this document's pages into the pool
        self.pool = name
        self.pending[lease.request_id] = [lease, tokens, 0, name, key]
        return lease

    def step(self):
        events = []
        for rid, state in list(self.pending.items()):
            lease, tokens, at, name, key = state
            last = at == len(tokens) - 1
            events.append(_Event(rid, tokens[at], last))
            state[2] += 1
            if last:
                lease.done = True
                # the prefix cache is filled when the request FINISHES, not at submit: a cohort's members are
                # all submitted before the first step, so a cold cohort misses on both (the real engine's
                # `_run_batch` relies on exactly that)
                self.cached.add(key)
                del self.pending[rid]
        return events

    def cancel(self, lease):
        self.pending.pop(lease.request_id, None)


def _setup(tmp_path, monkeypatch):
    n = 20480
    a = [100 + (i % 7) for i in range(n)]
    b = a[:16384] + [200 + (i % 5) for i in range(n - 16384)]
    refs = {
        "up": [1 + i for i in range(24)],
        "down": [50 + i for i in range(24)],
        "dirty": [80 + i for i in range(24)],
    }
    prompts = tmp_path / "prompts.json"
    prompts.write_text(
        json.dumps([{"id": "up", "tokens": a}, {"id": "down", "tokens": b}])
    )
    reference = tmp_path / "reference.json"
    reference.write_text(
        json.dumps(
            {
                "results": [
                    {"id": "up", "generated_tokens": refs["up"]},
                    {"id": "down", "generated_tokens": refs["down"]},
                ]
            }
        )
    )
    seed_file = tmp_path / "seed.flag"
    monkeypatch.setenv("RESIN_PREFILL_GATE", str(prompts))
    monkeypatch.setenv("RESIN_CP4_POOL_PROBE_PROMPTS", str(prompts))
    monkeypatch.setenv("RESIN_PREFILL_GATE_REFERENCE", str(reference))
    monkeypatch.setenv("RESIN_CP4_POOL_PROBE_OUT", str(tmp_path / "report.json"))
    monkeypatch.setenv("RESIN_CP4_POOL_PROBE_SEED_FILE", str(seed_file))
    # THE ROUND'S OWN FLAG VAR, IN THE "BOOT" ENVIRONMENT: the probe refuses without it, because an env set in
    # the driver reaches rank 0 alone (the followers were spawned before it ran).
    monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED_FILE", str(seed_file))
    monkeypatch.setenv("RESIN_PREFILL_GATE_N", "24")
    monkeypatch.delenv("RESIN_CP4_POOL_PROBE_DIRTY", raising=False)
    return a, b, refs, seed_file


def test_the_probe_runs_the_planned_arms_and_confirms_the_seed(tmp_path, monkeypatch):
    a, b, refs, seed_file = _setup(tmp_path, monkeypatch)
    dirty = probe._dirty_prompt(a, None)
    names = {tuple(a): "up", tuple(b): "down", tuple(dirty): "dirty"}
    engine = _FakeEngine(names, refs, str(seed_file))
    rc = probe.run_cp4_pool_probe(engine, None, None, None, None)
    assert rc == 0
    report = json.loads(Path(os.environ["RESIN_CP4_POOL_PROBE_OUT"]).read_text())
    order = [name for name, _cached, _seed in engine.log]
    assert order == [
        # phase 1: up_cold, dirty_cold, down_hit_on, dirty_hit, down_hit_off, dirty_hit2, down_hit_on2
        "up",
        "dirty",
        "down",
        "dirty",
        "down",
        "dirty",
        "down",
        # phase 2: up_hit, down_hit x6, the hit cohort, the cold cohort, then down_cold x2
        "up",
        "down",
        "down",
        "down",
        "down",
        "down",
        "down",
        "up",
        "down",  # batch_hit
        "up",
        "down",  # batch_cold
        "down",
        "down",
    ], order
    # the seed flag per arm: OFF only for the negative control (the 5th request), ON everywhere else
    seeds = [seed for _n, _c, seed in engine.log]
    assert seeds == [True] * 4 + [False] + [True] * 15, seeds
    # the cached column: the cold arms are misses, the hit arms are 16,384-token hits
    cached = [c for _n, c, _s in engine.log]
    assert cached[0] == 0 and cached[1] == 0, (
        cached
    )  # up_cold, dirty_cold (cold by construction)
    assert all(c == 16384 for c in cached[2:16]), cached  # the hit arms and the hit cohort
    assert cached[16] == 0 and cached[17] == 0, (
        cached
    )  # batch_cold: a cohort admitted against an empty cache misses on both
    assert cached[18] == 0 and cached[19] == 0, (
        cached
    )  # down_cold, down_cold2 (the clears empty the cache)
    assert "B1 CONFIRMED" in report["verdicts"][0], report["verdicts"]
    assert "FLIP:" in report["verdicts"][1]
    assert "CROSS-PREFIX: dirty cold vs hit EQUAL / EQUAL" in report["verdicts"][2], report["verdicts"]
    assert "batch_cold MATCH / MATCH" in report["verdicts"][2], report["verdicts"]
    # the dirty prompt is a rotation of the first: its prefix differs from both gate prompts
    assert dirty[:8] != a[:8] and dirty[:16384] != a[:16384]
    assert len(dirty) == len(a)


def test_a_match_with_the_seed_off_is_reported_as_not_exercised(tmp_path, monkeypatch):
    """The negative control's other outcome: if the seed-off arm ALSO matches, the arm did not read the pool
    for the restored prefix, and the probe must say the positive result proves nothing yet."""
    a, b, refs, seed_file = _setup(tmp_path, monkeypatch)
    dirty = probe._dirty_prompt(a, None)
    names = {tuple(a): "up", tuple(b): "down", tuple(dirty): "dirty"}

    class _NoBug(_FakeEngine):
        def submit(self, ids, sampling_params=None):
            lease = _Lease(self.next_id, 0)
            self.next_id += 1
            name = self.names[tuple(ids)]
            self.log.append((name, 0, True))
            self.pending[lease.request_id] = [
                lease,
                list(self.refs[name]),
                0,
                name,
                tuple(ids[:16384]),
            ]
            return lease

    engine = _NoBug(names, refs, str(seed_file))
    rc = probe.run_cp4_pool_probe(engine, None, None, None, None)
    assert rc == 0
    report = json.loads(Path(os.environ["RESIN_CP4_POOL_PROBE_OUT"]).read_text())
    assert "B1 NOT EXERCISED" in report["verdicts"][0], report["verdicts"]
    assert "CROSS-PREFIX:" in report["verdicts"][2], report["verdicts"]


def test_the_probe_refuses_a_seed_flag_env_it_set_itself(tmp_path, monkeypatch):
    """The negative control has to reach ALL FOUR RANKS, and the followers inherit the env at SPAWN.

    The first probe run set `RESIN_DS41_CP4_POOL_SEED_FILE` here, in the driver, and the followers -- already
    spawned by the launcher -- never saw it: the "seed off" arm was rank 0 unseeded and ranks 1-3 seeded, and
    it matched the reference, which was read as "B1 NOT EXERCISED" when it only meant the control was one
    rank's. The probe must refuse unless the boot environment already carries the same path.
    """
    import pytest

    a, b, refs, seed_file = _setup(tmp_path, monkeypatch)
    dirty = probe._dirty_prompt(a, None)
    names = {tuple(a): "up", tuple(b): "down", tuple(dirty): "dirty"}
    engine = _FakeEngine(names, refs, str(seed_file))
    for value in (None, str(tmp_path / "other.flag")):
        if value is None:
            monkeypatch.delenv("RESIN_DS41_CP4_POOL_SEED_FILE", raising=False)
        else:
            monkeypatch.setenv("RESIN_DS41_CP4_POOL_SEED_FILE", value)
        with pytest.raises(RuntimeError, match="BOOT ENVIRONMENT"):
            probe.run_cp4_pool_probe(engine, None, None, None, None)
    assert engine.log == [], "a refused control must not run any arm"


def test_a_match_with_a_rank_log_showing_the_control_is_inconclusive(tmp_path, monkeypatch):
    """A seed-off arm whose match is not backed by FOUR ranks' own `-> SEED SKIPPED` lines is INCONCLUSIVE.

    The driver's env is not proof the followers inherited the flag (they are spawned before the driver runs):
    the first probe boot read a rank-0-only control as "not exercised". The boot log's per-rank `[cp4seed]`
    lines are the proof, and the probe must refuse the verdict without them.
    """
    a, b, refs, seed_file = _setup(tmp_path, monkeypatch)
    dirty = probe._dirty_prompt(a, None)
    names = {tuple(a): "up", tuple(b): "down", tuple(dirty): "dirty"}

    class _NoBug(_FakeEngine):
        def submit(self, ids, sampling_params=None):
            lease = _Lease(self.next_id, 0)
            self.next_id += 1
            name = self.names[tuple(ids)]
            self.log.append((name, 0, True))
            self.pending[lease.request_id] = [
                lease,
                list(self.refs[name]),
                0,
                name,
                tuple(ids[:16384]),
            ]
            return lease

    log = tmp_path / "boot.log"
    line = (
        "[cp4seed] rank {r} start 16384 seq {s} flag 0 file /x/seed.flag -> SEED SKIPPED (flag 0): "
        "the pool holds the previous request's pages"
    )
    monkeypatch.setenv("RESIN_CP4_POOL_PROBE_LOG", str(log))
    engine = _NoBug(names, refs, str(seed_file))
    # only two of the four ranks logged the skip: the control did not reach every rank
    log.write_text("\n".join(line.format(r=r, s=s) for r, s in ((0, 3), (1, 4))) + "\n")
    rc = probe.run_cp4_pool_probe(engine, None, None, None, None)
    assert rc == 0
    report = json.loads(Path(os.environ["RESIN_CP4_POOL_PROBE_OUT"]).read_text())
    assert "B1 INCONCLUSIVE" in report["verdicts"][0], report["verdicts"]
    assert "only 2 rank(s)" in report["verdicts"][0], report["verdicts"]

    # all four ranks logged it -> the verdict is NOT EXERCISED again
    log.write_text("\n".join(line.format(r=r, s=r + 1) for r in range(4)) + "\n")
    rc = probe.run_cp4_pool_probe(engine, None, None, None, None)
    assert rc == 0
    report = json.loads(Path(os.environ["RESIN_CP4_POOL_PROBE_OUT"]).read_text())
    assert "B1 NOT EXERCISED AT TOKEN LEVEL" in report["verdicts"][0], report["verdicts"]
