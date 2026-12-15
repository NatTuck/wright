"""The CP4 restored-prefix / decode-flip probe: ONE boot, ONE process, both questions.

Run it through ``scripts/bench.py`` (the harness the prefill gate uses, which owns the ranks, the model load
and the card claim):

    RESIN_CP4_POOL_PROBE=1
    RESIN_CP4_POOL_PROBE_PROMPTS=<prompts-20k.json>      (default: RESIN_PREFILL_GATE)
    RESIN_PREFILL_GATE_REFERENCE=<reference-20k.json>    (the same 24 greedy tokens + margins the gate uses)
    RESIN_CP4_POOL_PROBE_OUT=<report.json>
    RESIN_CP4_POOL_PROBE_SEED_FILE=<path>                (the flag the driver toggles: 0 = the round's pool
                                                          seed is skipped, 1 = it runs)
    RESIN_DS41_CP4_POOL_SEED_FILE=<the SAME path>        (REQUIRED IN THE BOOT ENVIRONMENT: the flag the ROUND
                                                          reads on all four ranks -- see below)
    RESIN_CP4_POOL_PROBE_DIRTY=<json>                    (optional: a THIRD prompt's tokens; default is a
                                                          rotation of the first prompt's ids, whose first 16,384
                                                          tokens differ from both gate prompts)
    RESIN_CP4_POOL_PROBE_HITS=<n>                        (optional: how many repeats of the cache-hit arm
                                                          sample the decode flip; default 6)
    RESIN_CP4_POOL_PROBE_LOG=<path>                      (optional but expected: the boot's log file, which
                                                          carries every rank's `[cp4seed]` decision line; the
                                                          probe requires all four ranks' SEED SKIPPED line for
                                                          the seed-off arm before it calls the arm exercised)

THE NEGATIVE CONTROL MUST REACH ALL FOUR RANKS. The ranks are separate processes spawned by the launcher
(`resin.process.spawn` re-execs and inherits the parent's env AT SPAWN TIME), which is BEFORE this driver runs:
an `os.environ` set in this function reaches rank 0 alone. The first probe run did exactly that and its
"seed off" arm was rank 0 unseeded and ranks 1-3 seeded -- it matched the reference, and the verdict read "B1
NOT EXERCISED" when in fact the control had only disabled one rank's columns. So the run script exports
`RESIN_DS41_CP4_POOL_SEED_FILE` (the same path) for the whole boot and this probe REFUSES to run without it.

TWO QUESTIONS, ONE SEQUENCE OF ARMS:

B1 (the restored-prefix pool seed, commit 404de13).  A CP4 round's compressed attention and its top-512 index
selection read `comp_pool` at ABSOLUTE page rows, and the pool is only filled by the rounds that ran before it
in the SAME request.  A prefix-cache HIT therefore reads zeros or the previous request's compressed KV unless
the round seeds the pool from the arena first.  The gate cannot see it (its two prompts share 20,434 tokens),
so the probe DIRTIES the pool with a different document first, then runs a cache-hit prefill of p20k_down:
  down_hit_on   pool dirty, seed ON  -> must match the reference (the fix);
  down_hit_off  pool dirty, seed OFF -> must DIVERGE (the negative control: the arm really exercises the bug;
                                        without it a match would not prove the arm tests anything).

WHAT THE TOKEN-LEVEL NEGATIVE CONTROL CAN AND CANNOT SHOW (measured, three boots).  With the flag in the boot
environment -- so all four ranks read it -- `down_hit_off` STILL matched the reference.  The round does read
the pool's prefix pages (the listed gather indexes `cmp_blocks` by `p >> 7`, the round's own absolute pool
ramp, and the index chain binds `arena = pool_of(layer)` with `cmp_loff` 0), but the sampled column's top-512
selection and the 4.7-10 nat argmax margins absorb the corrupted prefix keys.  THE MECHANISM CHECK IS THE
BYTE-LEVEL ONE: `RESIN_DS41_CP4_POOL_VERIFY=1` prints `[cp4seed] ... N of M bytes differ` (the pool's prefix
pages against the arena's HISTORY rows).  Measured: seeded 0 of 30,990,336 bytes differ over all seeded arms
and all four ranks; seed skipped (flag 0, dirty pool) 2,070,128 of 2,383,872.

THE INTERMITTENT DECODE FLIP (p20k_down only; the prefill's own token matches, a decode token flips at index
22 non-deterministically in the solo CACHE-HIT arm -- seen on the pre-101154d trees, ~2/5, and not at all in
the first probe boot: 0 of 10 cache-hit arms.  The "flip at 18" of the batch-2 arm was the step budget cutting
the arm off, not a flip -- fixed in `_budget`, and a cut-off arm is INVALID, not a DEFECT):
  down_cold x2     is the flip there from scratch?
  down_hit  xN     its rate in the cache-hit arm (the arm it was seen in; N = RESIN_CP4_POOL_PROBE_HITS);
  up_hit   x1      the control prompt (never flipped);
  batch_hit        up+down in one cohort, both cache hits;
  batch_cold       up+down in one cohort against an EMPTY cache -- the interleaved cold prefill of bs 2..8.
A CROSS-PREFIX line compares the synthetic document's cold and cache-hit arms by ids: it has no reference, so
equality is the check that a hit whose prefix is another document's reads the right pages.
The isolation is from the PASSIVE probes set in the environment, not from this script: the boundary probe
(`RESIN_DS41_BOUNDARY_PROBE`) for the residue set and for whether two turns with identical pre-hashes still
diverge, the Engram log (`RESIN_DS41_ENGRAM_LOG`) for the tokens each verify step committed, and the draft
trace (`RESIN_DRAFT_TRACE`) for the accepted-draft count at the flipping step.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from scripts.prefill_gate import (
    DEFAULT_MARGIN,
    _classify,
    _clear,
    _invalid,
    _reference_ids,
    _run_batch,
    _run_one,
)


def _load_prompts(path: Path) -> dict[str, list[int]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        payload = payload.get("prompts") or payload.get("results") or []
    prompts: dict[str, list[int]] = {}
    for entry in payload:
        name = str(entry.get("id") or entry.get("name") or f"p{len(prompts)}")
        ids = entry.get("tokens") or entry.get("prompt_tokens")
        if ids:
            prompts[name] = [int(v) for v in ids]
    return prompts


def _dirty_prompt(first: list[int], spec: str | None) -> list[int]:
    """A different 20,480-token document: its own tokens if given, else the first prompt's ids ROTATED by
    4,096. Any valid ids work -- all it has to do is make the pool hold pages that are not the gate prompts'."""
    if spec:
        path = Path(spec)
        if path.exists():
            payload = json.loads(path.read_text())
            if isinstance(payload, dict):
                payload = payload.get("tokens") or payload.get("prompt_tokens") or []
            if payload:
                return [int(v) for v in payload]
    k = min(4096, len(first) // 2)
    return list(first[k:]) + list(first[:k])


def _rank_control(log_path: str | None, start: int | None = None) -> tuple[int, list[int]]:
    """How many ranks' own log lines show the seed-off round actually skipping the seed.

    The driver's refusal (RESIN_DS41_CP4_POOL_SEED_FILE in the boot environment) proves the DRIVER's
    environment only: the followers are separate processes spawned before the driver ran, so only each
    follower's own `[cp4seed] rank R ... flag 0 ... -> SEED SKIPPED` line proves the flag reached it.  A
    seed-off arm whose match is not backed by four such lines is INCONCLUSIVE, not NOT EXERCISED -- the first
    probe boot read a rank-0-only control as "not exercised".
    Returns (-1, []) when no log path is given.
    """
    if not log_path:
        return -1, []
    try:
        text = Path(log_path).read_text(errors="replace")
    except OSError:
        return -1, []
    ranks: set[int] = set()
    for line in text.splitlines():
        if "[cp4seed]" not in line or "-> SEED SKIPPED" not in line or " flag 0 " not in line:
            continue
        hit = re.search(r"rank (\d+)", line)
        if not hit:
            continue
        if start is not None:
            at = re.search(r"start (\d+)", line)
            if not at or int(at.group(1)) != start:
                continue
        ranks.add(int(hit.group(1)))
    return len(ranks), sorted(ranks)


def _write_flag(path: str, on: bool) -> None:
    Path(path).write_text("1\n" if on else "0\n")


def run_cp4_pool_probe(engine, raw, spec, checkpoint, options) -> int:
    prompts_path = Path(
        os.environ.get("RESIN_CP4_POOL_PROBE_PROMPTS")
        or os.environ["RESIN_PREFILL_GATE"]
    )
    prompts = _load_prompts(prompts_path)
    names = list(prompts)
    if len(names) < 2:
        raise RuntimeError(
            f"{prompts_path} gave {len(names)} prompt(s); the probe needs two"
        )
    A, B = names[0], names[1]
    prompts["p20k_dirty"] = _dirty_prompt(
        prompts[A], os.environ.get("RESIN_CP4_POOL_PROBE_DIRTY")
    )
    n_predict = int(os.environ.get("RESIN_PREFILL_GATE_N", "24"))
    threshold = float(os.environ.get("RESIN_PREFILL_GATE_MARGIN", str(DEFAULT_MARGIN)))
    seed_file = os.environ.get("RESIN_CP4_POOL_PROBE_SEED_FILE")
    if not seed_file:
        raise RuntimeError(
            "RESIN_CP4_POOL_PROBE_SEED_FILE is required (the seed flag the driver toggles)"
        )
    # THE FLAG'S ENV VAR MUST ALREADY BE IN THE BOOT ENVIRONMENT, because the round runs on all four ranks and
    # the followers were spawned (and inherited the env) BEFORE this driver runs: setting it here reaches rank
    # 0 alone, which makes the "seed off" arm a rank-0-only control (the first probe run's mistake).
    if os.environ.get("RESIN_DS41_CP4_POOL_SEED_FILE") != seed_file:
        raise RuntimeError(
            "RESIN_DS41_CP4_POOL_SEED_FILE must equal RESIN_CP4_POOL_PROBE_SEED_FILE IN THE BOOT ENVIRONMENT "
            "(the run script exports it before the ranks are spawned): the followers inherit the env only at "
            f"spawn, so an env set here reaches rank 0 alone (have "
            f"{os.environ.get('RESIN_DS41_CP4_POOL_SEED_FILE')!r}, want {seed_file!r})"
        )
    _write_flag(seed_file, True)

    reference = None
    reference_path = os.environ.get("RESIN_PREFILL_GATE_REFERENCE")
    if reference_path and Path(reference_path).exists():
        try:
            loaded = json.loads(Path(reference_path).read_text())
        except Exception as error:  # noqa: BLE001 - a diagnostic must not kill the boot
            print(
                f"[c4probe] reference {reference_path} does not parse ({error}): comparison SKIPPED",
                flush=True,
            )
            loaded = None
        if loaded and loaded.get("results"):
            reference = loaded
    print(
        f"[c4probe] prompts {A} {len(prompts[A])}, {B} {len(prompts[B])}, dirty {len(prompts['p20k_dirty'])}; "
        f"reference {'yes' if reference is not None else 'NO'}; n_predict {n_predict}; seed file {seed_file}",
        flush=True,
    )

    arms: dict[str, dict] = {}

    def one(arm: str, prompt: str, *, clear: bool, seed: bool) -> dict:
        if clear:
            _clear(engine)
        _write_flag(seed_file, seed)
        t0 = time.perf_counter()
        rec = _run_one(engine, arm, prompts[prompt], n_predict)
        rec["seconds"] = time.perf_counter() - t0
        rec["seed"] = seed
        rec["cleared"] = clear
        rec["prompt"] = prompt
        arms[arm] = rec
        _say(arm, rec, reference, threshold)
        return rec

    def cohort(arm: str, members: list[str], *, clear: bool, seed: bool) -> None:
        if clear:
            _clear(engine)
        _write_flag(seed_file, seed)
        t0 = time.perf_counter()
        got = _run_batch(engine, members, prompts, n_predict)
        for prompt in members:
            rec = got[prompt]
            rec["seconds"] = time.perf_counter() - t0
            rec["seed"] = seed
            rec["cleared"] = clear
            rec["prompt"] = prompt
            arms[f"{arm}:{prompt}"] = rec
            _say(f"{arm}:{prompt}", rec, reference, threshold)

    # ---- Phase 1: B1, the restored-prefix pool seed ------------------------------------------------
    # NOTE `_clear` EMPTIES THE WHOLE PREFIX CACHE, so the arms that need a cache hit never clear: the dirty
    # prompt's FIRST run is cold on its own (nothing has cached its prefix), and it leaves A's cached prefix
    # in place for the hit arms that follow.
    one("up_cold", A, clear=True, seed=True)  # sanity + caches A's prefix
    one(
        "dirty_cold", "p20k_dirty", clear=False, seed=True
    )  # cold by construction; fills the POOL with D's pages
    one(
        "down_hit_on", B, clear=False, seed=True
    )  # B1 POSITIVE: cache hit, dirty pool, seed on
    one(
        "dirty_hit", "p20k_dirty", clear=False, seed=True
    )  # re-dirty the pool (a hit re-seeds D's own pages)
    one(
        "down_hit_off", B, clear=False, seed=False
    )  # B1 NEGATIVE CONTROL: same arm, seed off
    one("dirty_hit2", "p20k_dirty", clear=False, seed=True)
    one("down_hit_on2", B, clear=False, seed=True)  # A/B/A

    # ---- Phase 2: the intermittent decode flip (the cache-hit arms first: the clears below empty it) ---
    one("up_hit", A, clear=False, seed=True)  # the control prompt (never flipped)
    # how many repeats of the cache-hit arm sample the flip: 6 by default, more costs ~1.7 s an arm and the
    # flip was never seen in the first boot that ran this probe (0 of 10 cache-hit arms), so a rate needs
    # samples
    n_hits = int(os.environ.get("RESIN_CP4_POOL_PROBE_HITS", "6"))
    for i in range(n_hits):
        one(f"down_hit{i + 1}", B, clear=False, seed=True)
    cohort(
        "batch_hit", [A, B], clear=False, seed=True
    )  # the batch arm that flipped at 18
    # THE COLD COHORT: two requests admitted together against an EMPTY cache, both prefilled by CP4 rounds --
    # the serving shape's interleaved case (bs 2..8), where one card's compressed pool holds whichever
    # request's round ran last and each round must re-seed from its own arena. Both arms are compared to the
    # reference; `_budget` now sizes a cohort's token phase too, so both run to 24 tokens.
    cohort("batch_cold", [A, B], clear=True, seed=True)
    one("down_cold", B, clear=True, seed=True)  # is the flip there from scratch?
    one("down_cold2", B, clear=True, seed=True)

    # ---- verdicts ----------------------------------------------------------------------------------
    def ref_ok(arm: str) -> tuple[bool | None, str]:
        rec = arms.get(arm)
        if rec is None:
            return None, "missing"
        why = _invalid(rec)
        if why is not None:
            return None, f"INVALID: {why}"
        if reference is None:
            return None, "no reference"
        want = _reference_ids(reference, rec["prompt"])
        if want is None:
            return None, "no reference ids"
        res = _classify(rec["generated"], want, rec["prompt"], reference, threshold)
        if res["ok"]:
            return True, "MATCH"
        return (
            False,
            f"diverge at {res['first_divergence']} -- {res.get('verdict', '')}",
        )

    verdicts: list[str] = []
    on_ok, on_txt = ref_ok("down_hit_on")
    on2_ok, on2_txt = ref_ok("down_hit_on2")
    off_ok, off_txt = ref_ok("down_hit_off")
    # the seed-off round's start position is the prefix the cache restored (the arm's cached_tokens)
    off_start = int((arms.get("down_hit_off") or {}).get("cached_tokens") or 0) or None
    n_ranks, which_ranks = _rank_control(
        os.environ.get("RESIN_CP4_POOL_PROBE_LOG"), off_start
    )
    if 0 <= n_ranks < 4:
        verdicts.append(
            f"B1 INCONCLUSIVE: only {n_ranks} rank(s) ({which_ranks}) logged `-> SEED SKIPPED` with flag 0 "
            f"at start {off_start}: the seed-off control did not reach every rank (down_hit_off "
            f"{off_txt})"
        )
    elif on_ok and on2_ok and off_ok is False:
        verdicts.append(
            "B1 CONFIRMED: down_hit_on / down_hit_on2 MATCH the reference on a dirty pool, down_hit_off "
            "(seed off on all four ranks) DIVERGES -> the fix works and the arm exercises the bug"
        )
    elif on_ok and on2_ok and off_ok is True:
        verdicts.append(
            "B1 NOT EXERCISED AT TOKEN LEVEL: down_hit_off (seed off on all four ranks -- the boot env "
            f"guarantees the flag reached every rank; rank-log check: {n_ranks if n_ranks >= 0 else 'skipped'}) "
            "ALSO matches the reference -> the tokens are insensitive "
            "to the pool's prefix pages (the sampled column's top-512 selection + the argmax margins absorb "
            "them). Run with RESIN_DS41_CP4_POOL_VERIFY=1 for the byte-level mechanism check ([cp4seed])"
        )
    else:
        verdicts.append(f"B1 INCONCLUSIVE: on {on_txt}; on2 {on2_txt}; off {off_txt}")
    cold = [ref_ok("down_cold"), ref_ok("down_cold2")]
    hits = [ref_ok(f"down_hit{i + 1}") for i in range(n_hits)]
    flips = [f"down_hit{i + 1}:{t}" for i, (ok, t) in enumerate(hits) if ok is False]
    flips += [f"down_cold:{t}" for ok, t in cold if ok is False]
    verdicts.append(
        f"FLIP: down_cold {'/'.join(t for _, t in cold)}; down_hit "
        f"{sum(1 for ok, _ in hits if ok is False)} of {n_hits} diverge "
        f"({'; '.join(flips) if flips else 'none'}); "
        f"up_hit {ref_ok('up_hit')[1]}; batch_hit {ref_ok('batch_hit:' + A)[1]} / {ref_ok('batch_hit:' + B)[1]}"
    )
    def same(x: str, y: str) -> str:
        ra, rb = arms.get(x), arms.get(y)
        if ra is None or rb is None:
            return "missing"
        if ra["generated"] == rb["generated"]:
            return "EQUAL"
        a_ids, b_ids = ra["generated"], rb["generated"]
        at = next(
            (i for i, (u, v) in enumerate(zip(a_ids, b_ids)) if u != v),
            min(len(a_ids), len(b_ids)),
        )
        return f"DIFFER at {at}"

    verdicts.append(
        f"CROSS-PREFIX: dirty cold vs hit {same('dirty_cold', 'dirty_hit')} / "
        f"{same('dirty_cold', 'dirty_hit2')} (no reference for the synthetic document: equality is the check); "
        f"batch_cold {ref_ok('batch_cold:' + A)[1]} / {ref_ok('batch_cold:' + B)[1]}"
    )
    for line in verdicts:
        print(f"[c4probe] VERDICT {line}", flush=True)

    out_path = os.environ.get("RESIN_CP4_POOL_PROBE_OUT")
    report = {
        "probe": "cp4-pool-probe",
        "prompts_file": str(prompts_path),
        "reference_file": reference_path,
        "reference_present": reference is not None,
        "n_predict": n_predict,
        "margin_threshold_nats": threshold,
        "arms": arms,
        "verdicts": verdicts,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=1))
        print(f"[c4probe] report {out_path}", flush=True)
    return 0


def _say(arm: str, rec: dict, reference: dict | None, threshold: float) -> None:
    """One line per arm: what it produced, how many steps, whether it was a cache hit, and the reference."""
    detail = ""
    if reference is not None:
        want = _reference_ids(reference, rec["prompt"])
        if want is not None:
            why = _invalid(rec)
            if why is not None:
                detail = f" | INVALID {why}"
            else:
                res = _classify(
                    rec["generated"], want, rec["prompt"], reference, threshold
                )
                detail = (
                    " | vs ref MATCH"
                    if res["ok"]
                    else f" | vs ref diverge at {res['first_divergence']} ({res.get('verdict', '')})"
                )
    print(
        f"[c4probe] {arm:<16} {rec['prompt']:<12} cached {rec['cached_tokens']:>6} steps {rec['steps']:>3} "
        f"{rec['seconds']:5.2f} s seed {int(rec['seed'])} clear {int(rec['cleared'])} "
        f"ids {rec['generated'][:10]}{detail}",
        flush=True,
    )
