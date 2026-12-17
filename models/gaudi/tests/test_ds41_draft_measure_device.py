"""Measure one decode step's cost, its host breakdown and what the drafter produced (issue #11).

Not an assertion: this is the data a fix is planned from. Issue #11's log shows a 2-row verify step
at ~225 ms while the drafter drafted token 0 (which the target always rejects) on every row, and
nothing in it attributes the time: the engine's line carries the step's elapsed only, and the host
fills, submits and waits are separate counters that the elapsed hides.

So this drives ``Engine.submit``/``Engine.step`` directly on four cards -- no HTTP anywhere -- with
two greedy streams and drafting on, and prints one line a step:

    step 3: wall 225.4 ms | host fill 12.30 submit 0.40 image_wait 0.00 output_wait 1.20 gate 0.00
      announce 0.10 ms | 2 rows x 4 columns (bucket 8) verify | drafts 6 accepted 0
      | anchors [101, 101] drafts [[0, 0, 0], [0, 0, 0]]

``wall`` is the whole step on this rank; ``host`` is the executor's own counters' delta over the
same step; ``bucket`` is the compiled decode shape the step ran (``rows * (k + 1)`` columns for a
verify, ``rows`` for a plain step), which is the step function a sparse model's cost follows; and
the anchors and drafts are what the drafter actually produced.

The run is eight decode steps: the boot dominates (~1-2 min), and that is the point -- this is the
harness a fix is measured with, not a test that runs in a loop.

The second test in this file is the overlap one: ``test_an_overlap_run_that_flips_the_policy_keeps_its
_tokens`` runs the same engine with ``enable_overlap=True`` (the production shape, which the
measurement above cannot see), forces the draft policy to turn drafting off and back on mid-run, and
asserts the token stream is identical to the same run with drafting off. It is the validation the
overlap path needs; the measurement is the attribution.

    DS41_CKPT=/path/to/DeepSeek-V4.1-Flash-1017 VT_HPU_CARDS=0,1,2,3 \\
        .venv/bin/python -m pytest models/gaudi/tests/test_ds41_draft_measure_device.py -s
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import tempfile
import time
from pathlib import Path

import pytest


def _granted_cards() -> list[str]:
    """The accelerator devices this process may open, as ``/dev/accel`` indices.

    The nodes live under ``/dev/accel``, which is a directory: the device is ``/dev/accel/accel1``,
    not ``/dev/accel1``. ``/sys/class/accel`` lists every card on the host, and a container is passed
    through only some of them, so discovering from sysfs picks devices that exist but cannot be
    opened (``rg_init`` then reports them as "busy", which is misleading).
    """
    granted = [c for c in re.split(r"[ ,]+", os.environ.get("VT_HPU_CARDS", "").strip()) if c]
    if granted:
        return granted
    return sorted(
        entry.name.removeprefix("accel")
        for entry in Path("/dev/accel").glob("accel[0-9]*")
    )


CARDS = _granted_cards()
CHECKPOINT = Path(os.environ.get("DS41_CKPT", ""))
RANKS = 4
# Two greedy streams: the issue's shape is a 2-row verify step, where one row accepting nothing is
# routine and every row accepting nothing is the dead-drafter signature. Override the width with
# ``DS41_MEASURE_STREAMS``: at two rows the draft policy may decide that a verify step does not pay
# (a verify costs a plain step of rows * (k + 1) columns, so it needs most drafts accepted), and
# then no verify step runs at all -- which is itself the answer for the issue, but leaves the
# drafter unobserved. A wider batch is where drafting pays, so that is where it can be measured.
STREAMS = int(os.environ.get("DS41_MEASURE_STREAMS", "2"))
STEPS = int(os.environ.get("DS41_MEASURE_STEPS", "12"))
# The deployment's shape is 512k, and a decode step's cost grows with the positions it attends over, so
# the context and the prompt are both overridable: the issue's request was ~24k positions.
CONTEXT = int(os.environ.get("DS41_MEASURE_CONTEXT", "4096"))
PROMPT = int(os.environ.get("DS41_MEASURE_PROMPT", "64"))
# The issue's deployment ran `--spec-draft-n-max 3`, so a 2-row verify step is 2 * 4 = 8 columns --
# the shape TODO.md measures at 63.8 ms, against the ~225 ms the issue reports. Without this the
# runner loads no DSpark and every step is plain, which is what the first run of this harness did.
DRAFT = 3

pytestmark = [
    pytest.mark.skipif(
        len(CARDS) < RANKS
        or not Path("/usr/include/habanalabs/synapse_api.h").exists()
        or shutil.which("tpc-clang") is None
        or not os.environ.get("DS41_CKPT")
        or not (CHECKPOINT / "config.json").exists(),
        reason="requires four openable cards, the Synapse SDK, tpc-clang and the DS41 checkpoint",
    ),
    # A boot dominates: four cards, the checkpoint, the recipes, then the steps. Measured at ~3m10s a
    # test, past the 180 s hung-test bound a branch that sets one will apply to everything in the
    # suite. Ask for the longer bound here; the mark is inert where pytest-timeout is not installed.
    pytest.mark.timeout(1800),
]


def _worker(
    rank: int, cards: list[str], path: str, token: bytes, out: str, mode: str = "measure"
) -> None:
    from resin import Engine, SamplingParams
    from resin._resin import GaudiRanks
    from resin_models_gaudi import ranks as par
    from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner

    group = GaudiRanks(path, token, rank, RANKS)
    runner = DeepSeekV41GaudiRunner(
        str(CHECKPOINT),
        card=par.accel_index(cards[rank]),
        max_batch_size=STREAMS + 2,
        max_seq_len=CONTEXT,
        engram="host",
        draft_tokens=DRAFT,
        native_ranks=group,
    )
    if rank > 0:
        runner.serve()
        runner.close()
        return
    # The driver's close is what tells the followers to stop, so it runs even when the measurement
    # fails: a failure then shows as this rank's own error, not as their closed channel.
    try:
        if mode == "flip":
            result = _flip(Engine, SamplingParams, runner)
        else:
            result = _measure(Engine, SamplingParams, runner)
    except BaseException as error:
        import traceback

        _write_result(out, {
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        })
        runner.close()
        raise
    runner.close()
    # Print the headline before the transport: the numbers are the point, and a failed write must not
    # be the only thing a three-minute run leaves behind.
    if mode == "flip":
        on, off = result["drafting_on"], result["drafting_off"]
        compared = min(len(a) for a in off["tokens"])
        first = [
            _first_difference(a, b, compared)
            for a, b in zip(on["tokens"], off["tokens"])
        ]
        print(
            "worker flip: steps {} / {}, verify {} / {}, verify_to_plain={}, plain_to_verify={}; "
            "{} tokens a stream, compared {}; first difference per stream {} -> {}".format(
                on["steps"],
                off["steps"],
                on["verify_steps"],
                off["verify_steps"],
                on["verify_to_plain"],
                on["plain_to_verify"],
                result["tokens"],
                compared,
                first,
                "MATCH" if all(index >= compared for index in first) else "DIVERGED",
            ),
            flush=True,
        )
    _write_result(out, result)


def _write_result(out: str, result: dict) -> None:
    """Write the worker's result where the parent reads it.

    The parent creates the directory, but a three-minute run has outlived it more than once (a pytest
    temp-dir reaper, a failed peer taking the parent's cleanup with it), and losing the measurement to
    a missing directory after the work is done is a waste of a boot. So create it if it is gone.
    """
    target = Path(f"{out}.json")  # the parent reads `{out}.json`; `out` has no suffix
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result))


def _measure(Engine, SamplingParams, runner) -> dict:
    """The whole measurement on rank 0: two streams, one line a decode step."""
    engine = Engine(
        runner,
        max_running_requests=STREAMS,
        context_length=CONTEXT,
        prefix_cache=True,
        # Without overlap the step's wall time is the step's own span: plan, fill, device, samples.
        # With it, a step's wall includes the previous step's tail, and the attribution this exists
        # for would be the overlap's rather than the step's.
        enable_overlap=False,
    )
    executor = getattr(runner, "executor", None)
    if executor is None:
        raise RuntimeError("the runner has no native executor: this measures the native path")
    # The drafts are switched on the way a serving boot switches them on: the Engine's lease and the
    # runner's DSpark switch move together. Without it `Drafting::on` is false and every step is
    # plain -- the first run of this harness measured only plain steps for exactly that reason.
    from resin.bench import set_drafting

    set_drafting(engine, runner, True, runner.runner_config.max_speculative_rows)
    drafts_each = int(getattr(runner, "speculative_tokens", 0) or 0)
    columns = STREAMS * (drafts_each + 1)

    prompt = [100 + index % 1000 for index in range(PROMPT)]
    greedy = SamplingParams(max_output_tokens=STEPS + 2, temperature=0.0)
    streams = [engine.submit(prompt, sampling_params=greedy) for _ in range(STREAMS)]

    counters = dict(executor.timings)
    speculation = tuple(executor.speculation)
    steps: list[dict] = []
    tokens: dict[int, list[int]] = {stream.request_id: [] for stream in streams}
    # A long prompt is prefilled in chunks, and a chunk is a step too: it emits no tokens. Only a
    # step that emits a token is a decode step, which is the cost this measures -- counting prefill
    # chunks as steps made a 24k prompt's eight steps all prefill.
    while engine.has_work() and len(steps) < STEPS:
        started = time.perf_counter()
        events = list(engine.step())
        wall = (time.perf_counter() - started) * 1e3
        emitted = 0
        for event in events:
            if getattr(event, "token_id", None) is not None:
                emitted += 1
                tokens.setdefault(event.request_id, []).append(event.token_id)
        if not emitted:
            counters = dict(executor.timings)
            speculation = tuple(executor.speculation)
            continue
        now = dict(executor.timings)
        host = {name: now[name] - counters.get(name, 0) for name in now}
        counters = now
        spec = tuple(executor.speculation)
        verified = spec[0] > speculation[0]
        accepted = spec[2] - speculation[2]
        drafted = spec[1] - speculation[1]
        speculation = spec
        last = executor.last_verify if verified else None
        steps.append(
            {
                "step": len(steps) + 1,
                "wall_ms": wall,
                "host_ns": host,
                "verify": verified,
                "bucket": columns if verified else STREAMS,
                "drafts": drafted,
                "accepted": accepted,
                "rows": list(last[0]) if last else [],
                "anchors": list(last[1]) if last else [],
                "row_drafts": [list(row) for row in last[2]] if last else [],
            }
        )
        entry = steps[-1]
        print(
            "step {step}: wall {wall:.1f} ms | host {host} | {rows} rows x {width} columns "
            "(bucket {bucket}) {kind} | drafts {drafts} accepted {accepted} | anchors {anchors} "
            "drafts {row_drafts}".format(
                step=entry["step"],
                wall=entry["wall_ms"],
                host=" ".join(f"{name} {ns / 1e6:.2f}" for name, ns in sorted(host.items()))
                + " ms",
                rows=len(entry["rows"]) if entry["rows"] else STREAMS,
                width=(drafts_each + 1) if verified else 1,
                bucket=entry["bucket"],
                kind="verify" if verified else "plain",
                drafts=entry["drafts"],
                accepted=entry["accepted"],
                anchors=entry["anchors"],
                row_drafts=entry["row_drafts"],
            ),
            flush=True,
        )

    # The loop stops at STEPS whatever the streams have left, so a stream may still be unfinished:
    # drain it (bounded) before taking the result, or `take_result` raises "request has not
    # completed yet" and the whole measurement is lost after it has already printed.
    drained = 0
    while engine.has_work() and drained < 2 * STEPS:
        list(engine.step())
        drained += 1
    for stream in streams:
        stream.take_result()
    return {
        "drafts_each": drafts_each,
        "columns": columns,
        "steps": steps,
        "tokens": {str(k): v for k, v in tokens.items()},
    }


def _flip(Engine, SamplingParams, runner) -> dict:
    """An overlapping run in which the policy turns drafting off and back on, and the same run plain."""
    from resin.bench import set_drafting

    target = int(os.environ.get("DS41_OVERLAP_TOKENS", "120"))
    limit = int(os.environ.get("DS41_OVERLAP_STEPS", "240"))
    engine = Engine(
        runner,
        max_running_requests=STREAMS,
        context_length=CONTEXT,
        prefix_cache=True,
        # the production shape, and the one the measurement below cannot see
        enable_overlap=True,
    )
    executor = getattr(runner, "executor", None)
    if executor is None:
        raise RuntimeError("the runner has no native executor: this measures the native path")
    rows = int(getattr(runner.runner_config, "max_speculative_rows", STREAMS))
    prompt = [100 + index % 1000 for index in range(PROMPT)]
    greedy = SamplingParams(max_output_tokens=target + 8, temperature=0.0)

    def run(drafting: bool, fixed: int | None) -> dict:
        # One engine serves both runs, so the first must be drained completely before the second
        # switches the drafts: `set_max_speculative_rows` refuses while the Engine retains a
        # continuation ("Engine must drop its retained continuation first"), and a retained one would
        # also mean a step of the first run is still in flight.
        assert not engine.has_work(), (
            "the previous run must drain before set_drafting: a retained continuation refuses it"
        )
        set_drafting(engine, runner, drafting, rows if drafting else 0)
        # The fixed acceptance is what forces the flip: with no draft accepted, a verify step commits
        # one token for a step of rows * (k + 1) columns, so the policy goes plain within a step or
        # two -- and probes again once `probe_after` plain steps have run.
        executor.fixed_acceptance = fixed
        streams = [engine.submit(prompt, sampling_params=greedy) for _ in range(STREAMS)]
        index = {stream.request_id: i for i, stream in enumerate(streams)}
        tokens: list[list[int]] = [[] for _ in streams]
        kinds: list[bool] = []
        speculation = tuple(executor.speculation)
        steps = 0
        while steps < limit and min(len(t) for t in tokens) < target and engine.has_work():
            steps += 1
            emitted = False
            for event in engine.step():
                if getattr(event, "token_id", None) is not None:
                    emitted = True
                    tokens[index[event.request_id]].append(event.token_id)
            spec = tuple(executor.speculation)
            # a step that emitted a token is a decode step; the verify counter says which kind it ran
            if emitted:
                kinds.append(spec[0] > speculation[0])
            speculation = spec
        # the loop stops at the bound whatever the streams have left: drain before taking results
        drained = 0
        while engine.has_work() and drained < 2 * limit:
            list(engine.step())
            drained += 1
        for stream in streams:
            stream.take_result()
        pairs = list(zip(kinds, kinds[1:]))
        return {
            "tokens": tokens,
            "steps": steps,
            "verify_steps": sum(1 for kind in kinds if kind),
            "plain_steps": sum(1 for kind in kinds if not kind),
            "verify_to_plain": any(a and not b for a, b in pairs),
            "plain_to_verify": any(not a and b for a, b in pairs),
        }

    drafted = run(drafting=True, fixed=0)
    plain = run(drafting=False, fixed=None)
    return {"drafting_on": drafted, "drafting_off": plain, "tokens": target}


def _spawn(out_name: str, mode: str) -> dict:
    """Run one worker on the four cards and return its JSON result."""
    from resin.process import spawn

    entries = [Path(f"/sys/class/accel/accel{i}") for i in CARDS[:RANKS]]
    cards = [os.path.basename(os.path.realpath(e / "device")) for e in entries]
    # Not pytest's tmp_path (two pytest processes on this box reap each other's base temp directory,
    # and a worker's write into it then fails with ENOENT after the measurement has run), and not
    # /tmp either: a worker spawned for the cards has been observed to write a result the parent
    # cannot then read, which loses a three-minute boot to a path. The repo directory is the one
    # place both processes demonstrably share; the directory is removed in the `finally` below.
    out_dir = tempfile.mkdtemp(prefix=".ds41-measure-out-", dir=os.getcwd())
    out = os.path.join(out_dir, out_name)
    path = os.path.join(tempfile.mkdtemp(prefix="ds41-measure-"), "group")
    try:
        spawn(
            _worker,
            args=(cards, path, secrets.token_bytes(16), out, mode),
            devices=[f"pci:{c}" for c in cards],
        )
        result = json.loads(Path(f"{out}.json").read_text())
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
    if "error" in result:
        raise AssertionError(f"{result['error']}\n{result.get('traceback', '')}")
    return result


def _first_difference(a: list[int], b: list[int], limit: int) -> int:
    for index in range(min(limit, len(a), len(b))):
        if a[index] != b[index]:
            return index
    return min(limit, len(a), len(b))


def test_a_two_row_decode_step_can_be_attributed():
    """Prints one line a step; the assertion is only that the measurement ran."""
    result = _spawn("measure", "measure")
    assert result["steps"], "no decode step ran"
    print(
        "summary: {} steps, {} verify, {} plain; wall ms {}".format(
            len(result["steps"]),
            sum(1 for step in result["steps"] if step["verify"]),
            sum(1 for step in result["steps"] if not step["verify"]),
            [round(step["wall_ms"], 1) for step in result["steps"]],
        )
    )


def test_an_overlap_run_that_flips_the_policy_keeps_its_tokens():
    """The policy turns drafting off and back on mid-run, with overlap; the tokens must not move.

    The overlap path is the production shape (``enable_overlap`` defaults true) and it is the one the
    measurement above cannot see, because that runs without overlap. Here the policy is forced to
    flip -- a fixed acceptance of zero makes every verify step useless, so it goes plain within a
    step or two and probes again after ``probe_after`` plain steps -- and the token stream is compared
    with the same run where drafting is off throughout. Greedy sampling with no draft accepted
    commits the target's own sample either way, so any difference is a real defect: a lost or
    repeated token across the transition, a rank out of step, or KV written for a draft that was
    never committed.

    ``DS41_OVERLAP_TOKENS`` (default 120) is how many tokens each stream produces before the
    comparison; ``DS41_OVERLAP_STEPS`` (default 240) bounds the steps. The test skips -- rather than
    passing -- when the policy did not flip both ways inside that bound, because a run that never
    exercised the transition proves nothing.
    """
    result = _spawn("flip", "flip")
    on = result["drafting_on"]
    off = result["drafting_off"]
    if not (on["verify_to_plain"] and on["plain_to_verify"]):
        message = (
            "the policy did not flip both ways in {} steps (verify_to_plain={}, "
            "plain_to_verify={}): raise DS41_OVERLAP_STEPS".format(
                on["steps"], on["verify_to_plain"], on["plain_to_verify"]
            )
        )
        # DS41_OVERLAP_STRICT makes this a negative control: the old bug (a plain continuation that
        # announced verify and ran plain) could not produce `plain_to_verify` at all, so a run that
        # never gets back to verify is a regression, not a slow probe. A skip is the honest answer only
        # where the bound may simply be too short for this box's measured step times.
        if os.environ.get("DS41_OVERLAP_STRICT") == "1":
            pytest.fail(message)
        pytest.skip(message)
    target = result["tokens"]
    print(
        "flip: {} steps, {} verify / {} plain, verify_to_plain={}, plain_to_verify={}; "
        "{} tokens a stream".format(
            on["steps"],
            on["verify_steps"],
            on["plain_steps"],
            on["verify_to_plain"],
            on["plain_to_verify"],
            target,
        )
    )
    for index, (drafted, plain) in enumerate(zip(on["tokens"], off["tokens"])):
        assert len(drafted) >= target and len(plain) >= target, (
            f"stream {index} produced {len(drafted)}/{len(plain)} tokens, under the {target} compared"
        )
        assert drafted[:target] == plain[:target], (
            f"stream {index} diverged at token "
            f"{_first_difference(drafted, plain, target)} of {target} across the policy's flip"
        )
