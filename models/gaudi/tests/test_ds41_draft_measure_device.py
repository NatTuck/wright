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

pytestmark = pytest.mark.skipif(
    len(CARDS) < RANKS
    or not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None
    or not os.environ.get("DS41_CKPT")
    or not (CHECKPOINT / "config.json").exists(),
    reason="requires four openable cards, the Synapse SDK, tpc-clang and the DS41 checkpoint",
)


def _worker(rank: int, cards: list[str], path: str, token: bytes, out: str) -> None:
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
        result = _measure(Engine, SamplingParams, runner)
    except BaseException as error:
        import traceback

        Path(f"{out}.json").write_text(
            json.dumps(
                {
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                }
            )
        )
        runner.close()
        raise
    runner.close()
    Path(f"{out}.json").write_text(json.dumps(result))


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


def test_a_two_row_decode_step_can_be_attributed():
    """Prints one line a step; the assertion is only that the measurement ran."""
    from resin.process import spawn

    entries = [Path(f"/sys/class/accel/accel{i}") for i in CARDS[:RANKS]]
    cards = [os.path.basename(os.path.realpath(e / "device")) for e in entries]
    # Not pytest's tmp_path: two pytest processes on this box reap each other's base temp directory,
    # and a worker's write into it then fails with ENOENT -- after the measurement has already run,
    # so the whole run is lost to a path. The first run of this harness died exactly that way.
    out_dir = tempfile.mkdtemp(prefix="ds41-measure-out-")
    out = os.path.join(out_dir, "measure")
    path = os.path.join(tempfile.mkdtemp(prefix="ds41-measure-"), "group")
    try:
        spawn(
            _worker,
            args=(cards, path, secrets.token_bytes(16), out),
            devices=[f"pci:{c}" for c in cards],
        )
        result = json.loads(Path(f"{out}.json").read_text())
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
    if "error" in result:
        raise AssertionError(f"{result['error']}\n{result.get('traceback', '')}")
    assert result["steps"], "no decode step ran"
    print(
        "summary: {} steps, {} verify, {} plain; wall ms {}".format(
            len(result["steps"]),
            sum(1 for step in result["steps"] if step["verify"]),
            sum(1 for step in result["steps"] if not step["verify"]),
            [round(step["wall_ms"], 1) for step in result["steps"]],
        )
    )
