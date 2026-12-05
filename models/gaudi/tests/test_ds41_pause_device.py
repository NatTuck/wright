"""Pause and resume a stream against a real KV cache, with no HTTP anywhere.

The engine-level tests prove the arithmetic with a stub runner; this is the only test that
runs pause/resume against real KV on real cards. It drives ``Engine.submit``/``step``/
``set_paused`` directly, exactly as a serving loop does before the frontend exists.

Two greedy streams share the batch. One is paused while a step is in flight -- with overlap on,
a decoding stream is in flight most rounds, which is the case that used to drop the pause
silently -- and then resumed. What must hold:

- the paused stream produces no token while it is paused;
- it gives up its running slot, so a third request is admitted while it waits;
- the other stream's tokens are unaffected by the pause;
- the resumed stream's tokens are identical to a run where nothing was paused: none lost, none
  repeated.

The cards are discovered: every accelerator this process can open, unless ``VT_HPU_CARDS`` names
a grant (only needed where which cards you get is ambiguous). ``DS41_CKPT`` gives the checkpoint.
Both runs are full TP4 on four cards.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest


def _granted_cards() -> list[str]:
    """The accelerator devices this process may use, as ``/sys/class/accel`` indices.

    ``VT_HPU_CARDS`` is an override for a host where which cards you get is ambiguous -- a
    queue script's grant on a shared machine. It is not required: with it unset, the answer is
    whatever this process can actually open.

    That has to come from the device nodes, not ``/sys/class/accel``. The sysfs class lists every
    card on the host, and a container is passed through only some of them -- here sysfs shows eight
    and four are usable, so discovering from sysfs picks devices that exist but cannot be opened
    (``rg_init`` reports them as "busy", which is misleading). The nodes live under ``/dev/accel``,
    which is a directory: the device is ``/dev/accel/accel1``, not ``/dev/accel1``.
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
# Two streams of a known length, and a third that proves a paused stream frees its slot.
TOKENS = 12
SLOTS = 2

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
        max_batch_size=SLOTS + 2,
        max_seq_len=4096,
        engram="host",
        native_ranks=group,
    )
    if rank > 0:
        runner.serve()
        runner.close()
        return
    # The driver's close is what tells the followers to stop, so it runs even when the test
    # fails: a failure then shows as this rank's own error, not as their closed channel.
    try:
        result = _drive(Engine, SamplingParams, runner, out)
    except BaseException as error:
        import traceback

        Path(f"{out}.json").write_text(
            json.dumps({"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        )
        runner.close()
        raise
    runner.close()
    Path(f"{out}.json").write_text(json.dumps(result))


def _drive(Engine, SamplingParams, runner, out: str) -> dict:
    """The whole test on rank 0: a reference run, then a run with a pause in it."""
    engine = Engine(
        runner,
        max_running_requests=SLOTS,
        context_length=4096,
        prefix_cache=True,
        enable_overlap=True,
    )
    prompt = [100 + index for index in range(64)]
    greedy = SamplingParams(max_output_tokens=TOKENS, temperature=0.0)

    def run(pause: bool) -> dict:
        first = engine.submit(prompt, sampling_params=greedy)
        second = engine.submit(prompt, sampling_params=greedy)
        tokens: dict[int, list[int]] = {first.request_id: [], second.request_id: []}
        paused = False
        extra_admitted = None
        steps = 0
        while engine.has_work() and steps < 400:
            steps += 1
            for event in engine.step():
                tokens.setdefault(event.request_id, []).append(event.token_id)
            if not pause or paused:
                continue
            # Pause the first stream once both are decoding. The step that just ran may have
            # left it in flight, which is the case a scheduler-only pause cannot see.
            if len(tokens[first.request_id]) >= 2 and len(tokens[second.request_id]) >= 2:
                assert engine.set_paused(first.request_id, True), (
                    "the pause must reach a stream whose step is in flight"
                )
                paused = True
                paused_at = len(tokens[first.request_id])
                second_at = len(tokens[second.request_id])
                # A paused stream must not hold a running slot: a third request runs.
                third = engine.submit(prompt, sampling_params=greedy)
                extra_admitted = third.request_id
                while third.request_id not in tokens or len(tokens[third.request_id]) < 2:
                    for event in engine.step():
                        tokens.setdefault(event.request_id, []).append(event.token_id)
                # The step that was already in flight when the pause landed may still deliver
                # its token; nothing after it may.
                assert len(tokens[first.request_id]) - paused_at <= 1, (
                    "only the token already in flight may arrive after a pause"
                )
                settled = len(tokens[first.request_id])
                for _ in range(3):
                    if not engine.has_work():
                        break
                    for event in engine.step():
                        tokens.setdefault(event.request_id, []).append(event.token_id)
                    assert len(tokens[first.request_id]) == settled, (
                        "a paused stream produces no token"
                    )
                assert len(tokens[second.request_id]) > second_at, (
                    "the other stream keeps decoding while one is paused"
                )
                assert engine.set_paused(first.request_id, False), "the resume must apply"
        first_result = [int(token) for token in first.take_result()]
        second_result = [int(token) for token in second.take_result()]
        return {
            "first": first_result,
            "second": second_result,
            "paused": pause,
            "steps": steps,
            "third": extra_admitted,
        }

    reference = run(pause=False)
    resumed = run(pause=True)
    result = {"reference": reference, "resumed": resumed}
    Path(f"{out}.json").write_text(json.dumps(result))
    return result


def test_a_paused_stream_resumes_without_losing_or_repeating_a_token(tmp_path):
    from resin.process import spawn

    entries = [Path(f"/sys/class/accel/accel{i}") for i in CARDS[:RANKS]]
    cards = [os.path.basename(os.path.realpath(e / "device")) for e in entries]
    out = str(tmp_path / "pause")
    import secrets

    path = os.path.join(tempfile.mkdtemp(prefix="ds41-pause-"), "group")
    try:
        spawn(
            _worker,
            args=(cards, path, secrets.token_bytes(16), out),
            devices=[f"pci:{c}" for c in cards],
        )
    finally:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
    result = json.loads(Path(f"{out}.json").read_text())
    assert "error" not in result, result
    reference, resumed = result["reference"], result["resumed"]
    assert len(reference["first"]) == TOKENS, reference
    # Nothing lost and nothing repeated: the paused-then-resumed stream is the reference run.
    assert resumed["first"] == reference["first"], (resumed["first"], reference["first"])
    # The stream that was never paused is untouched by its neighbour's pause.
    assert resumed["second"] == reference["second"], (resumed["second"], reference["second"])
    # A paused stream gave up its slot, so a third request was admitted while it waited.
    assert resumed["third"] is not None
