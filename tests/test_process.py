"""Real spawned workers preserve rank arguments, failures, and group cleanup."""

from __future__ import annotations

import os
import shutil
import signal
import threading
import time
from pathlib import Path
from typing import Literal

import pytest

import resin


@pytest.fixture(autouse=True)
def _python_sigterm_watcher(monkeypatch):
    """Every test in this module exercises the PYTHON watcher unless it says otherwise.

    The workers are separate PROCESSES, so a monkeypatch of `resin.process` changes the parent and not the
    children -- an environment variable reaches both, which is why `_native_sigterm_watcher` reads one. Without
    this fixture, every test here fails on a build whose runtime carries the native `sigwaitinfo` watcher, because
    `_block_terminate` stands down and the fake workers install no watcher at all: a failure for a reason that is
    not a defect, and one that only appeared when the extension was first rebuilt with that watcher in it.

    `test_the_native_watcher_owns_the_signal_and_the_python_one_stands_down` deletes it, because that test is
    about the native path.
    """
    monkeypatch.setenv("RESIN_NO_NATIVE_SIGTERM_WATCHER", "1")



def _record_rank(rank: int, directory: str, value: str) -> None:
    Path(directory, f"{rank}.txt").write_text(value)


def _fail(rank: int, ready_path: str) -> None:
    if rank == 0:
        # Ensure the peer is running when the failure is reported.
        deadline = time.monotonic() + 10
        while not Path(ready_path).exists():
            if time.monotonic() > deadline:
                raise RuntimeError("peer did not start")
            time.sleep(0.01)
        raise ValueError("worker exception detail")
    Path(ready_path).touch()
    time.sleep(60)


def _wait_for(path: Path, message: str) -> None:
    deadline = time.monotonic() + 10
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(message)
        time.sleep(0.01)


def _fail_when_released(rank: int, ready_path: str, release_path: str) -> None:
    """Hold rank 0 until the parent has deleted the group's error directory, then fail."""
    if rank == 1:
        Path(ready_path).touch()
        _wait_for(Path(release_path), "parent did not release the failure")
        time.sleep(60)
        return
    _wait_for(Path(ready_path), "peer did not start")
    _wait_for(Path(release_path), "parent did not release the failure")
    raise ValueError("traceback survived a deleted error directory")


def test_a_worker_traceback_survives_a_deleted_error_directory(tmp_path: Path) -> None:
    """The group's scratch directory can be removed while its workers run.

    A worker must recreate the report directory and still deliver its traceback; the failure
    report is the only evidence of the cause, and losing it leaves "exited with code 1".
    """
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    context = resin.process.spawn(
        _fail_when_released,
        (str(ready), str(release)),
        devices=["cpu", "cpu"],
        numa="off",
        join=False,
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            if time.monotonic() > deadline:
                raise AssertionError("worker did not start")
            time.sleep(0.01)
        shutil.rmtree(context._error_path(0).parent)
        release.touch()
        with pytest.raises(resin.process.ProcessError) as raised:
            context.join(timeout=15)
        assert "traceback survived a deleted error directory" in str(raised.value)
        assert "ValueError" in raised.value.worker_traceback
    finally:
        context.close()


def test_a_failure_report_falls_back_to_stderr_when_its_parent_is_a_file(
    tmp_path: Path, capsys
) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")

    resin.process._write_failure_report(0, str(blocked / "0.txt"), "Traceback: the cause")

    stderr = capsys.readouterr().err
    assert "could not write failure report" in stderr
    assert "Traceback: the cause" in stderr


def test_spawn_places_failure_reports_under_the_scratch_root(
    monkeypatch, tmp_path: Path
) -> None:
    configured = tmp_path / "scratch"
    configured.mkdir()
    monkeypatch.setattr(resin.process, "scratch_mkdtemp", lambda _prefix: configured)
    context = resin.process.spawn(_sleep, devices=["cpu"], numa="off", join=False)
    try:
        report = context._error_path(0)
        assert report.parent == configured
        assert configured.is_dir()
    finally:
        context.close()


def test_a_present_but_empty_report_is_not_reported_as_a_bare_exit(
    tmp_path: Path,
) -> None:
    from unittest.mock import Mock

    context = resin.process.ProcessContext(tmp_path)
    context.processes = [Mock(pid=123, exitcode=1)]  # type: ignore[list-item]
    (tmp_path / "0.txt").write_text("", encoding="utf-8")

    error = context._failure([0])

    assert "no failure report was written" in error.worker_traceback
    assert "stderr" in error.worker_traceback


def _exit(rank: int) -> None:
    os._exit(7)


def _sleep(rank: int) -> None:
    time.sleep(60)


def _large_failure(rank: int) -> None:
    raise ValueError("x" * 200_000)


def _system_exit(rank: int, code: int | None) -> None:
    raise SystemExit(code)


def _fail_slowly(rank: int) -> None:
    """One worker fails at once; the other takes its time about it before failing too."""
    if rank == 0:
        raise ValueError("worker 0 failed at once")
    time.sleep(2.0)
    raise ValueError("worker 1 failed late")


def _both_fail(rank: int) -> None:
    """Both workers fail on their own, and neither failure may hide the other."""
    raise ValueError(f"worker {rank} failed on its own")


def _early_success(rank: int) -> None:
    if rank == 1:
        time.sleep(60)


def test_spawn_waits_and_returns_reaped_context(tmp_path: Path) -> None:
    context = resin.process.spawn(
        _record_rank, (str(tmp_path), "hello"), devices=["cpu", "cpu"], numa="off"
    )
    assert isinstance(context, resin.process.ProcessContext)
    assert context.placements == [None, None]
    assert [process.exitcode for process in context.processes] == [0, 0]
    assert [Path(tmp_path, f"{rank}.txt").read_text() for rank in range(2)] == [
        "hello",
        "hello",
    ]
    assert context.join(timeout=0)
    context.close()


def test_worker_exception_stops_and_reaps_peers(tmp_path: Path) -> None:
    context = resin.process.spawn(
        _fail,
        (str(tmp_path / "ready"),),
        devices=["cpu", "cpu"],
        numa="off",
        join=False,
    )
    with pytest.raises(
        resin.process.ProcessError, match="worker exception detail"
    ) as raised:
        context.join(timeout=15)
    assert raised.value.rank == 0
    assert raised.value.exitcode == 1
    assert "ValueError" in raised.value.worker_traceback
    assert all(not process.is_alive() for process in context.processes)
    assert all(process.exitcode is not None for process in context.processes)
    with pytest.raises(resin.process.ProcessError):
        context.join()


def test_nonzero_exit_is_reported() -> None:
    with pytest.raises(resin.process.ProcessError, match="rank 0.*code 7") as raised:
        resin.process.spawn(_exit, devices=["cpu"], numa="off")
    assert "no failure report was written" in raised.value.worker_traceback
    assert "stderr" in raised.value.worker_traceback


@pytest.mark.parametrize("code", [None, 0])
def test_successful_system_exit_is_preserved(code: int | None) -> None:
    context = resin.process.spawn(_system_exit, (code,), devices=["cpu"], numa="off")
    assert context.processes[0].exitcode == 0


def test_unsuccessful_system_exit_preserves_code() -> None:
    with pytest.raises(resin.process.ProcessError, match="code 9") as raised:
        resin.process.spawn(_system_exit, (9,), devices=["cpu"], numa="off")
    assert raised.value.exitcode == 9
    assert "SystemExit: 9" in raised.value.worker_traceback


def test_every_failing_worker_is_reported() -> None:
    """A group where more than one worker fails reports every cause, not the first.

    A worker's death stops its peers, and the peers' reports used to be lost twice over: the
    context cleaned its temporary directory on the first failure, so a peer could not write, and
    only one failure was ever read. Both tracebacks must reach the raised error -- a real cause
    behind a shutdown artifact is an hour of chasing the wrong thing.
    """
    with pytest.raises(resin.process.ProcessError) as raised:
        resin.process.spawn(_both_fail, devices=["cpu", "cpu"], numa="off")
    error = raised.value
    # The message carries both, so a log line is enough to see what happened.
    assert "worker 0 failed on its own" in str(error), str(error)
    assert "worker 1 failed on its own" in str(error), str(error)
    # And each failure is a record, in rank order, with its own traceback.
    assert [rank for rank, _, _, _ in error.failures] == [0, 1], error.failures
    assert "worker 0 failed on its own" in error.failures[0][3]
    assert "worker 1 failed on its own" in error.failures[1][3]


def test_a_peer_that_fails_slowly_is_reported_too() -> None:
    """A peer's teardown can take seconds; terminating it first loses the real cause.

    The failure path waits a settle window before stopping the survivors, so a worker that is
    raising on its own -- with an accelerator context to unwind, say -- still gets its traceback
    into the report instead of being reported as a shutdown.
    """
    with pytest.raises(resin.process.ProcessError) as raised:
        resin.process.spawn(_fail_slowly, devices=["cpu", "cpu"], numa="off")
    error = raised.value
    assert "worker 0 failed at once" in str(error), str(error)
    assert "worker 1 failed late" in str(error), str(error)


def test_large_traceback_does_not_block_worker_exit() -> None:
    context = resin.process.spawn(
        _large_failure, devices=["cpu"], numa="off", join=False
    )
    try:
        with pytest.raises(resin.process.ProcessError) as raised:
            context.join(timeout=15)
        assert len(raised.value.worker_traceback) > 200_000
    finally:
        context.close()


def test_timeout_leaves_workers_running_until_close() -> None:
    context = resin.process.spawn(
        _sleep, devices=["cpu", "cpu"], numa="off", join=False
    )
    started = time.monotonic()
    assert not context.join(timeout=0.05)
    assert time.monotonic() - started < 1
    assert any(process.is_alive() for process in context.processes)
    context.close()
    context.close()
    assert all(not process.is_alive() for process in context.processes)
    assert all(process.exitcode is not None for process in context.processes)


def test_context_manager_closes_workers_when_body_raises() -> None:
    context = resin.process.spawn(_sleep, devices=["cpu"], numa="off", join=False)
    with pytest.raises(ValueError, match="caller failed"):
        with context:
            raise ValueError("caller failed")
    assert not context.processes[0].is_alive()


def test_server_monitor_detects_early_success_and_reaps_peers(
    monkeypatch, capsys
) -> None:
    from resin.backend.parallel import monitor_process_context

    context = resin.process.spawn(
        _early_success, devices=["cpu", "cpu"], numa="off", join=False
    )
    exited = threading.Event()
    exitcodes = []

    def exit_host(code):
        exitcodes.append(code)
        exited.set()

    # Workers were already spawned and have their own os module. Only replace
    # the hosting process's final exit so this test can inspect group cleanup.
    monkeypatch.setattr(os, "_exit", exit_host)
    try:
        monitor_process_context(context, "test-server")
        assert exited.wait(timeout=10), "monitor waited for the still-running peer"
        assert exitcodes == [1]
        assert all(not process.is_alive() for process in context.processes)
        assert "worker process exited unexpectedly" in capsys.readouterr().out
    finally:
        context.close()


def test_partial_start_failure_reaps_started_worker(monkeypatch) -> None:
    real_context = resin.process.mp.get_context("spawn")
    created = []

    class BrokenContext:
        def Process(self, **kwargs):
            process = real_context.Process(**kwargs)
            created.append(process)
            if len(created) == 2:

                def fail_start():
                    raise RuntimeError("start failed")

                monkeypatch.setattr(process, "start", fail_start)
            return process

    monkeypatch.setattr(resin.process.mp, "get_context", lambda method: BrokenContext())
    with pytest.raises(RuntimeError, match="start failed"):
        resin.process.spawn(_sleep, devices=["cpu", "cpu"], numa="off", join=False)
    assert created[0].exitcode is not None
    assert not created[0].is_alive()


@pytest.mark.parametrize("numa", ["auto", "required"])
def test_cpu_placement_modes_are_available(
    numa: Literal["auto", "required"], tmp_path: Path
) -> None:
    context = resin.process.spawn(
        _record_rank, (str(tmp_path), "cpu"), devices=["cpu"], numa=numa
    )
    assert (tmp_path / "0.txt").read_text() == "cpu"
    assert len(context.placements) == 1
    assert context.placements[0] is not None
    assert context.placements[0].device == "cpu"
    assert context.placements[0].reason is None


def test_invalid_options_fail_before_start() -> None:
    with pytest.raises(ValueError, match="numa"):
        resin.process.spawn(_sleep, devices=["cpu"], numa="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="at least one"):
        resin.process.spawn(_sleep, devices=[])
    with pytest.raises(TypeError, match="sequence"):
        resin.process.spawn(_sleep, devices="cpu")


def _window_holder(rank: int, capture_path: str, blocked_path: str, window_seconds: float) -> None:
    """Rank 2 stands in for a rank that hit its deadline: it writes the marker, then sits in its window.

    Ranks 0 and 1 block in the transport receive and register a signalled capture, as the real workers do.
    """
    from resin.process import capture_on_terminate

    if rank == 2:
        # wait until the peers are blocked, so the test cannot pass because they had not started
        _wait_for(Path(blocked_path), "the peers never reached their blocking call")
        marker = os.environ[resin.process.MARKER_ENV]
        token = os.environ[resin.process.TOKEN_ENV]
        Path(marker).write_text(
            f"rank=2\npid={os.getpid()}\ntoken={token}\ndiag=/nonexistent\nreason=test\n",
            encoding="utf-8",
        )
        time.sleep(window_seconds)  # the DFA window: alive, not exiting
        return
    capture_on_terminate(lambda reason: Path(capture_path).write_text(reason, encoding="utf-8"))
    if rank == 0:
        Path(blocked_path).touch()
    threading.Event().wait()


def test_a_failing_ranks_marker_reaches_the_survivors_while_it_is_in_its_window(
    tmp_path: Path, monkeypatch
):
    """THE GAP. The deadline path writes its capture and then opens a 720 s window, and the launcher only learned of
    a failure when a worker EXITED -- so a rank in its window left its peers blocked in the receive and the TDR
    killed all four with the survivors having written nothing. Two wedges cost three ranks' evidence that way.

    Here rank 2 writes the marker and then stays alive, exactly as a rank in its window does. The two blocked ranks
    must be signalled and must write their captures WHILE rank 2 is still alive -- that is the assertion, not merely
    that they eventually write.

    THE PYTHON WATCHER IS PINNED ON, because this test exercises IT. A build whose runtime carries the native
    `sigwaitinfo` watcher makes `_block_terminate` stand down (two `sigwait`s on one signal is a race with one
    winner), so on such a build these fake workers would install no watcher at all and the test would fail for a
    reason that is not a defect -- which is what it did the first time a boot-capable `.so` was rebuilt. The pin is
    the whole point of `_native_sigterm_watcher` being a function a test can replace.
    """
    pass  # the module-level fixture below sets the variable for every test

    capture = tmp_path / "capture.txt"
    blocked = tmp_path / "blocked"
    context = resin.process.spawn(
        _window_holder,
        (str(capture), str(blocked), 2.0),
        devices=["cpu", "cpu", "cpu"],
        numa="off",
        join=False,
    )
    try:
        # THE LAUNCHER MUST BE IN ITS JOIN LOOP for the poll to run -- that is where it waits in production, and the
        # whole point is that the poll lives there. So join on a background thread and watch from this one.
        outcome: dict[str, bool] = {}

        def joining() -> None:
            outcome["ok"] = context.join(timeout=10)

        launcher = threading.Thread(target=joining, daemon=True)
        launcher.start()
        # the marker appears, and the survivors capture within a poll or two -- well before rank 2's window ends
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not capture.exists():
            time.sleep(0.01)
        assert capture.exists(), "the survivors were never signalled: the marker was not polled"
        assert capture.read_text(encoding="utf-8") == resin.process.SIGNALLED_CAPTURE_REASON
        # AND THE WINDOW-HOLDER IS STILL ALIVE: the captures did not wait for it to exit
        assert context.processes[2].is_alive(), "the capture only landed after the failing rank exited"
        launcher.join(timeout=10)
        # the group then finishes normally: the survivors' exit codes are a consequence of the signal, not causes
        assert outcome.get("ok") is True
    finally:
        context.close()


def _quick_exit(rank: int) -> None:
    time.sleep(0.05)


def test_without_a_marker_the_launcher_neither_signals_nor_slows_down(
    tmp_path: Path, monkeypatch
) -> None:
    """THE ARM THAT PROTECTS THE PRODUCT. A launcher that polls a file on every join is a launcher that can hang or
    reap on a filesystem hiccup, so the poll must be a cap on the EXISTING wait rather than a sleep added to it.

    THE INTERVAL IS DELIBERATELY LONG HERE. A worker's own startup and exit cost ~0.2 s, which is close to the real
    250 ms interval -- so a sleep-shaped poll would hide inside that and the test would pass on the bug. With the
    interval at 1 s the two shapes are unmistakable: as a cap it costs nothing (the wait returns the moment a
    worker exits), as a sleep it costs a full second.
    """
    monkeypatch.setattr(resin.process, "MARKER_POLL_SECONDS", 1.0)

    def joined(marker: bool) -> float:
        context = resin.process.spawn(_quick_exit, (), devices=["cpu", "cpu"], numa="off", join=False)
        try:
            if not marker:
                context.marker = None  # the pre-change launcher: no poll at all
            started = time.monotonic()
            assert context.join(timeout=5) is True
            return time.monotonic() - started
        finally:
            context.close()

    polled = min(joined(True) for _ in range(3))
    unpolled = min(joined(False) for _ in range(3))
    # WELL BELOW THE INTERVAL: the poll is a cap, so a healthy join is not even one interval long.
    assert polled < 0.5, (
        f"a healthy join took {polled:.3f}s with a 1 s poll interval -- the interval has become latency, which "
        "means the poll is a sleep rather than a cap on the existing wait"
    )
    assert polled < unpolled + 0.3, (
        f"the poll added {polled - unpolled:.3f}s to a healthy join (polled {polled:.3f}s, unpolled "
        f"{unpolled:.3f}s)"
    )
    # and no marker means no signal: nothing was captured
    assert not list(tmp_path.glob("*.txt"))


def _capture_then_block(rank: int, capture_path: str, blocked_path: str, register: int) -> None:
    """Rank 0 stands in for a follower blocked in ``receive()``; rank 1 fails so the launcher reaps the group.

    ``register`` is 1 or 0 so the negative arm can be the same code with the capture not registered -- otherwise
    a test that passes on the bug would prove nothing.
    """
    if rank == 0:
        if register:
            resin.process.capture_on_terminate(
                lambda reason: Path(capture_path).write_text(reason, encoding="utf-8")
            )
        Path(blocked_path).touch()
        threading.Event().wait()  # never set: a blocked call that does not return
        return
    _wait_for(Path(blocked_path), "the peer never reached its blocking call")
    raise RuntimeError("rank 1 failed")


def test_a_signalled_rank_captures_before_the_launcher_kills_it(
    tmp_path: Path, monkeypatch
) -> None:
    """THE SURVIVORS' EVIDENCE. `_capture_diag` runs only when a STEP returns an error, and a follower blocked in
    `receive()` never returns one -- so a wedge leaves the blocked ranks with nothing written, which is how one
    wedge produced one capture out of four ranks.

    The launcher already does the right thing: `_reap` sends SIGTERM, waits a grace, then SIGKILL. What was
    missing was a receiver. This exercises the REAL `_reap` path (no mock of it), with the settle window
    shortened so the test is sub-second.
    """
    capture = tmp_path / "capture.txt"
    blocked = tmp_path / "blocked"
    # the parent's settle window before SIGTERM; the reaping happens in THIS process, so this is the knob
    monkeypatch.setattr(resin.process, "FAILURE_SETTLE_SECONDS", 0.2)
    # THE PYTHON WATCHER IS PINNED ON, because this test exercises IT: on a build whose runtime carries the
    # native `sigwaitinfo` watcher, `_block_terminate` stands down and these fake workers install no watcher at
    # all -- a failure for a reason that is not a defect. See the sibling test's note.
    pass  # the module-level fixture below sets the variable for every test
    with pytest.raises(resin.process.ProcessError, match="rank 1 failed"):
        resin.process.spawn(
            _capture_then_block,
            (str(capture), str(blocked), 1),
            devices=["cpu", "cpu"],
            numa="off",
        )
    assert capture.exists(), "the signalled rank wrote nothing: the receiver is not wired"
    assert capture.read_text(encoding="utf-8") == resin.process.SIGNALLED_CAPTURE_REASON
    # AND IT SAYS WHY IT EXISTS: a capture that claims a deadline it never hit is worse than no file
    assert "not a deadline" in capture.read_text(encoding="utf-8")


def test_a_signalled_rank_with_no_capture_registered_writes_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    """THE NEGATIVE ARM. Same spawn, same SIGTERM, same blocked peer -- only the registration differs. Without
    this arm the test above would pass on a bug that wrote a file for some other reason."""
    capture = tmp_path / "capture.txt"
    blocked = tmp_path / "blocked"
    monkeypatch.setattr(resin.process, "FAILURE_SETTLE_SECONDS", 0.2)
    with pytest.raises(resin.process.ProcessError, match="rank 1 failed"):
        resin.process.spawn(
            _capture_then_block,
            (str(capture), str(blocked), 0),
            devices=["cpu", "cpu"],
            numa="off",
        )
    assert not capture.exists(), "a capture was written although none was registered"


def _handler_worker(rank: int, blocked_path: str, seen_path: str) -> None:
    """Rank 0 installs its OWN SIGTERM handler after the mask, then blocks; rank 1 fails."""
    if rank == 0:
        signal.signal(signal.SIGTERM, lambda signum, frame: Path(seen_path).touch())
        Path(blocked_path).touch()
        threading.Event().wait()
        return
    _wait_for(Path(blocked_path), "the peer never reached its blocking call")
    raise RuntimeError("rank 1 failed")


def test_the_sigterm_watcher_still_runs_the_workers_own_handler(
    tmp_path: Path, monkeypatch
) -> None:
    """SERVING MUST NOT LOSE ITS HANDLER. `_serve_gaudi_rank` installs `_stop_while_loading` on SIGTERM, and
    blocking the signal for the watcher would silently break its orderly stop if the watcher swallowed it. The
    watcher captures and then calls whatever handler is installed."""
    seen = tmp_path / "handler-ran"
    blocked = tmp_path / "blocked"
    monkeypatch.setattr(resin.process, "FAILURE_SETTLE_SECONDS", 0.2)
    with pytest.raises(resin.process.ProcessError, match="rank 1 failed"):
        resin.process.spawn(
            _handler_worker, (str(blocked), str(seen)), devices=["cpu", "cpu"], numa="off"
        )
    assert seen.exists(), "the watcher swallowed SIGTERM and serving's handler never ran"



def test_the_native_watcher_owns_the_signal_and_the_python_one_stands_down(monkeypatch):
    """THE GIL-PROOF WATCHER, and the reason the Python one stands down.

    `resin/process.py::capture_on_terminate`'s Python thread works unless the blocked call holds the GIL.
    The runtime now masks SIGTERM at `rg_init` and waits in a native `sigwaitinfo` thread
    (`install_sigterm_watcher`), which cannot be defeated by the GIL. Two `sigwait`s on one signal is a race with
    one winner, so `_block_terminate` stands down when `_native_sigterm_watcher()` is true: the winner is decided
    rather than raced, and the Python path remains for a process where the runtime is not loaded.

    The second arm is the one that would have shipped a bug: with the flag true, the Python watcher must not mask
    or start a thread, because a mask left behind by it would steal the signal from the native one.
    """
    import threading

    def watcher_threads() -> list[str]:
        return [t.name for t in threading.enumerate() if t.name == "resin-sigterm"]

    before = watcher_threads()
    # ARM 1: the native watcher is present -> nothing is installed here, and SIGTERM is not masked by us
    monkeypatch.setattr(resin.process, "_native_sigterm_watcher", lambda: True)
    resin.process._block_terminate()
    assert watcher_threads() == before, "a Python watcher was started although the native one owns the signal"

    # ARM 2: no native watcher -> the Python one is installed, as before
    monkeypatch.setattr(resin.process, "_native_sigterm_watcher", lambda: False)
    resin.process._block_terminate()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not watcher_threads():
        time.sleep(0.01)
    assert watcher_threads(), "the Python watcher was not installed when the native one is absent"


def _window_holder_foreign_token(
    rank: int, capture_path: str, blocked_path: str, window_seconds: float
) -> None:
    """`_window_holder`, except that rank 2 stamps a token that is NOT this context's.

    That is what a second `spawn` in the launcher produces: `RESIN_RUN_TOKEN` is process-global, so the second
    spawn overwrites it and a marker written afterwards carries the wrong token while sitting at exactly the right
    path. Ranks 0 and 1 register the signalled capture and block.
    """
    from resin.process import capture_on_terminate

    if rank == 2:
        _wait_for(Path(blocked_path), "the peers never reached their blocking call")
        marker = os.environ[resin.process.MARKER_ENV]
        Path(marker).write_text(
            f"rank=2\npid={os.getpid()}\ntoken=not-this-runs-token\ndiag=/nonexistent\nreason=test\n",
            encoding="utf-8",
        )
        time.sleep(window_seconds)
        return
    capture_on_terminate(lambda reason: Path(capture_path).write_text(reason, encoding="utf-8"))
    if rank == 0:
        Path(blocked_path).touch()
    threading.Event().wait()


def test_a_marker_at_our_own_path_is_honoured_whatever_token_it_carries(tmp_path: Path):
    """THE PATH IS THE IDENTITY.

    `context.marker` is `<this spawn's scratch directory>/failed`, and that directory is a fresh `mkdtemp` per
    `spawn`, so a marker at that path is this run's marker by construction. A token cannot add discrimination the
    path does not already give, and it can only REJECT a marker that is genuinely ours -- which is what happened
    here: the marker is at the right path, the poll is running, and the old token comparison returned early, so the
    survivors were never signalled and wrote nothing.

    This is written as the rule rather than as a regression against a token comparison, so it survives a later
    decision that tokens are a good idea: whatever a marker at OUR path says about itself, it is ours.
    """
    capture = tmp_path / "capture.txt"
    blocked = tmp_path / "blocked"
    context = resin.process.spawn(
        _window_holder_foreign_token,
        (str(capture), str(blocked), 2.0),
        devices=["cpu", "cpu", "cpu"],
        numa="off",
        join=False,
    )
    try:
        outcome: dict[str, bool] = {}

        def joining() -> None:
            outcome["ok"] = context.join(timeout=10)

        launcher = threading.Thread(target=joining, daemon=True)
        launcher.start()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not capture.exists():
            time.sleep(0.01)
        assert capture.exists(), (
            "a marker at our own path was ignored because of its token: the path is the identity and the "
            "token is process-global, so this is a false negative that loses the survivors' captures"
        )
        assert capture.read_text(encoding="utf-8") == resin.process.SIGNALLED_CAPTURE_REASON
        # the difference is EVIDENCE: counted, not acted on
        assert context.marker_token_mismatch >= 1
        launcher.join(timeout=10)
        assert outcome.get("ok") is True
    finally:
        context.close()


class _FakeProcess:
    """A peer that is alive until it is terminated. `_signal_peers_on_marker` touches nothing else."""

    def __init__(self) -> None:
        self.terminated = 0

    def is_alive(self) -> bool:
        return self.terminated == 0

    def terminate(self) -> None:
        self.terminated += 1


def _context(directory: Path, token: str, peers: int = 3) -> resin.process.ProcessContext:
    context = resin.process.ProcessContext(directory)
    context.marker = directory / "failed"
    context.token = token
    context.processes = [_FakeProcess() for _ in range(peers)]  # type: ignore[list-item]
    return context


def test_two_spawns_in_one_process_do_not_confuse_each_other(tmp_path: Path):
    """THE PROPERTY THE TOKEN WAS TRYING TO GIVE, and the path gives it for free: a context honours the marker at
    ITS path and no other. The two contexts here share a token, which is what a second `spawn` in the launcher
    produces -- the environment is process-global, so the token cannot be what tells them apart, and a comparison
    on it would honour BOTH markers or NEITHER depending on which spawn wrote the environment last.
    """
    first = _context(tmp_path / "first", token="one")
    second = _context(tmp_path / "second", token="two")
    first.marker.parent.mkdir()
    second.marker.parent.mkdir()
    # a marker at the SECOND context's path, carrying the FIRST context's token
    second.marker.write_text("rank=1\npid=0\ntoken=one\nreason=test\n", encoding="utf-8")
    first._signal_peers_on_marker()
    second._signal_peers_on_marker()
    assert [p.terminated for p in first.processes] == [0, 0, 0], (
        "the first context acted on the second's marker: the path is the identity and it did not use it"
    )
    assert [p.terminated for p in second.processes] == [1, 0, 1], "the second context's own marker was honoured"
    # and the reverse: a marker at the first context's path
    third = _context(tmp_path / "third", token="two")
    first.marker.write_text("rank=0\npid=0\ntoken=two\nreason=test\n", encoding="utf-8")
    third._signal_peers_on_marker()
    assert [p.terminated for p in third.processes] == [0, 0, 0]


def test_a_marker_that_does_not_say_which_rank_signals_every_peer(tmp_path: Path):
    """A MARKER WITH NO `rank=` LINE IS NOT AN IGNORE: it says a rank is failing and not which one, so every live
    peer is signalled. One extra capture is cheap; a missing one is the whole reason the marker exists."""
    context = _context(tmp_path, token="abc")
    tmp_path.mkdir(exist_ok=True)
    context.marker.write_text("pid=0\ntoken=abc\nreason=test\n", encoding="utf-8")
    context._signal_peers_on_marker()
    assert [p.terminated for p in context.processes] == [1, 1, 1]
    assert context.marker_ignored == 0, "nothing was ignored"


def test_a_marker_with_an_unreadable_rank_line_is_counted_and_logged(tmp_path: Path, caplog):
    """A GUARD THAT SILENTLY DOES NOTHING IS HOW A WEDGE FAILS WITH NO EVIDENCE TWICE. This is the one marker that
    cannot be acted on: it names a rank and the name is not a number. It is counted and said once -- the poll
    wakes four times a second, so once a reason and not once a wakeup."""
    import logging

    context = _context(tmp_path, token="abc")
    tmp_path.mkdir(exist_ok=True)
    context.marker.write_text("rank=notanumber\npid=0\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="resin.process"):
        for _ in range(4):  # four poll wakeups
            context._signal_peers_on_marker()
    assert [p.terminated for p in context.processes] == [0, 0, 0]
    assert context.marker_ignored == 4, "counted on every wakeup"
    ignored = [r for r in caplog.records if "NOT being signalled" in r.getMessage()]
    assert len(ignored) == 1, "logged once, not once a wakeup"
    assert str(context.marker) in ignored[0].getMessage(), "the line names the marker"


def test_an_unreadable_marker_is_counted_and_logged(tmp_path: Path, caplog):
    """The other silent early return: a marker that exists and cannot be read. A `stat` that says yes and a read
    that says no is not "no marker"."""
    import logging

    context = _context(tmp_path, token="abc")
    tmp_path.mkdir(exist_ok=True)
    context.marker.write_text("rank=1\ntoken=abc\n", encoding="utf-8")
    context.marker.chmod(0o000)
    try:
        with caplog.at_level(logging.WARNING, logger="resin.process"):
            context._signal_peers_on_marker()
    finally:
        context.marker.chmod(0o600)
    assert context.marker_ignored == 1
    assert [p.terminated for p in context.processes] == [0, 0, 0]
    assert any("cannot be read" in record.getMessage() for record in caplog.records)
