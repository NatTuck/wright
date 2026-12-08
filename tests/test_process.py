"""Real spawned workers preserve rank arguments, failures, and group cleanup."""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path
from typing import Literal

import pytest

import resin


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
