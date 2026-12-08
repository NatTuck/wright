"""Small, framework-independent worker groups with optional NUMA placement."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import shutil
import signal
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, Literal

import resin
from resin.scratch import mkdtemp as scratch_mkdtemp

#: How long a peer that is failing on its own is given to finish before it is terminated. A
#: worker writes its traceback and exits within microseconds of raising, but its teardown can be
#: slow (an accelerator context, a native library): terminating it first would lose the cause
#: and report the shutdown instead.
FAILURE_SETTLE_SECONDS = 5.0


class _Stopping(Exception):
    """A stop signal arrived during ``join_stopping_on_signals``' wait."""


class ProcessError(RuntimeError):
    """A worker raised an exception or exited unsuccessfully.

    ``failures`` holds one ``(rank, pid, exitcode, traceback)`` record per worker that failed,
    in rank order. A worker's death stops its peers, and a peer that had already failed is a
    cause too: reporting only the first is how a real exception gets hidden behind the shutdown
    that followed it. ``rank``, ``pid``, ``exitcode`` and ``worker_traceback`` describe the
    first failure, which is what most callers want.
    """

    def __init__(self, failures: Sequence[tuple[int, int | None, int | None, str]]) -> None:
        self.failures = tuple(failures)
        self.rank, self.pid, self.exitcode, self.worker_traceback = self.failures[0]
        super().__init__(
            "\n".join(
                f"worker rank {rank} (pid {pid}) exited with code {exitcode}"
                + (f"\n{detail}" if detail else "")
                for rank, pid, exitcode, detail in self.failures
            )
        )


def _write_failure_report(rank: int, error_path: str, detail: str) -> None:
    """Persist a worker's traceback for the parent, recreating a vanished report directory.

    The parent needs the traceback even when the scratch root has been removed underneath the
    group.  If the file cannot be written, print the same report to stderr rather than replacing
    the cause with the reporting failure.
    """

    path = Path(error_path)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.write_text(detail, encoding="utf-8")
    except OSError as report_error:
        try:
            print(
                f"resin worker rank {rank}: could not write failure report {path}: "
                f"{report_error}",
                file=sys.stderr,
            )
            print(detail, file=sys.stderr)
        except OSError:
            # stderr may itself be closed; the original exception still propagates below.
            pass


def _run_worker(rank: int, fn: Callable[..., Any], args: tuple, error_path: str):
    try:
        fn(rank, *args)
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0):
            raise
        # A file cannot fill a pipe while the parent is busy starting or waiting
        # for other workers. Read it only after this process has exited.
        _write_failure_report(rank, error_path, traceback.format_exc())
        if isinstance(error, SystemExit):
            raise
        raise SystemExit(1) from None


class ProcessContext:
    """Own spawned workers and stop their peers if any worker fails.

    ``join`` waits for the whole group, with one timeout for all workers.
    ``close`` terminates and reaps remaining workers. Exiting a context manager
    waits on success and closes the group if its body raises.
    ``placements`` records each rank's effective binding, or ``None`` when NUMA
    placement is disabled.
    """

    def __init__(self, directory: Path) -> None:
        self.processes: list[BaseProcess] = []
        self.placements: list[resin.numa.Binding | None] = []
        self._directory = directory
        self._remaining: set[int] = set()
        # Ranks this context stopped itself: their exit code is a consequence, not a cause.
        self._terminated: set[int] = set()
        self._closed = False
        self._error: ProcessError | None = None

    def _error_path(self, rank: int) -> Path:
        return self._directory / f"{rank}.txt"

    def _failure(self, ranks: Sequence[int]) -> ProcessError:
        failures = []
        for rank in ranks:
            process = self.processes[rank]
            try:
                detail = self._error_path(rank).read_text(encoding="utf-8")
            except OSError as error:
                detail = (
                    f"no failure report was written for rank {rank} at "
                    f"{self._error_path(rank)} ({error}); the worker may have printed its "
                    "traceback to stderr"
                )
            if not detail:
                detail = (
                    f"no failure report was written for rank {rank} at "
                    f"{self._error_path(rank)}; the worker may have printed its traceback to stderr"
                )
            failures.append((rank, process.pid, process.exitcode, detail))
        return ProcessError(failures)

    def _failed(self) -> list[int]:
        """Every worker that failed on its own, in rank order."""
        return [
            rank
            for rank, process in enumerate(self.processes)
            if process.exitcode not in (None, 0) and rank not in self._terminated
        ]

    def join(self, timeout: float | None = None) -> bool:
        """Return true when all workers exit successfully; raise on failure.

        A timeout returns false without stopping workers. A worker failure
        terminates and reaps its peers before raising :class:`ProcessError`.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be nonnegative")
        if self._error is not None:
            raise self._error
        if self._closed:
            if self._failed():
                self._error = self._failure(self._failed())
                raise self._error
            return True
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._remaining:
            sentinels = {
                self.processes[rank].sentinel: rank for rank in self._remaining
            }
            remaining = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            ready = wait(sentinels, timeout=remaining)
            if not ready:
                return False
            for sentinel in ready:
                assert isinstance(sentinel, int)
                rank = sentinels[sentinel]
                process = self.processes[rank]
                process.join()
                self._remaining.remove(rank)
            if self._failed():
                break
        if self._failed():
            # Stop the peers, then read every report: a peer that failed on its own has written
            # its traceback by now, and the directory outlives it. The settle window is generous
            # because a peer that is failing too may take a while to tear down, and its own
            # traceback says more than the shutdown that follows it.
            self._reap(FAILURE_SETTLE_SECONDS)
            self._error = self._failure(self._failed())
            self.close()
            raise self._error
        self.close()
        return True

    def join_stopping_on_signals(self, grace: float) -> None:
        """Join, and on SIGTERM or SIGINT ask rank 0 to stop the group.

        Rank 0 shuts its peers down in order. After ``grace`` seconds, or on a second signal,
        the remaining workers are terminated. Raises as :meth:`join` does.
        """
        deadline: list[float | None] = [None]
        waiting = [False]

        def stop(signum, frame) -> None:
            if deadline[0] is None:
                deadline[0] = time.monotonic() + grace
                if self.processes[0].is_alive():
                    self.processes[0].terminate()
            else:
                deadline[0] = 0.0
            if waiting[0]:
                waiting[0] = False
                raise _Stopping  # out of a wait with no timeout (the group serves: no polling)

        previous = {
            number: signal.signal(number, stop)
            for number in (signal.SIGTERM, signal.SIGINT)
        }
        try:
            while True:
                try:
                    waiting[0] = deadline[0] is None
                    done = self.join(timeout=None if waiting[0] else 0.25)
                    waiting[0] = False
                    if done:
                        break
                except _Stopping:
                    pass
                if deadline[0] is not None and time.monotonic() >= deadline[0]:
                    break
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            self.close()

    def _reap(self, grace: float = 1.0) -> None:
        """Stop and reap every live worker, keeping the error reports.

        A peer that is failing on its own is given ``grace`` seconds to finish first: its own
        traceback says more than the shutdown that follows it. A peer that outlasts even that is
        terminated, and its report is lost -- which is why the failure path asks for a longer
        window than a shutdown does.
        """
        started = [process for process in self.processes if process.pid is not None]
        deadline = time.monotonic() + grace
        for process in started:
            if process.is_alive():
                process.join(timeout=max(0.0, deadline - time.monotonic()))
        for rank, process in enumerate(self.processes):
            if process.pid is not None and process.is_alive():
                self._terminated.add(rank)
                process.terminate()
        deadline = time.monotonic() + grace
        for process in started:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in started:
            if process.is_alive():
                process.kill()
        for process in started:
            process.join()
        self._remaining.clear()

    def close(self, grace: float = 1.0) -> None:
        """Terminate and reap live workers; release temporary error reports."""
        if self._closed:
            return
        self._reap(grace)
        shutil.rmtree(self._directory, ignore_errors=True)
        self._closed = True

    def __enter__(self) -> ProcessContext:
        return self

    def __exit__(self, exc_type, exc_value, tb) -> None:
        try:
            if exc_type is None:
                self.join()
        finally:
            self.close()


def spawn(
    fn: Callable[..., Any],
    args: tuple = (),
    *,
    devices: Sequence[str],
    numa: Literal["auto", "off", "required"] = "auto",
    join: bool = True,
) -> ProcessContext:
    """Spawn ``fn(rank, *args)`` once per device, without importing Torch.

    Device entries control host placement; workers select their own accelerator.
    ``auto`` uses available NUMA placement, ``required`` fails if placement cannot
    be applied, and ``off`` retains the caller's placement. Functions and their
    arguments must be picklable, as with Python's ``spawn`` start method.
    """
    if numa not in ("auto", "off", "required"):
        raise ValueError("numa must be 'auto', 'off', or 'required'")
    if isinstance(devices, (str, bytes)):
        raise TypeError("devices must be a sequence of device strings")
    devices = tuple(devices)
    if not devices or any(not isinstance(device, str) for device in devices):
        raise ValueError("devices must contain at least one device string")
    args = tuple(args)
    context = ProcessContext(scratch_mkdtemp("resin-process-"))
    multiprocessing = mp.get_context("spawn")
    try:
        for rank, device in enumerate(devices):
            process = multiprocessing.Process(
                target=_run_worker,
                args=(rank, fn, args, str(context._error_path(rank))),
                name=f"resin-worker-{rank}",
            )
            context.processes.append(process)
            if numa == "off":
                placement = nullcontext()
            else:
                placement = resin.numa.bind(device=device, strict=numa == "required")
            with placement as binding:
                context.placements.append(binding)
                process.start()
            context._remaining.add(rank)
        if join:
            context.join()
        return context
    except BaseException:
        context.close()
        raise


def die_with_parent(parent: int) -> None:
    """Kill this worker when ``parent`` exits, so that it cannot keep holding a device.

    SIGKILL, because a Python handler cannot run while a thread is inside native code.
    """
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    # The parent can exit before prctl takes effect.
    if os.getppid() != parent:
        os._exit(1)


__all__ = ["ProcessContext", "ProcessError", "die_with_parent", "spawn"]
