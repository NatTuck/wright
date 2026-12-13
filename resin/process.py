"""Small, framework-independent worker groups with optional NUMA placement."""

from __future__ import annotations

import ctypes
import logging
import multiprocessing as mp
import os
import secrets
import shutil
import signal
import sys
import threading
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

logger = logging.getLogger(__name__)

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


#: The first line of a signalled capture. It must NOT say "deadline": a file that misstates why it exists is
#: worse than no file, and this project has already been bitten by a capture claiming a deadline it never hit.
SIGNALLED_CAPTURE_REASON = (
    "resin diag: signalled by the launcher after another rank failed (not a deadline)"
)

#: The capture the SIGTERM watcher runs. A module global because the watcher is a thread that must see what the
#: worker registered after it started.
_terminate_capture: Callable[[str], None] | None = None


def _native_sigterm_watcher() -> bool:
    """Whether the native runtime owns SIGTERM for the signalled capture.

    This build's runtime masks SIGTERM at `rg_init` and waits in a native `sigwaitinfo` thread, which cannot be
    defeated by the GIL. Two `sigwait`s on one signal is a race with one winner, so `_block_terminate` stands down
    when this is true and the choice is made rather than raced.

    `RESIN_NO_NATIVE_SIGTERM_WATCHER` forces the Python watcher, and it is an ENVIRONMENT variable rather than a
    module constant for a reason a test found: the workers are separate PROCESSES, so a test that monkeypatches
    this module changes the parent and not the children. The variable reaches both, which is what makes the Python
    path exercisable on a build whose runtime carries the native watcher -- and without it those tests fail for a
    reason that is not a defect. The tree's convention applies: unset, empty or "0" means the native watcher wins
    if the build has it.
    """
    if os.environ.get("RESIN_NO_NATIVE_SIGTERM_WATCHER", "") not in ("", "0"):
        return False
    return bool(getattr(getattr(resin, "_resin", None), "NATIVE_SIGTERM_WATCHER", False))



def capture_on_terminate(capture: Callable[[str], None]) -> None:
    """Register the capture this rank writes when the launcher signals it after another rank failed.

    WHY A SIGNAL AND NOT A TIMEOUT. A serving follower legitimately idles between steps, so a bound on the gap
    between commands fires on a healthy server, and a bound on "mid-command" helps only when the hang is after
    the first array. A signal covers EVERY blocked state at once -- a device wait, the transport receive, a Gloo
    collective, a Python exception handler -- because the launcher already knows when a rank has failed and
    already signals the survivors (`ProcessContext._reap`: SIGTERM, a grace, then SIGKILL).

    WHY A WATCHER THREAD AND NOT A HANDLER. `rg_diag_capture` allocates, `dlopen`s, opens, writes and `fsync`s,
    so it is not async-signal-safe. More decisively, CPython runs a signal handler only in the main thread
    between bytecodes, and the rank this exists to document is blocked inside a C call (`Work.wait()`), where
    the handler never runs at all -- SIGTERM's default action then kills it with nothing written. `sigwait` in a
    dedicated thread has neither problem: the capture runs in an ordinary thread with a normal stack.

    THE LIMIT, STATED PLAINLY. This watcher needs the GIL to run Python, so it works unless the blocked call
    holds the GIL. `torch.distributed`'s `broadcast` and `Work.wait` release it, which covers the wedge that
    motivated this -- but a rank blocked in a C call that holds the GIL would never reach it.

    THE NATIVE WATCHER REMOVES THAT LIMIT, AND OWNS THE SIGNAL WHEN IT IS THERE. The runtime masks SIGTERM at
    `rg_init` and waits in a native `sigwaitinfo` thread (`install_sigterm_watcher`), which cannot be defeated by
    the GIL. `_block_terminate` reads `_resin.NATIVE_SIGTERM_WATCHER` and STANDS DOWN when it is true: whichever
    `sigwait` is already waiting owns the signal, so the winner is decided rather than raced. This Python path is
    kept for a build or a process where the native runtime is not loaded.

    WHAT THE PAIR STILL DOES NOT COVER: a SIGKILL. `ProcessContext._reap` escalates to it after the grace, and
    `die_with_parent` uses `PR_SET_PDEATHSIG = SIGKILL`; an OOM kill is SIGKILL too. No watcher can catch one, so
    a rank killed that way writes nothing -- and the failure marker (`write_fail_marker`) is the only path that
    still gets the group's other ranks captured.
    """
    global _terminate_capture
    _terminate_capture = capture


def _block_terminate() -> None:
    """Block SIGTERM in this process and start the watcher that acts on it.

    Called at worker entry, before the worker runs and therefore before any thread it creates: a thread created
    before the mask inherits an unblocked one and can take the signal itself, which is the default action.

    IT STANDS DOWN WHEN THE NATIVE WATCHER IS THERE. `_resin.NATIVE_SIGTERM_WATCHER` says this build's runtime
    masks SIGTERM at `rg_init` and waits in a native thread, which is GIL-proof. Two `sigwait`s on one signal is a
    race with one winner, so the choice is made here instead: the native one owns it, and this function returns
    without masking or starting a thread. The Python path stays for a process where the runtime is not loaded.
    """
    if _native_sigterm_watcher():
        return
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})

    def watch() -> None:
        signal.sigwait({signal.SIGTERM})
        try:
            capture = _terminate_capture
            if capture is not None:
                capture(SIGNALLED_CAPTURE_REASON)
        finally:
            # THE WORKER'S OWN HANDLER STILL RUNS. Serving installs `_stop_while_loading` on SIGTERM, and
            # swallowing the signal here would silently break its orderly stop -- so the watcher calls whatever
            # handler is installed (read at signal time, not at registration, so a handler installed later is
            # still honoured) and only then exits. With no handler, the default action was death anyway.
            handler = signal.getsignal(signal.SIGTERM)
            try:
                if callable(handler):
                    handler(signal.SIGTERM, None)
            except BaseException:
                pass
            os._exit(1)

    threading.Thread(target=watch, name="resin-sigterm", daemon=True).start()


#: How often the join loop looks for the failure marker while it waits. It is a cap on the EXISTING wait's
#: timeout, not a sleep: `multiprocessing.connection.wait` returns the moment a worker exits, so a healthy group's
#: join latency is unchanged -- the interval only decides how soon a marker written by a rank that has NOT exited
#: is noticed. That is the whole point: the deadline path writes its capture and then opens a 720 s DFA window, and
#: it does not exit until the window ends, so the launcher never reached `_reap` and three ranks wrote nothing.
MARKER_POLL_SECONDS = 0.25

#: The environment variable the deadline path writes its marker to, and the run token it stamps into it. `spawn`
#: sets both in the children's environment; with no `RESIN_FAIL_MARKER` the native side writes nothing at all, so
#: a binary that predates this change behaves exactly as before.
#:
#: THE TOKEN IS EVIDENCE, NOT A GUARD. It is the STEP CHANNEL's token (`resin/server/transport.py`), reused here
#: because the native side already reads it; it is process-global, so a second `spawn` overwrites it and a marker
#: stamped with an earlier spawn's token is still this run's marker -- the path says so. Comparing it rejected
#: markers that were genuinely ours; it is now reported and not acted on.
MARKER_ENV = "RESIN_FAIL_MARKER"
TOKEN_ENV = "RESIN_RUN_TOKEN"


def _run_token() -> str:
    """A token stamped into the marker as EVIDENCE of which spawn wrote it.

    It is NOT what a launcher compares: the marker's PATH is the identity (one `mkdtemp` a `spawn`), and the
    token is process-global, so a second spawn overwrites it -- a marker carrying an earlier spawn's token is
    still this run's marker. A stale marker in a reused directory cannot happen, because the directory is not
    reused: `close` removes it, and `mkdtemp` never returns the same name twice. The token is recorded and
    reported when it differs; it is never a reason to ignore a marker.
    """
    return secrets.token_hex(8)


def _run_worker(rank: int, fn: Callable[..., Any], args: tuple, error_path: str):
    # BEFORE THE WORKER RUNS, AND SO BEFORE ANY THREAD IT CREATES: a thread created before the mask inherits an
    # unblocked one and can take the launcher's SIGTERM itself -- the default action, instant death, no capture.
    _block_terminate()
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
        # THE FAILURE MARKER. The deadline path writes it, with this run's token, BEFORE it opens its DFA window --
        # because the window keeps the failing rank alive for up to 720 s and the launcher only learns of a failure
        # when a worker EXITS. Without the marker the survivors sat in the transport receive and the TDR killed all
        # four ranks with nothing written. `marker` is None when the caller set no path, and then nothing polls.
        self.marker: Path | None = None
        self.token: str | None = None
        # One signal per run: a marker that keeps matching must not re-terminate peers that are already gone.
        self._marker_signalled = False
        # A PRESENT MARKER THAT PRODUCED NO SIGNAL, counted and logged once a reason. A guard that silently does
        # nothing is how a wedge fails with no evidence twice: the poll wakes four times a second, so the count is
        # what a post-mortem reads and the log line is what a reader sees.
        self.marker_ignored = 0
        # Markers honoured DESPITE carrying another run's token: expected, because the token is process-global.
        self.marker_token_mismatch = 0
        self._marker_complained: set[str] = set()

    def _signal_peers_on_marker(self) -> None:
        """Send the signalled-capture signal to the survivors if THIS run's marker says a rank is failing.

        Called from the join loop on every poll wakeup, so it must be cheap and it must never raise: one `stat` in
        the common case (no file), and a read only when the marker exists. `process.terminate()` is SIGTERM, which
        is exactly the signal `capture_on_terminate`'s watcher waits for, so the survivors write their captures
        while the failing rank is still inside its window -- and the window, and the DFA it exists for, both
        survive.

        THE PATH IS THE IDENTITY, NOT THE TOKEN. ``self.marker`` is ``<this spawn's scratch directory>/failed``,
        and that directory is a fresh ``mkdtemp`` per ``spawn`` (removed by ``close``), so a marker at this path is
        this run's marker by construction. A token cannot add discrimination the path does not already give, and it
        can REJECT a marker that is genuinely ours: ``RESIN_RUN_TOKEN`` is process-global, so a second ``spawn`` in
        the launcher overwrites it, and a marker stamped with an earlier spawn's token would then be ignored with
        the marker present, the poll running, nothing signalled and no error -- a false negative that can only
        hide a real failure. The token stays in the file and a difference is REPORTED, not acted on.

        EVERY OTHER WAY OUT OF THIS METHOD SAYS SO. A guard that silently does nothing is how a wedge fails with
        no evidence twice; the unreadable marker and the marker with no rank line are counted and logged once each
        (the poll wakes four times a second, so once, not per wakeup).
        """
        if self._marker_signalled or self.marker is None:
            return
        try:
            text = self.marker.read_text(encoding="utf-8")
        except FileNotFoundError:
            return  # the common case: no marker, and `stat` said so
        except OSError as error:
            self._marker_complaint(
                "unreadable",
                f"a failure marker exists at {self.marker} and cannot be read ({error}): the peers of a "
                f"failing rank are NOT being signalled, and their captures will be lost",
            )
            return
        if self.token is not None and f"token={self.token}" not in text:
            # EVIDENCE, NOT A GATE: this is the case the old guard refused, and refusing it loses the capture.
            # It is counted apart from `marker_ignored` because the marker IS honoured -- an ignore count that
            # also moved here would make the count unable to say whether anything was signalled.
            self.marker_token_mismatch += 1
            if "token" not in self._marker_complained:
                self._marker_complained.add("token")
                logger.warning(
                    "resin.process: the failure marker at %s carries another run's token (this context's is "
                    "%r); honouring it anyway, because the path is the identity and the token is process-global "
                    "-- a second spawn overwrites it, so a mismatch is expected and is not evidence that this "
                    "marker is not ours",
                    self.marker,
                    self.token,
                )
        failing = -1
        for line in text.splitlines():
            if line.startswith("rank="):
                try:
                    failing = int(line[5:])
                except ValueError:
                    self._marker_complaint(
                        "rank",
                        f"the failure marker at {self.marker} has an unreadable rank line {line!r}: the "
                        f"peers of a failing rank are NOT being signalled",
                    )
                    return
        self._marker_signalled = True
        for rank, process in enumerate(self.processes):
            if rank == failing or not process.is_alive():
                continue
            # Its exit code is a consequence of this signal, not a cause: `_failed` must not report it.
            self._terminated.add(rank)
            process.terminate()

    def _marker_complaint(self, reason: str, message: str) -> None:
        """Count and log one way a present marker did not produce a signal -- once a reason, not once a wakeup."""
        self.marker_ignored += 1
        if reason in self._marker_complained:
            return
        self._marker_complained.add(reason)
        logger.warning("resin.process: %s", message)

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
            # THE POLL IS A CAP ON THIS WAIT'S TIMEOUT, NOT A SLEEP ADDED TO IT. `wait` returns the moment a worker
            # exits, so a healthy group's join latency is unchanged -- the interval only bounds how long a marker
            # written by a rank that has NOT exited goes unnoticed. `wait(..., timeout=None)` blocks forever, which
            # is why the cap is needed at all when the caller gave no timeout.
            poll = MARKER_POLL_SECONDS if self.marker is not None else None
            if poll is not None:
                remaining = poll if remaining is None else min(remaining, poll)
            ready = wait(sentinels, timeout=remaining)
            if poll is not None:
                # Cheap and non-blocking: one stat when there is no marker, a read when there is.
                self._signal_peers_on_marker()
            if not ready:
                # Either the caller's timeout expired or a poll wakeup. Only the first returns false.
                if deadline is not None and time.monotonic() >= deadline:
                    return False
                if poll is None:
                    return False
                continue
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
    # THE FAILURE MARKER AND THE RUN TOKEN, IN THE CHILDREN'S ENVIRONMENT. `spawn` re-execs and inherits the
    # parent's environment, so this is the one channel that needs no change to `fn`'s signature. The path lives in
    # the group's own scratch directory, which is unique per spawn and removed on close, so a marker cannot outlive
    # its run; the token makes the comparison exact anyway.
    context.marker = context._directory / "failed"
    context.token = _run_token()
    os.environ[MARKER_ENV] = str(context.marker)
    os.environ[TOKEN_ENV] = context.token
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


__all__ = [
    "ProcessContext",
    "ProcessError",
    "SIGNALLED_CAPTURE_REASON",
    "capture_on_terminate",
    "die_with_parent",
    "spawn",
]
