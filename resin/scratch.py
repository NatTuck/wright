"""Scratch directories for artifacts built while a process runs.

The system temporary directory is not a stable lifetime guarantee: a host or sandbox may remove
entries under ``/tmp`` while a long-lived server is still running.  Builds stage finished artifacts
there before publishing them into a durable cache, and worker failure reports live there too, so a
removal used to turn into a bare ``FileNotFoundError`` and lose the cause of a rank failure.

This module resolves one scratch root per call site from ordered writable locations.  An explicit
``RESIN_SCRATCH_DIR`` or ``TMPDIR`` wins; otherwise user-owned state/cache and the configured Resin
cache directory are tried before the system temporary directory.  A configured directory that does
not exist is created.  A root removed or made unwritable during the process's lifetime is skipped for
the next candidate, or recreated on the next use when it is still writable.  Individual temporary
directories remain unique and private.  Stale entries from a killed process are swept after a day.
"""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

_STALE_AFTER_SECONDS = 24 * 60 * 60
_SWEEP_INTERVAL_SECONDS = 60 * 60
_SCRATCH_PREFIXES = (
    "resin-gaudi-build-",
    "resin-gaudi-skip-validation-",
    "resin-gaudi-pack-",
    "resin-gaudi-recipe-",
    "resin-synapse-trace-",
)
# Build staging is short-lived: while a build is live its top-level directory's mtime is refreshed
# at least once per day, so a 24h age means the builder is gone. Do not add long-lived prefixes here.
# These directories live for the lifetime of a server (report files, progress boards, sockets).
# They are intentionally never swept: an age check cannot distinguish a live one from an abandoned
# one, and deleting a live rank's report or socket recreates the failure this module prevents.
_LIVE_PREFIXES = (
    "resin-process-",
    "wright-inference-",
    "wright-progress-",
    "wright-step-",
    "wright-replicas-",
    "wright-ranks-",
)
_last_sweep: dict[Path, float] = {}


def _ensure_directory(directory: Path) -> Path:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not os.access(directory, os.W_OK | os.X_OK):
        raise PermissionError(
            errno.EACCES, "scratch directory is not writable", str(directory)
        )
    return directory


def _candidate_roots() -> Iterator[Path]:
    """Ordered writable locations, most explicit and durable first."""

    explicit = os.environ.get("RESIN_SCRATCH_DIR")
    if explicit:
        yield Path(explicit).expanduser()

    temporary = os.environ.get("TMPDIR")
    if temporary:
        yield Path(temporary).expanduser()

    state = os.environ.get("XDG_STATE_HOME")
    if state:
        yield Path(state).expanduser() / "resin" / "scratch"
    cache = os.environ.get("XDG_CACHE_HOME")
    if cache:
        yield Path(cache).expanduser() / "resin" / "scratch"

    home = Path.home()
    yield home / ".local" / "state" / "resin" / "scratch"
    yield home / ".cache" / "resin" / "scratch"

    resin_cache = os.environ.get("RESIN_GAUDI_CACHE")
    if resin_cache:
        yield Path(resin_cache).expanduser() / "scratch"

    yield Path(tempfile.gettempdir()).expanduser()


def _sweep_stale(directory: Path, *, now: float | None = None) -> None:
    """Remove old entries this module owns, ignoring anything else in the directory."""

    current = time.time() if now is None else now
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name.startswith(_LIVE_PREFIXES):
            continue
        if not entry.name.startswith(_SCRATCH_PREFIXES):
            continue
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
            age = current - entry.stat().st_mtime
        except OSError:
            continue
        if age > _STALE_AFTER_SECONDS:
            shutil.rmtree(entry, ignore_errors=True)


def _maybe_sweep(directory: Path) -> None:
    current = time.monotonic()
    if current - _last_sweep.get(directory, 0.0) < _SWEEP_INTERVAL_SECONDS:
        return
    _last_sweep[directory] = current
    _sweep_stale(directory)


def _select_root(candidate: Path) -> Path:
    selected = _ensure_directory(candidate)
    _maybe_sweep(selected)
    return selected


def root() -> Path:
    """The first writable directory scratch entries are created under.

    ``RESIN_SCRATCH_DIR`` and ``TMPDIR`` are honoured first; a missing configured directory is
    created rather than skipped.  A directory that exists but is not writable is skipped.
    """

    errors: list[OSError | RuntimeError] = []
    try:
        for candidate in _candidate_roots():
            try:
                return _select_root(candidate)
            except OSError as error:
                errors.append(error)
    except (OSError, RuntimeError) as error:
        errors.append(error)
    if not errors:
        raise RuntimeError("no writable scratch directory")
    raise RuntimeError(f"no writable scratch directory: {errors}") from errors[-1]


def _make_temporary(prefix: str, directory: Path) -> Path:
    """``mkdtemp`` under ``directory``, recreating it once if it vanished."""

    for attempt in range(2):
        try:
            return Path(tempfile.mkdtemp(prefix=prefix, dir=directory))
        except FileNotFoundError:
            if attempt:
                raise
            _ensure_directory(directory)
    else:
        raise AssertionError("unreachable")


def mkdtemp(prefix: str, *, directory: Path | None = None) -> Path:
    """A private directory under a writable scratch root; the caller removes it.

    ``directory`` names one candidate explicitly (used by socket setup).  Otherwise every candidate
    is tried in order, so a root that became unwritable after selection does not fail the caller.
    """

    if directory is not None:
        return _make_temporary(prefix, _select_root(directory))

    errors: list[OSError | RuntimeError] = []
    try:
        for candidate in _candidate_roots():
            try:
                selected = _select_root(candidate)
                return _make_temporary(prefix, selected)
            except OSError as error:
                errors.append(error)
    except (OSError, RuntimeError) as error:
        errors.append(error)
    if not errors:
        raise RuntimeError("no writable scratch directory")
    raise RuntimeError(f"no writable scratch directory: {errors}") from errors[-1]


@contextmanager
def temporary_directory(prefix: str) -> Generator[Path, None, None]:
    """A private directory under a writable scratch root, removed on exit."""

    directory = mkdtemp(prefix)
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


__all__ = ["mkdtemp", "root", "temporary_directory"]
