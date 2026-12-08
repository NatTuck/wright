"""Scratch directories for artifacts built while a process runs.

The system temporary directory is not a stable lifetime guarantee: a host or sandbox may remove
entries under ``/tmp`` while a long-lived server is still running.  Builds stage finished artifacts
there before publishing them into a durable cache, and worker failure reports live there too, so a
removal used to turn into a bare ``FileNotFoundError`` and lose the cause of a rank failure.

This module resolves one scratch root per call site from ordered writable locations.  An explicit
``TMPDIR`` or ``RESIN_SCRATCH_DIR`` wins; otherwise user-owned state/cache and the configured Resin
cache directory are tried before the system temporary directory.  A root removed during the
process's lifetime is recreated on the next use; individual temporary directories remain unique and
private.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _ensure_directory(directory: Path) -> Path:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory


def _candidate_roots() -> Iterator[Path]:
    """Ordered writable locations, most durable and user-specific first."""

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


def root() -> Path:
    """The directory scratch entries are created under.

    An explicit ``TMPDIR`` or ``RESIN_SCRATCH_DIR`` is honoured first.  Otherwise the root is
    user-owned state or cache, or the configured Resin cache directory; the system temporary
    directory is only a last resort.  Each candidate is created on demand, so a host that makes
    one location read-only does not force builds back onto ``/tmp``.
    """

    seen: set[Path] = set()
    first_error: OSError | None = None
    for candidate in _candidate_roots():
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            return _ensure_directory(candidate)
        except OSError as error:
            if first_error is None:
                first_error = error
    fallback = Path(tempfile.gettempdir()).expanduser()
    if fallback in seen:
        assert first_error is not None
        raise first_error
    return _ensure_directory(fallback)


def _make_temporary(prefix: str, directory: Path) -> Path:
    """``mkdtemp`` under ``directory``, recreating a root that was removed since ``root()``."""

    try:
        return Path(tempfile.mkdtemp(prefix=prefix, dir=directory))
    except FileNotFoundError:
        _ensure_directory(directory)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=directory))


def mkdtemp(prefix: str) -> Path:
    """A private directory under :func:`root`; the caller removes it."""

    directory = root()
    return _make_temporary(prefix, directory)


@contextmanager
def temporary_directory(prefix: str) -> Iterator[Path]:
    """A private directory under :func:`root`, removed on exit."""

    directory = mkdtemp(prefix)
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


__all__ = ["mkdtemp", "root", "temporary_directory"]
