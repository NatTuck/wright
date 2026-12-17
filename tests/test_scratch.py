"""Scratch roots survive a system temporary directory that is removed or unsuitable."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from resin import scratch


def test_default_root_is_user_state_not_the_system_temporary_directory(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    root = scratch.root()

    assert root == tmp_path / "state" / "resin" / "scratch"
    assert root.is_dir()


def test_an_explicit_temporary_directory_is_honoured(monkeypatch, tmp_path: Path) -> None:
    configured = tmp_path / "configured"
    monkeypatch.setenv("TMPDIR", str(configured))

    assert scratch.root() == configured


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
def test_a_read_only_existing_temporary_directory_falls_through(
    monkeypatch, tmp_path: Path
) -> None:
    """mkdir(exist_ok=True) succeeds on a read-only directory; writability must be probed."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o500)
    state = tmp_path / "state"
    monkeypatch.setenv("TMPDIR", str(blocked))
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    try:
        assert scratch.root() == state / "resin" / "scratch"
    finally:
        blocked.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permission bits")
def test_mkdtemp_walks_to_another_candidate_when_the_first_is_unwritable(
    monkeypatch, tmp_path: Path
) -> None:
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o500)
    state = tmp_path / "state"
    monkeypatch.setenv("TMPDIR", str(blocked))
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    try:
        directory = scratch.mkdtemp(prefix="private-")
        try:
            assert directory.parent == state / "resin" / "scratch"
        finally:
            shutil.rmtree(directory)
    finally:
        blocked.chmod(0o700)


def test_a_removed_root_is_recreated(monkeypatch, tmp_path: Path) -> None:
    configured = tmp_path / "vanishing"
    monkeypatch.setenv("TMPDIR", str(configured))
    assert scratch.root() == configured
    shutil.rmtree(configured)

    with scratch.temporary_directory(prefix="work-") as directory:
        assert directory.parent == configured
        assert directory.is_dir()
        (directory / "artifact").write_bytes(b"built")

    assert configured.is_dir()
    assert not directory.exists()


def test_make_temporary_recreates_a_root_that_vanishes_after_selection(
    monkeypatch, tmp_path: Path
) -> None:
    configured = tmp_path / "vanishing"
    configured.mkdir()
    calls = 0
    real_mkdtemp = tempfile.mkdtemp

    def flaky_mkdtemp(*, prefix: str, dir: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            shutil.rmtree(configured)
            raise FileNotFoundError("scratch root vanished")
        return real_mkdtemp(prefix=prefix, dir=dir)

    monkeypatch.setattr(scratch.tempfile, "mkdtemp", flaky_mkdtemp)
    directory = scratch._make_temporary("work-", configured)
    try:
        assert calls == 2
        assert directory.parent == configured
    finally:
        shutil.rmtree(directory)


def test_an_unwritable_default_falls_back_to_the_system_temporary_directory(
    monkeypatch, tmp_path: Path
) -> None:
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied")
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(blocked))
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    monkeypatch.setenv("HOME", str(blocked))
    monkeypatch.setattr(tempfile, "tempdir", str(fallback))

    assert scratch.root() == fallback


def test_an_explicit_temporary_directory_is_used_for_mkdtemp(
    monkeypatch, tmp_path: Path
) -> None:
    configured = tmp_path / "configured"
    monkeypatch.setenv("TMPDIR", str(configured))

    directory = scratch.mkdtemp(prefix="private-")
    try:
        assert directory.parent == configured
        assert os.stat(directory).st_mode & 0o777 == 0o700
    finally:
        shutil.rmtree(directory)


def test_the_sweep_removes_only_old_build_staging_and_never_live_entries(
    tmp_path: Path,
) -> None:
    root = tmp_path / "scratch"
    root.mkdir()
    stale = root / "resin-gaudi-recipe-stale"
    fresh = root / "resin-gaudi-recipe-fresh"
    live = [
        root / "resin-process-live",
        root / "wright-inference-live",
        root / "wright-progress-live",
        root / "wright-step-live",
        root / "wright-replicas-live",
        root / "wright-ranks-live",
    ]
    unrelated = root / "someone-elses-file"
    for entry in (stale, fresh, *live, unrelated):
        entry.mkdir()
    old = time.time() - 25 * 60 * 60
    for entry in (stale, *live):
        os.utime(entry, (old, old))

    scratch._sweep_stale(root)

    assert not stale.exists()
    assert fresh.exists()
    assert all(entry.exists() for entry in live)
    assert unrelated.exists()
