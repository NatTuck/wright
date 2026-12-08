"""Scratch roots survive a system temporary directory that is removed or unsuitable."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from resin import scratch


def test_default_root_is_user_state_not_the_system_temporary_directory(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(tempfile, "tempdir", None)

    root = scratch.root()

    assert root == tmp_path / "state" / "resin" / "scratch"
    assert root.is_dir()


def test_an_explicit_temporary_directory_is_honoured(monkeypatch, tmp_path: Path) -> None:
    configured = tmp_path / "configured"
    monkeypatch.setenv("TMPDIR", str(configured))
    monkeypatch.setattr(tempfile, "tempdir", None)

    assert scratch.root() == configured


def test_a_removed_root_is_recreated(monkeypatch, tmp_path: Path) -> None:
    configured = tmp_path / "vanishing"
    monkeypatch.setenv("TMPDIR", str(configured))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert scratch.root() == configured
    shutil.rmtree(configured)

    with scratch.temporary_directory(prefix="work-") as directory:
        assert directory.parent == configured
        assert directory.is_dir()
        (directory / "artifact").write_bytes(b"built")

    assert configured.is_dir()
    assert not directory.exists()


def test_an_unwritable_default_falls_back_to_the_system_temporary_directory(
    monkeypatch, tmp_path: Path
) -> None:
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("occupied")
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("RESIN_SCRATCH_DIR", raising=False)
    monkeypatch.delenv("RESIN_GAUDI_CACHE", raising=False)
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
    monkeypatch.setattr(tempfile, "tempdir", None)

    directory = scratch.mkdtemp(prefix="private-")
    try:
        assert directory.parent == configured
        assert os.stat(directory).st_mode & 0o777 == 0o700
    finally:
        shutil.rmtree(directory)
