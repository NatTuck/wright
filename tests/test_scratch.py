"""Scratch roots survive a system temporary directory that is removed or unsuitable."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from resin import scratch


@pytest.fixture(autouse=True)
def _clear_scratch_environment(monkeypatch):
    for name in (
        "RESIN_SCRATCH_DIR",
        "TMPDIR",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "RESIN_GAUDI_CACHE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)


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


def test_the_sweep_removes_only_old_entries_with_owned_prefixes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "scratch"
    root.mkdir()
    stale = root / "resin-gaudi-recipe-stale"
    fresh = root / "resin-gaudi-recipe-fresh"
    unrelated = root / "someone-elses-file"
    for entry in (stale, fresh, unrelated):
        entry.mkdir()
    old = time.time() - 25 * 60 * 60
    os.utime(stale, (old, old))

    scratch._sweep_stale(root)

    assert not stale.exists()
    assert fresh.exists()
    assert unrelated.exists()


def test_recipe_compile_stages_under_the_scratch_helper(monkeypatch, tmp_path: Path):
    """A revert to tempfile.TemporaryDirectory in graph.compile must fail this gate."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from typing import Any, cast

    from resin_models_gaudi.synapse import graph as graph_module

    staged: list[Path] = []

    @contextmanager
    def fake_temporary_directory(prefix: str):
        directory = tmp_path / "recipe-scratch"
        directory.mkdir()
        staged.append(directory)
        try:
            yield directory
        finally:
            shutil.rmtree(directory)

    class Lib:
        @staticmethod
        def rg_recipe_load(_handle: int, _path: bytes) -> int:
            return 0

        @staticmethod
        def rg_recipe_name(_handle: int, _name: bytes) -> int:
            return 0

    class Device:
        lib = Lib()

        @staticmethod
        def check(status: int, _message: str) -> int:
            return status

    class Store:
        @staticmethod
        def load_or_build_from(
            _artifact: Path, *, source: Path, identity: str, load, build
        ) -> int:
            assert identity == "graph-identity"
            assert source.parent == tmp_path / "recipe-scratch"
            return 1

    monkeypatch.setattr(
        graph_module, "temporary_directory", fake_temporary_directory
    )
    cache = graph_module.RecipeCache.__new__(graph_module.RecipeCache)
    cache.device = cast(Any, Device())
    cache.store = cast(Any, Store())
    graph = cast(
        Any,
        SimpleNamespace(
            name="test",
            identity=lambda: "graph-identity",
            handle=0,
            tensors={},
        ),
    )
    handle = cache.compile(graph)

    assert handle.handle == 1
    assert staged == [tmp_path / "recipe-scratch"]
