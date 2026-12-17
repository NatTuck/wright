"""Recipe compilation stages through the resilient scratch helper, not system temp."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from resin_models_gaudi.synapse import graph as graph_module


def test_recipe_compile_stages_under_the_scratch_helper(
    monkeypatch, tmp_path: Path
) -> None:
    """A revert to tempfile.TemporaryDirectory in graph.compile must fail this gate."""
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
