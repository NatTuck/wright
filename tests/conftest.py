"""Shared test isolation for scratch-directory selection."""

from __future__ import annotations

import tempfile

import pytest


@pytest.fixture(autouse=True)
def _clear_scratch_environment(monkeypatch, request):
    """Keep scratch tests independent of the developer's exported environment.

    Scoped to the modules that exercise scratch selection and process reporting, so unrelated
    tests keep the environment the harness gives them.
    """
    if request.node.path.name not in {
        "test_scratch.py",
        "test_step_transport.py",
        "test_process.py",
    }:
        return
    for name in (
        "RESIN_SCRATCH_DIR",
        "TMPDIR",
        "XDG_STATE_HOME",
        "XDG_CACHE_HOME",
        "RESIN_GAUDI_CACHE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
