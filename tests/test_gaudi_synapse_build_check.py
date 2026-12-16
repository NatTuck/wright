"""The Synapse build check inside `open_device`: it must EXECUTE on the host, with no card.

**Why it exists.** `da20529` changed this check from one accepted build to a tuple and added
`TESTED_SYNAPSE_BUILDS` to `build.py` — but `runtime.py` uses that name and kept importing the old
`TESTED_SYNAPSE`, so the guard raised `NameError: name 'TESTED_SYNAPSE_BUILDS' is not defined` on EVERY
boot, all four ranks, before any device work. Nothing caught it: `synapse.runtime` imports fine on the
host (the name is only touched when `open_device` runs), and no host test calls `open_device` because it
needs a card.

So this file exercises the check's own body with the device acquisition stubbed. It is deliberately not a
test of the *policy* (which builds are accepted — that is `build.py`'s constant, and pinning a copy of it
here would just be a second place to update); it is a test that the check RUNS and says the right thing,
which is the property the NameError broke.

WHAT IS NOT COVERED: anything past the check (`rg_init`, the retry loop, `Device`). Those need a card and
a boot proves them; the seam this file guards is the one that failed on the host.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pytest

import resin_models_gaudi.synapse.runtime as runtime
from resin_models_gaudi.synapse.build import TESTED_SYNAPSE_BUILDS
from resin_models_gaudi.synapse.cards import Card

CARDS = [Card(accel=10, module=5, pci="0000:8a:00.0", operational=True)]


@dataclass
class _Lib:
    def rg_init(self, candidate: int) -> int:
        return candidate

    def rg_last_error(self) -> bytes:
        return b"none"


@dataclass
class _Libraries:
    """Only the two attributes `open_device` reads before it loads the runtime."""

    kernels: str = "/nonexistent/kernels"
    runtime: str = "/nonexistent/runtime"


@dataclass
class _StubDevice:
    """`open_device` registers the device's `close` and returns it; there is no real device here."""

    card: int
    libraries: object

    def close(self) -> None:
        pass


@pytest.fixture
def reset_device(monkeypatch):
    """Every call must reach the guard: `open_device` caches its device in the module global `_DEVICE` and
    returns it early on a second call, which would skip the check entirely (and make the
    "no warning" assertion pass for the wrong reason)."""

    def call(card: int = 10):
        monkeypatch.setattr(runtime, "_DEVICE", None)
        return runtime.open_device(card)

    return call


@pytest.fixture
def no_device(monkeypatch):
    """Stub everything past the guard, so the guard's own body is what runs."""
    monkeypatch.setattr(runtime, "build_native", lambda *a, **k: _Libraries())
    monkeypatch.setattr(runtime, "visible_cards", lambda: list(CARDS))
    monkeypatch.setattr(runtime, "_load", lambda path: _Lib())
    monkeypatch.setattr(runtime, "Device", lambda lib, chosen, libraries: _StubDevice(chosen, libraries))
    monkeypatch.setattr(runtime.atexit, "register", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "skipped_launch_validations", lambda: 0)


def test_the_version_check_runs_and_accepts_a_tested_build(reset_device, no_device, monkeypatch, caplog):
    """A tested build passes the check with no warning -- and the check is REACHED (the NameError case)."""
    monkeypatch.setattr(runtime, "synapse_build", lambda: f"habanalabs-graph-{TESTED_SYNAPSE_BUILDS[0]}-1")
    with caplog.at_level(logging.WARNING):
        reset_device()
    assert not [r for r in caplog.records if "tested Synapse" in r.getMessage()], caplog.text


def test_the_version_check_warns_on_an_untested_build(reset_device, no_device, monkeypatch, caplog):
    """An untested build warns, and the warning NAMES every accepted build.

    The message is built from the same tuple, so a name that cannot be read is a NameError here rather than
    a silent pass at a boot.
    """
    monkeypatch.setattr(runtime, "synapse_build", lambda: "habanalabs-graph-9.9.9-1")
    with caplog.at_level(logging.WARNING):
        reset_device()
    messages = [r.getMessage() for r in caplog.records if "tested Synapse" in r.getMessage()]
    assert messages, caplog.text
    for build in TESTED_SYNAPSE_BUILDS:
        assert build in messages[0], (build, messages[0])


def test_the_check_reads_the_builds_from_build_py():
    """The tuple `runtime` uses is `build.py`'s, not a copy: one place to add a validated driver."""
    assert runtime.TESTED_SYNAPSE_BUILDS is TESTED_SYNAPSE_BUILDS
