"""The bounded event wait's decision, and the runtime identity that keys it: hardware-free.

A separate module from test_synapse.py on purpose: that one skips the whole module without the
Synapse SDK and tpc-clang, which a CI runner does not have, and these two need neither -- only a
C++ compiler and the sources. Living there, they would be skipped everywhere that matters while
the job stayed green.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[1] / "resin_models_gaudi" / "synapse" / "native"


def test_bounded_event_wait(tmp_path):
    """The bounded event wait's decision, on a fake clock: no device, no Synapse.

    A host blocked in ``synEventSynchronize`` has no bound, so a wedged device cost the whole blind
    window before the container's restart policy noticed. The wait now polls to a hard deadline and
    names the recipe and the program run on expiry; this pins the decision the runtime drives.
    The test discriminates: an off-by-one in the deadline fails it (checked by mutation)."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"{cxx} is required to build the wait test")
    # Built from the sources directly, not through `resin_models_gaudi.synapse.build`: that
    # imports resin's Rust extension, and this needs only wait.h and wait_test.cpp.
    binary = tmp_path / "wait_test"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", f"-I{NATIVE}", str(NATIVE / "wait_test.cpp"), "-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "wait_test: ok"


def test_step_ring(tmp_path):
    """The step ring: the last steps' collective counts kept in memory (no log) and formatted on
    demand -- by the bounded wait's failure path and by the diagnostic accessor. On a fake
    clock, with a second writer thread: the no-lock scheme never publishes a torn entry, the
    ring wraps keeping the last SIZE, and the tail is oldest-first within the buffer. The test
    discriminates: a window off by one and a buffer overrun both fail it (checked by mutation)."""
    import subprocess

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"{cxx} is required to build the step ring test")
    binary = tmp_path / "step_ring_test"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", "-pthread", f"-I{NATIVE}", str(NATIVE / "step_ring_test.cpp"), "-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "step_ring_test: ok"


def test_runtime_identity_covers_the_runtime_headers():
    """Every header the runtime includes must key the runtime's cache identity, or an edit to it
    is served stale from the artifact cache."""
    build = (NATIVE.parent / "build.py").read_text()
    identity = re.search(r"RUNTIME_IDENTITY = \((.*?)\)", build, re.S).group(1)
    includes = re.findall(r'^#include "([^"]+)"', (NATIVE / "runtime.cpp").read_text(), re.M)
    local = [name for name in includes if (NATIVE / name).exists()]
    assert local, includes
    for name in local:
        assert f'"{name}"' in identity, f"{name} is included by runtime.cpp but not in RUNTIME_IDENTITY"


SYNAPSE_TYPES = Path("/usr/include/habanalabs/synapse_common_types.h")


def test_the_busy_status_is_the_sdks_not_a_literal():
    """`wait.h::poll` takes the platform's busy status as a parameter, and runtime.cpp passes
    `synBusy`. The first version compared against a literal 1 believing that was busy; it is 22,
    so every in-flight event read as a failure and a healthy 20,939-token prefill died on its
    first chunk boundary. Three things are pinned here:

    - wait.h contains no numeric busy literal (the value can only come from the SDK);
    - runtime.cpp passes `synBusy` (not a number);
    - the C++ test's pinned fallback equals the header's value, so a test built without the SDK
      still uses the real status.
    """
    wait_h = (NATIVE / "wait.h").read_text()
    assert "status != busy" in wait_h, "poll must compare against the busy parameter"
    for line in wait_h.splitlines():
        code = line.split("//")[0]
        # no `status != <number>` / `status == <number>` other than the named constants
        for op in ("!=", "=="):
            if f"status {op}" in code:
                rhs = code.split(f"status {op}", 1)[1].strip().split()[0].rstrip(");,")
                assert rhs in ("SUCCESS", "busy"), (op, rhs, line)
    runtime = (NATIVE / "runtime.cpp").read_text()
    assert "wait::poll(int(s), int(synBusy), " in runtime, "runtime.cpp must pass synBusy"

    pinned = re.search(r"static constexpr int kBusy = (\d+);", (NATIVE / "wait_test.cpp").read_text())
    assert pinned, "the C++ test must pin a fallback busy status"
    if SYNAPSE_TYPES.exists():
        declared = re.search(r"synBusy\s*=\s*(\d+)", SYNAPSE_TYPES.read_text())
        assert declared, "synBusy is not in the SDK header"
        assert pinned.group(1) == declared.group(1), (
            f"the C++ test's pinned busy status ({pinned.group(1)}) is not the SDK's "
            f"({declared.group(1)})"
        )
        assert int(declared.group(1)) not in (0, 1), "busy is neither success nor 1"


def test_decision_headers_need_no_synapse():
    """The decision headers must stay free of Synapse, or the tests above cannot be built
    without the SDK and the module's premise is gone."""
    for name in ("wait.h", "step_ring.h"):
        for include in (NATIVE / name).read_text().splitlines():
            if include.startswith("#include"):
                assert include.startswith("#include <"), (name, include)  # standard library only
                assert "syn" not in include.lower(), (name, include)
