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


def test_runtime_identity_covers_wait_h():
    """A header the runtime includes must key the runtime's cache identity, or an edit to it is
    served stale from the artifact cache."""
    # Parsed from the source rather than imported: build.py pulls in resin's Rust extension.
    build = (NATIVE.parent / "build.py").read_text()
    identity = re.search(r"RUNTIME_IDENTITY = \((.*?)\)", build, re.S).group(1)
    assert '"graph.h"' in identity and '"wait.h"' in identity
    assert "*RUNTIME_SOURCES" in identity  # runtime.cpp and graph.cpp, by name in build.py
    assert (NATIVE / "wait.h").exists()


def test_wait_h_needs_no_synapse():
    """The decision header must stay free of Synapse, or the test above cannot build it without
    the SDK and the module's premise is gone."""
    wait_h = (NATIVE / "wait.h").read_text()
    for include in wait_h.splitlines():
        if include.startswith("#include"):
            assert "syn" not in include.lower(), include
    assert "#include <cstdio>" in wait_h  # and only the standard library
