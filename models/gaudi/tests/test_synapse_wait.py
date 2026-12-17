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


def test_the_collective_site_ring(tmp_path):
    """THE SITE THE DEADLINE LINE NAMES IS THE ONE AT THE LAST COLLECTIVE, not the section named most recently.
    `rg_ccl_site` used to be one process-global buffer that every program overwrote, and the sampler's io program
    names its own section AFTER the step's collectives are issued -- so a deadline read the wrong place. A DFA
    read of a real stall showed it: our line said `out: all_gather` when the last collective issued was the head's
    logits all-gather. `ccl_site.h` records the site at each arrival instead. The test discriminates: with the
    publish moved back into `name()` (the old behaviour) the first check fails."""
    import subprocess

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"{cxx} is required to build the collective site test")
    binary = tmp_path / "ccl_site_test"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", f"-I{NATIVE}", str(NATIVE / "ccl_site_test.cpp"), "-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ccl_site_test: ok"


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


def test_diag_capture(tmp_path):
    """The stall capture: what the process knows at a deadline, written to disk BEFORE the failure
    is published. No device, no Synapse, a temp directory.

    The 23:47 hang on this branch fired the bounded wait, failed the request, and the process
    exited before Synapse's own TDR could write a DFA: the one hang on the new code has no
    device-state capture. The ordering assertion is the point -- the publish callback runs inside
    `diag::on_deadline` and reads the file back, so a capture that happens after publication (or
    not at all) fails."""
    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        pytest.skip(f"{cxx} is required to build the diag test")
    binary = tmp_path / "diag_test"
    subprocess.run(
        [cxx, "-std=c++17", "-Wall", f"-I{NATIVE}", str(NATIVE / "diag_test.cpp"), "-o", str(binary)],
        check=True,
    )
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "diag_test: ok"


def test_the_capture_is_written_before_the_failure_is_published():
    """The structural half of the ordering: the deadline message is built INSIDE the publish
    callback that `diag::on_deadline` runs after the file is on disk, and every failing path of a
    bounded wait goes through it. A message built before the write would be the bug again."""
    runtime = (NATIVE / "runtime.cpp").read_text()
    assert runtime.count("wait::expire_message(") == 1, "one place builds the deadline message"
    capture = runtime.index("static int capture_then_fail")
    assert runtime.index("wait::expire_message(") > capture, (
        "the deadline message must be built in capture_then_fail's publish callback, after the "
        "capture file is written"
    )
    assert "diag::on_deadline" in runtime[capture : runtime.index("// Poll the slot to the hard deadline")]
    # Both ways a wait can fail capture first: a deadline, and a query that fails outright. There is ONE
    # bounded wait now -- the step event's (event_wait_bounded): the collective gate and its own bounded wait
    # went with the gate, so two capture sites, and the step wait's is the only deadline message.
    assert runtime.count("return capture_then_fail(") == 2, (
        "the step wait captures before failing, on a deadline and on a failed query"
    )
    assert "collective_wait_bounded" not in runtime, "the collective gate's wait is back"
    # And the file is the pointer the error line carries.
    assert r'snprintf(g_err + used, sizeof(g_err) - used, "\n  diag: %s"' in runtime


def test_the_step_wait_names_the_last_collective():
    """The gate named the collective per layer; it is gone (13.6 ms of a 19.9 ms bs1 decode step, 81 x ~168 us,
    with `ccl_kernel` 0.0 at every gate: the host arriving after the device was already done). The step's end
    event is now the ONLY wait on a collective, so the line it prints on a deadline has to say which collective
    this rank last issued: `expire_message` takes the kind and runtime.cpp passes `rg_ccl_last_kind()`, set by
    each of the four collectives beside its count. The message itself is pinned in wait_test.cpp."""
    runtime = (NATIVE / "runtime.cpp").read_text()
    assert "rg_ccl_gate" not in runtime, "the gate's entry point is still in the runtime"
    assert "collective_wait_bounded" not in runtime, "the gate's wait is still in the runtime"
    assert "RG_API const char* rg_ccl_last_kind()" in runtime, "no accessor for the last collective's kind"
    for entry, kind in (
        ("RG_API int rg_ccl_allreduce(", "all_reduce"),
        ("RG_API int rg_ccl_allgather(", "all_gather"),
        ("RG_API int rg_ccl_reduce_scatter(", "reduce_scatter"),
        ("RG_API int rg_ccl_broadcast(", "broadcast"),
    ):
        body = runtime[runtime.index(entry) :]
        body = body[: body.index("\n}")]
        assert "g_ccl_count.fetch_add(1" in body, entry
        assert f'g_last_ccl_kind.store("{kind}"' in body, (entry, kind)
        # BESIDE the count, after the call succeeded: a collective that failed was never issued
        assert body.index("g_ccl_count.fetch_add(1") < body.index("g_last_ccl_kind.store"), entry
    wait = runtime[runtime.index("static int event_wait_bounded(") :]
    body = wait[: wait.index("RG_API int rg_event_wait(", 0)]
    expire = body[body.index("wait::expire_message(") :]
    expire = expire[: expire.index(");")]
    assert "rg_ccl_last_kind()" in expire, "the step wait does not name the last collective on a deadline"
    # AND THE STEP WAIT KEEPS ITS OWN DFA WINDOW. The gate's window defaulted to 0 (publish at the deadline,
    # no 600 s block); the step wait must keep RESIN_DFA_WAIT_S (720 s), or the TDR's dump is lost -- the worst
    # possible trade, since the dump is the only evidence that separates a lost completion from a wedged op.
    assert 'dfa_cap_ns(), "RESIN_DFA_WAIT_S"' in body
    assert "collective_dfa_cap_ns" not in runtime, "the gate's 0-second window is still reachable"


def test_the_dfa_window_outlasts_the_no_progress_tdr():
    """The DFA is written by SCAL's 600 s no-progress TDR, not by the 30 s per-ENGINE timeout, and a
    hold shorter than the TDR exits before the dump exists -- the same evidence loss it is there to
    prevent. Measured (notes/long-context/dfa-analysis.md): stall -> TDR 13:00:56.23 -> 13:10:57.43
    (601.2 s) and 16:26:14.11 -> 16:36:14.95 (600.8 s); the DFA's own queue lines say
    `engines timeout: 30000000 us  no-progress-timeout: 600000000 us`; the dfa_logs.N.zip mtimes are
    the TDR's minute. An earlier version of this window defaulted to 90 s by misreading the 30 s
    engine timeout as the trigger, which would have exited 510 s before the dump.) The default
    lives in wait.h (DFA_CAP_DEFAULT_NS) so the fake-clock test can hold it too; runtime.cpp reads
    it through wait::dfa_cap_ns_from_env. It was 660 until 2026-12-08 22:31, when a 56 MB dfa_log
    and a 284 MB synapse log took ~100 s past the TDR and the cap left that and nothing more."""
    runtime = (NATIVE / "runtime.cpp").read_text()
    wait_h = (NATIVE / "wait.h").read_text()
    default = re.search(r"DFA_CAP_DEFAULT_NS = int64_t\((\d+)\)", wait_h)
    assert default, "the DFA window's default must be a literal in wait.h (DFA_CAP_DEFAULT_NS)"
    seconds = float(default.group(1))
    assert seconds >= 720, (
        f"RESIN_DFA_WAIT_S defaults to {seconds} s; the no-progress TDR is 600 s and a large dump "
        "took ~100 s past it: a shorter window cannot see the dump land"
    )
    assert "wait::dfa_cap_ns_from_env" in runtime, "runtime.cpp must take the cap from wait.h"
    assert "no-progress-timeout: 600000000 us" in runtime, "the measured TDR bound must be cited"
    assert "no-progress TDR" in runtime


def test_the_device_probe_degrades_without_a_device():
    """`rg_diag_probe` (the same probe the deadline runs) must say what it could not read instead
    of crashing or lying. Checked only where a runtime library has been built."""
    import ctypes
    import glob

    cache = Path(os.environ.get("RESIN_GAUDI_CACHE", str(Path.home() / ".cache/resin/gaudi")))
    built = glob.glob(str(cache / "**" / "libresin_gaudi_rt.so"), recursive=True)
    if not built:
        pytest.skip("no built libresin_gaudi_rt.so to probe")
    lib = ctypes.CDLL(max(built, key=os.path.getmtime))  # the newest build, not an older cache entry
    if not hasattr(lib, "rg_diag_probe"):
        pytest.skip("the newest built runtime predates rg_diag_probe")
    lib.rg_diag_probe.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    buf = ctypes.create_string_buffer(4096)
    n = lib.rg_diag_probe(buf, 4096)
    text = buf.value.decode()
    assert n > 0 and len(text) == n
    # No card is open in this process, so every line must be an honest failure or a read.
    assert "control device" in text or "hlml" in text
    for line in text.rstrip("\n").splitlines():
        assert line.startswith("  "), line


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


def test_the_capture_is_FILLED_from_the_runtime_not_just_FORMATTED():
    """`diag_test` proves the formatting with hand-set fields. Nothing proved that `diag_context` actually FILLS
    them, and that is the line the whole capture exists for -- a regression dropping it leaves every test green
    while the file says `?` forever. Live evidence that this is not hypothetical: all four 2026-12-13 captures say
    `kind: ?` while the step ring in the same file says `kind=enqueue`, because `ctx.kind` was never assigned.

    And the DFA window must be the WINDOW callable, not the publish one: the window blocks for up to 720 s against
    a 600 s TDR, so a window that runs before the message is published destroys the message."""
    runtime = (NATIVE / "runtime.cpp").read_text()
    # THE THREE FIELDS, from the accessors and the ring, inside diag_context
    context = runtime[runtime.index("static diag::Context diag_context(") :]
    context = context[: context.index("\n}")]
    assert "ctx.ccl_site = rg_ccl_last_site();" in context
    assert "ctx.ccl_kind = rg_ccl_last_kind();" in context
    # the wait's kind: recorded by the one place a finished step's kind arrives, read by the capture
    assert "ctx.kind = g_last_step_kind.load(" in context
    assert "g_last_step_kind.store(kind" in runtime
    # the on-demand path must not pass off another thread's thread-local as this capture's step
    assert "on_demand ? nullptr : t_wait_recipe" in context
    assert "on_demand ? -1 : t_wait_step" in context
    # AND THE WINDOW IS THE SECOND CALLABLE, WITH THE MARKER BETWEEN THEM. `capture_then_fail` passes publish then
    # window; the window opens after the publish lambda has closed, and THE MARKER IS WRITTEN BEFORE THE WINDOW --
    # the window is what keeps the failing rank from exiting, and an exiting worker used to be the only way the
    # launcher learned of a failure, so a rank in its window left its peers to be killed with nothing written.
    capture = runtime[runtime.index("static int capture_then_fail(") :]
    capture = capture[: capture.index("return -1;")]
    publish_at = capture.index("head(path, error);")
    marker_at = capture.index("write_fail_marker(")
    window_at = capture.index("dfa_window(slot, ev, cap_ns, variable);")
    assert marker_at > publish_at, "the marker is written before the message is published"
    assert window_at > marker_at, "the window opens before the marker: the group would learn too late"
    assert "}," in capture[publish_at:marker_at], "the window is not a separate callable"
    # and the on-demand capture takes NO window at all: a follower is blocked in the transport's receive, which
    # has no step event to bound. (Anchored on the DEFINITION: the forward declaration at the top of the file
    # would make this slice run through `dfa_window`'s own definition and always fail.)
    on_demand = runtime[runtime.index("RG_API int rg_diag_capture(const char* reason) {") :]
    on_demand = on_demand[: on_demand.index("return written ? 0 : -1;")]
    assert "dfa_window" not in on_demand, "the on-demand capture opens a DFA window"


def test_decision_headers_need_no_synapse():
    """The decision headers must stay free of Synapse, or the tests above cannot be built
    without the SDK and the module's premise is gone."""
    for name in ("wait.h", "step_ring.h"):
        for include in (NATIVE / name).read_text().splitlines():
            if include.startswith("#include"):
                assert include.startswith("#include <"), (name, include)  # standard library only
                assert "syn" not in include.lower(), (name, include)


def _runtime_code() -> str:
    """runtime.cpp with its string literals blanked and its comments removed.

    BOTH, and in that order, because prose mentions the calls this gate is about AND a `//` inside a string literal
    would otherwise start a comment that swallowed real code. A future `dlopen("http://...")` on the same line as a
    `synStreamSynchronize` would hide it from the gate -- no such line exists today, and this is what keeps it that
    way.
    """
    code = (NATIVE / "runtime.cpp").read_text()
    code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', code)  # blank string literals
    return re.sub(r"//[^\n]*", "", code)  # then drop line comments


def test_no_blocking_wait_on_the_serving_path_is_left_unbounded():
    """Every wait is bounded except the DFA window, whose entire job is to be unbounded.

    The eight waits that had no bound -- the H2D and D2H copies, the ring upload's slot event, rg_sync, rg_sync_all,
    grow_workspace's drain before it frees, and destroy_context's before it destroys -- had no deadline and no
    diagnostic. A rank stuck in one wrote no capture, published no message, opened no DFA window, and was killed by
    Synapse's 600 s no-progress TDR with nothing on disk. That is the mechanical reason every capture this project
    owned came from a bystander rather than from the rank that was actually stuck.

    THIS GATE IS THE POINT, because the failure mode is not a slow wait -- it is a wait that EXISTS and cannot say
    anything. A `synStreamSynchronize` added by a later change restores that silently, and no test of behaviour would
    notice: the code works, right up until the device stops.
    """
    code = _runtime_code()
    start = code.index("static void dfa_window(")
    end = code.index("\n}\n", start)
    window = code[start:end]
    outside = code[:start] + code[end:]
    # The window's blocking wait, and only the window's.
    assert "synEventSynchronize" in window, "the DFA window no longer blocks: has it been replaced?"
    assert "synEventSynchronize" not in outside, (
        "synEventSynchronize is called outside dfa_window. Every wait on the serving path goes through the block "
        "deadline (BLOCK_WAIT_EVENT / BLOCK_WAIT_STREAM, RESIN_BLOCK_WAIT_S); an unbounded one here is the defect "
        "that cost this project every stuck-rank capture it never had."
    )
    # And the full stream drain is gone ENTIRELY, not merely bounded: a drain records an event and polls it, which is
    # the wait the step path already uses and the quiet poller (`synStreamQuery` returning busy is the call the
    # reference engine suppresses logging for, because it floods).
    assert "synStreamSynchronize" not in code, (
        "a full stream synchronise is back. Every drain is 'record this point on the stream, then poll its event' "
        "(BLOCK_WAIT_STREAM), so that it has a bound, a kind, and a caller line."
    )


def test_every_copy_and_drain_goes_through_the_block_deadline():
    """Each of the eight sites names its own kind, so the expiry line says WHICH wait fired.

    A generic "a wait timed out" would leave the reader exactly where the unbounded waits left them. The kind is what
    turns the message into "a device-to-host download (chunk) at runtime.cpp:1187 ... took 5.0 s".
    """
    code = _runtime_code()

    def body(entry: str) -> str:
        start = code.index(entry)
        return code[start : code.index("\n}\n", start)]

    for entry, kind in (
        ("RG_API int rg_h2d(", "BK_H2D_SLOT"),
        ("RG_API int rg_h2d_nb(", "BK_RING_SLOT"),
        ("RG_API int rg_d2h(", "BK_D2H_CHUNK"),
        ("RG_API int rg_sync()", "BK_SYNC"),
        ("static int grow_workspace(", "BK_GROW_WS"),
        ("static void destroy_context(", "BK_DESTROY"),
    ):
        assert kind in body(entry), f"{entry} does not bound its wait with {kind}"
    # BOTH of rg_h2d's waits, and the second is the one that matters: an edit that dropped the final wait would
    # return before the last chunk's copy completed -- the whole correctness argument of replacing the drain -- and
    # every other test would stay green.
    assert "BK_H2D_DRAIN" in body("RG_API int rg_h2d("), (
        "rg_h2d no longer waits for its last chunk's copy on return; the caller's staging halves and its bytes on "
        "the device are no longer guaranteed"
    )
    sync_all = code[code.index("RG_API int rg_sync_all()") :]
    assert "BK_SYNC_ALL" in sync_all[: sync_all.index("\n}\n")]

    # THE DEADLINE IS THE BLOCK POLICY'S, not the step wait's, and it cannot be turned off.
    wait_h = (NATIVE / "wait.h").read_text()
    assert "BLOCK_DEFAULT_NS = int64_t(5) * 1'000'000'000" in wait_h
    assert "block_deadline_ns_from_env" in wait_h
    assert "RESIN_BLOCK_WAIT_S" in wait_h
    # THE OVERRIDE'S NAME, against the RAW file: `_runtime_code` blanks string literals, and both of
    # runtime.cpp's occurrences of the name ARE string literals (`getenv("RESIN_BLOCK_WAIT_S")` and a
    # diagnostic format string), so this assertion against `code` could never pass. The helper exists to
    # gate the WAIT CALLS, not the environment variable's spelling.
    raw = (NATIVE / "runtime.cpp").read_text()
    assert "RESIN_BLOCK_WAIT_S" in raw

    # NO STATE, AND NO PER-WAIT MEASUREMENT: the diagnostics must not cost anything on the path they observe.
    assert "g_block_max_ns" not in code and "g_block_count" not in code, (
        "the block policy is accumulating timing state again; the nominal figure comes from the call site's byte "
        "count and one measured rate, on the expiry path only"
    )

    # CAPTURE, THEN EXIT -- with its own tag, so it cannot truncate the step wait's capture (that collision has
    # already cost this project a boot's evidence once).
    # `_runtime_code` blanks string literals and `ctx.tag = "block"` IS a string literal assignment, so this
    # claim reads the raw file like the RESIN_BLOCK_WAIT_S assertion above.
    raw = (NATIVE / "runtime.cpp").read_text()
    assert 'ctx.tag = "block";' in raw
    # The DEFINITION, not the forward declaration at the top of the file.
    expire = code[code.index("[[noreturn]] static void block_expire(") :]
    expire = expire[: expire.index("\n}\n")]
    assert "diag::on_deadline" in expire
    assert "_exit(70)" in expire
    assert "write_fail_marker" in expire
    # No DFA window: the point of the policy is that a stuck rank reports in 5 s instead of dying silently in 600.
    assert "dfa_window" not in expire

    # THE ARRIVAL RING GOES IN THE CAPTURE. Its only writer used to be `rg_ccl_dump_arrivals`, which prints to
    # stderr -- and a worker process's stderr does not reach the driver's log, so three of four ranks' rings were
    # never seen.
    assert "ctx.arrivals" in code
    assert "ctx.arrivals" in (NATIVE / "diag.h").read_text()
