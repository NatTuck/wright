"""`RESIN_DS41_TIMINGS` must cover BOTH paths a step can take, and print something a step can be aligned to.

Why this file exists: the wrapper covered `self.forward` only and was installed BEFORE `self.enqueue` existed
(`runner.py`), so a run with `overlap` -- continuous completions, the bench's default and the server's -- printed
nothing for decode, because every decode step goes through `enqueue`. A boot was spent on that: 20 `TIMINGS` lines,
all `BatchPhase.PREFILL`, against `step_seconds` reporting five measured decode steps. A wrapper that silently
covers half the path is a defect whether or not it is ever read, so the first test pins both halves and the second
pins the print's own contract.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

from resin_models_gaudi.deepseek_v41.runner import (
    DeepSeekV41GaudiRunner as Runner,
)
from resin_models_gaudi.deepseek_v41.runner import _timed_calls


class _Executor:
    def __init__(self) -> None:
        self.timings = {
            "fill": 0,
            "submit": 0,
            "image_wait": 0,
            "output_wait": 0,
            "gate": 0,
            "announce": 0,
        }


class _Device:
    def __init__(self) -> None:
        self.wait_ns = 0
        self.gates = 0
        self.kernel_ns = 0
        self.ccl_ns = 0
        self.polls = 0
        self.sleeps = 0

    def ccl_wait(self):
        return self.wait_ns, self.gates

    def ccl_split(self):
        return self.kernel_ns, self.ccl_ns, self.polls, self.sleeps


class _Runner:
    def __init__(self) -> None:
        self.executor = _Executor()


def test_the_wrapper_prints_the_phases_the_path_and_an_alignable_index(capsys):
    """One line a call: the executor's host phases as deltas, `wall`, `phase`, `via` (which path answered) and a
    monotonic `call` index. `via` and `call` are what the first version lacked: without them a decode print could
    not be matched to a `step_seconds` entry, and there was nothing to say which path it came from."""
    runner = _Runner()
    plan = SimpleNamespace(phase="DECODE")
    seen = []

    def enqueue(p, *args, **kwargs):
        runner.executor.timings["fill"] += 2_000_000  # 2 ms of host fill
        seen.append((p, args, kwargs))
        return "out"

    wrapped = _timed_calls(runner, enqueue, "enqueue")
    assert wrapped(plan, 1, key="v") == "out", "the wrapped call's value must pass through untouched"
    assert seen == [(plan, (1,), {"key": "v"})], "the arguments must reach the wrapped call unchanged"
    out = capsys.readouterr().out
    assert "TIMINGS" in out
    assert "'via': 'enqueue'" in out and "'phase': 'DECODE'" in out
    assert "'fill': 2.0" in out and "'wall':" in out
    assert "'call': 1" in out
    # the two paths share one counter, so the index orders forward and enqueue calls together
    forward = _timed_calls(runner, lambda p, *a, **k: "x", "forward")
    assert forward(plan) == "x"
    out = capsys.readouterr().out
    assert "'call': 2" in out and "'via': 'forward'" in out


def test_both_paths_are_wrapped_and_the_enqueue_wrapper_is_installed_last():
    """The structural half. `attach` must wrap `forward` AND `enqueue`, and the `enqueue` wrapper must be installed
    AFTER `self.enqueue` exists and after every other enqueue wrapper -- otherwise it either wraps the executor's
    own attribute (and the next assignment discards it) or hides the CP4/media guard inside a print."""
    lines = inspect.getsource(Runner.attach).splitlines()

    def at(marker: str) -> int | None:
        return next((i for i, line in enumerate(lines) if marker in line), None)

    forward = at("_timed_calls(self, self.forward")
    enqueue = at("_timed_calls(self, self.enqueue")
    assert forward is not None, "the TIMINGS wrapper does not cover `forward`"
    assert enqueue is not None, (
        "the TIMINGS wrapper does not cover `enqueue`: with overlap every decode step goes through it and prints "
        "nothing, which is the defect this test exists for"
    )
    assigned = at("self.enqueue = self.executor.enqueue")
    assert assigned is not None and enqueue > assigned, (
        "the enqueue timing wrapper is installed before `self.enqueue` exists, so a later assignment discards it"
    )
    for marker in (
        "_cp4_enqueue(self.enqueue)",
        "_ordinary_prefill_guard(self.enqueue",
        "_wrap_enqueue(self.enqueue)",
    ):
        where = at(marker)
        if where is not None:
            assert enqueue > where, f"the timing wrapper hides `{marker}` instead of wrapping it"


def test_the_prof_name_map_is_keyed_by_the_handle_not_by_compile_order():
    """`PROF` lines carry the recipe HANDLE (`crates/resin-gaudi/src/step.rs`, `prof_line`), so `PROFNAME` must
    key on the handle. The ordinary step map printed the position in the compile order instead, and the CP4 map's
    own comment says that can drift -- the decode profile is exactly these recipes, so a drifted map would
    misattribute the kernels the profile exists to rank."""
    from resin_models_gaudi.deepseek_v41.model import DeepSeekV41Gaudi

    source = inspect.getsource(DeepSeekV41Gaudi._compile)
    line = next(line for line in source.splitlines() if "PROFNAME" in line)
    assert "recipe.handle" in line, line
    assert "_i}" not in line and "{_i}" not in line, line


def test_the_collective_gates_block_time_reaches_the_timings_line(capsys):
    """THE ONE SPLIT A LAUNCH-COUNT PROFILE CANNOT MAKE. The gate waits inside the step's launches, so its block
    time is part of `submit`; the device's accumulator (two clock reads around a call that already blocks) is what
    separates "the per-layer collective is most of the ~290 us between two launches" from "the kernel is".
    """
    runner = _Runner()
    runner.device = _Device()
    plan = SimpleNamespace(phase="DECODE")

    def enqueue(p, *args, **kwargs):
        runner.device.wait_ns += 3_000_000  # 3 ms of gate wait, 81 gates
        runner.device.gates += 81
        return "out"

    wrapped = _timed_calls(runner, enqueue, "enqueue")
    assert wrapped(plan) == "out"
    out = capsys.readouterr().out
    assert "'ccl_wait': 3.0" in out, out
    assert "'ccl_gates': 81" in out, out
    # a runner with no device (or a device without the accumulator) still prints the rest
    plain = _Runner()
    wrapped = _timed_calls(plain, lambda p, *a, **k: "x", "forward")
    assert wrapped(plan) == "x"
    out = capsys.readouterr().out
    assert "TIMINGS" in out and "'ccl_wait'" not in out


def test_the_gate_accumulator_is_readable_from_the_device():
    """The binding exists and is wired: `Device.ccl_wait` reads `rg_ccl_wait_ns`/`rg_ccl_wait_count`, and
    `rg_ccl_gate` reads the clock either side of `collective_wait_bounded` -- no sync, no extra wait."""
    import inspect

    from resin_models_gaudi.synapse import runtime as rt

    assert "rg_ccl_wait_ns" in rt._SIGNATURES and "rg_ccl_wait_count" in rt._SIGNATURES
    source = inspect.getsource(rt.Device.ccl_wait)
    assert "rg_ccl_wait_ns" in source and "rg_ccl_wait_count" in source
    native = (
        Path(__file__).resolve().parents[1]
        / "models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp"
    ).read_text()
    gate = native[native.index("RG_API int rg_ccl_gate(") :]
    gate = gate[: gate.index("RG_API uint64_t rg_ccl_wait_ns")]
    assert "t_gate = rg_now_ns()" in gate and "g_ccl_wait_ns.fetch_add" in gate
    assert gate.index("t_gate = rg_now_ns()") < gate.index("collective_wait_bounded")
    assert gate.index("g_ccl_wait_ns.fetch_add") > gate.index("collective_wait_bounded")


def test_the_gate_split_reaches_the_timings_line(capsys):
    """The pre-gate (`pre_*`) measures the kernel drain since the previous gate; the post-gate measures the
    collective. Their ratio is what decides whether the collective or the kernel is the cost -- and the poll and
    sleep counts say how much of either is our own 50 us quantization."""
    runner = _Runner()
    runner.device = _Device()
    plan = SimpleNamespace(phase="DECODE")

    def enqueue(p, *args, **kwargs):
        runner.device.kernel_ns += 4_000_000   # 4 ms of kernel drain
        runner.device.ccl_ns += 12_000_000     # 12 ms of collective
        runner.device.polls += 160
        runner.device.sleeps += 80
        return "out"

    assert _timed_calls(runner, enqueue, "enqueue")(plan) == "out"
    out = capsys.readouterr().out
    for field, value in (
        ("'ccl_kernel': 4.0", None),
        ("'ccl_ccl': 12.0", None),
        ("'ccl_polls': 160", None),
        ("'ccl_sleeps': 80", None),
    ):
        assert field in out, (field, out)


def test_the_gate_spins_before_it_sleeps():
    """A `nanosleep(50 us)` rounds every completed collective up to the next boundary -- ~4 ms a step at 81 gates.
    The spin removes that for a collective that finishes quickly and still sleeps (and still honours the deadline)
    for one that does not."""

    root = Path(__file__).resolve().parents[1]
    runtime = (root / "models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp").read_text()
    at = runtime.index("static int collective_wait_bounded(")
    body = runtime[at : runtime.index("RG_API int rg_event_wait(", at)]
    assert "spin_until = rg_now_ns() + int64_t(spin_window_ns())" in body
    assert "if (rg_now_ns() < spin_until)" in body, "the sleep is not gated on the spin window"
    assert "sched_yield()" in body, "the spin does not yield the core between queries"
    assert body.index("sched_yield()") < body.index("nanosleep(&ts, nullptr)")
    assert body.index("if (rg_now_ns() < spin_until)") < body.index("nanosleep(&ts, nullptr)")
    header = (root / "models/gaudi/resin_models_gaudi/synapse/native/wait.h").read_text()
    assert "COLLECTIVE_SPIN_NS" in header and "SLEEP_NS = 50'000" in header
    # and the window ADAPTS: a fixed 500 us leaves bs8 sleeping (86 sleeps x 50 us), so it follows the last wait
    gate = runtime[runtime.index("RG_API int rg_ccl_gate(") :]
    assert "g_spin_ns.store(waited * 2" in gate, "the spin window does not follow the observed wait"
    # ONLY the collective's own wait sets it: a pre-gate waits for a drained stream (~0) and reset the window to the
    # floor on every layer, which left bs8 sleeping (169 sleeps, worse than the fixed window)
    pre_branch = gate[gate.index('strncmp(kind, "pre_", 4)') :]
    assert pre_branch.index("g_ccl_kernel_ns.fetch_add") < pre_branch.index("g_spin_ns.store")
    window = runtime[runtime.index("static uint64_t spin_window_ns()") :]
    assert "4'000'000" in window[:400] and "500'000" in window[:400]


def test_the_arrival_ring_is_dumped_for_the_skew_comparison():
    """A collective completes only when EVERY rank has issued it, so the four ranks' gate arrivals, compared at the
    same ordinal, are the skew -- the one cost a single rank's counters cannot show. The ring is written as
    `CCLSKEW` lines on stderr and dumped before the rank exits."""
    import inspect

    root = Path(__file__).resolve().parents[1]
    runtime = (root / "models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp").read_text()
    gate = runtime[runtime.index("RG_API int rg_ccl_gate(") :]
    gate = gate[: gate.index("RG_API void rg_ccl_dump_arrivals")]
    assert "g_arrival_head.fetch_add" in gate, "the gate does not record its arrival"
    assert gate.index("g_arrival_ns[at % kArrivals].store") < gate.index("collective_wait_bounded")
    # AND AS A FILE PER RANK: stderr lost three of four ranks, because a worker leaves through `os._exit`
    assert "skew_note(at, uint64_t(t_gate))" in gate
    assert "RESIN_CCLSKEW_DIR" in runtime
    note = runtime[runtime.index("static void skew_note(") :]
    assert '"/skew." + std::to_string(getpid())' in note[:900]
    assert "O_APPEND" in note[:900], "the skew log is not appended per gate"
    dump = runtime[runtime.index("RG_API void rg_ccl_dump_arrivals() {") :]
    assert "CCLSKEW" in dump[:600]
    import scripts.bench as bench

    assert "_dump_arrivals(raw)" in inspect.getsource(bench._run_rank)
    assert "ccl_dump_arrivals" in inspect.getsource(bench._dump_arrivals)
    from resin_models_gaudi.synapse import runtime as rt

    assert "rg_ccl_dump_arrivals" in rt._SIGNATURES
