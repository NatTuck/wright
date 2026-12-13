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
