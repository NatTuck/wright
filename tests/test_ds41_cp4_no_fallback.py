"""CP4 mode has ONE prefill path: every prefill it cannot serve as a round is an immediate raise.

Why this file exists: CP4 used to *delegate*. `_forward_cp4` sent a multi-row plan and any plan that was not
exactly a round to `self.executor.forward`, i.e. to the ordinary full-layer path -- silently, with no log and
no counter. That is how a batch 2..8 prefill measurement came to be a measurement of the ordinary path while
the configuration said CP4, and how the odd-round fallback survived long enough to be documented three
contradictory ways. A delegation that returns a correct-looking answer from a different implementation is
worse than a crash, because nothing downstream can tell.

The policy this file pins, which is NOT "raise on everything":

  * a prefill row of at least ``CP4_MIN_ROUND_TOKENS`` (2,048) real tokens whose prompt is at least
    ``CP4_MIN_TOKENS`` (2,048) long is served by CP4, always;
  * a row whose prompt is shorter than ``CP4_MIN_TOKENS`` (2,048) takes the ordinary path -- SELECTION, not
    a fallback. The threshold is a POLICY number (which implementation is faster), distinct from ``TMAX``
    (2048), the ordinary path's CAPABILITY width;
  * a row shorter than ``CP4_MIN_ROUND_TOKENS`` (2,048) at the end of a long prompt takes the ordinary path --
    an ALLOWED TAIL, not a fallback: a padded round is a full 4,096-token round in SHAPE (~0.9 s) while the
    ordinary path serves a 256-token prefix-cache tail in ~0.1 s. Below the round's window ring (176) a row
    cannot be padded at all;
  * a row that SHOULD have been a round and was not is an immediate raise. That is the only thing this
    file refuses.

So the tests come in three shapes: `raises` (the forbidden case), `takes the ordinary path` (the two
allowed cases), and `is served` (the control -- without it, every refusal test could pass by refusing
everything). `_no_fallback` is the stub that fails a test if the round delegated; `_ordinary` records that
the ordinary path answered, which for the allowed cases is the CORRECT outcome.

Decode is deliberately excluded and one test says so: CP4 is a prefill path, and a decode step is a
different phase with a different program. Do not turn that exclusion into a refusal.

Host only: the refusal happens before any device call, so no card and no recipe is needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from resin import BatchPhase
from resin_models_gaudi.deepseek_v41 import cp4 as C4
from resin_models_gaudi.deepseek_v41.model import TMAX
from resin_models_gaudi.deepseek_v41.runner import DeepSeekV41GaudiRunner as Runner

TP = 1024
RANKS = 4
ROUND = TP * RANKS  # 4096: one round's global tokens
# a start position above the policy threshold, so a row there is CP4's business and not selection
DEEP = 8192  # a multiple of the round and of the ordinary path's bucket width, and above CP4_MIN_TOKENS


def _no_fallback(*_args, **_kwargs):
    raise AssertionError(
        "the CP4 round delegated to the ordinary full-layer path (executor.forward); in a CP4 process "
        "there is no such path"
    )


def plan(rows: int, starts, lengths, phase=BatchPhase.PREFILL):
    """A BatchPlan-shaped object: `_forward_cp4` reads only these four attributes."""
    indptr = [0]
    for length in lengths:
        indptr.append(indptr[-1] + length)
    return SimpleNamespace(
        phase=phase,
        sequence_ids=list(range(100, 100 + rows)),
        context_lengths=list(starts),
        token_indptr=indptr,
        token_ids=[0] * indptr[-1],
    )


def cp4_round(prompt_tokens, start_pos=0):
    """The real ``DeepSeekV41Gaudi.cp4_round``: ``selected`` first, then ``plan_round``. A stub that called
    ``plan_round`` alone would answer a short prompt with a round the model refuses -- the stub has to model
    the gate, or the test measures the stub."""
    if not C4.selected(True, TP, prompt_tokens, RANKS, TMAX):
        return None
    return C4.plan_round(TP, start_pos, prompt_tokens, RANKS)


def runner(*, ordinary: bool = False):
    """A runner with the CP4 forward bound.

    `ordinary=False` (the default): the executor's forward FAILS the test if it is reached -- the forbidden
    delegation. `ordinary=True`: it records the call, which is the CORRECT outcome for selection and for an
    allowed tail, and the test asserts on `stub.called`.
    """
    stub = object.__new__(Runner)
    stub.rank = 0
    stub.cp4_rounds = 0
    stub.called = []

    def forward(p, *a, **k):
        stub.called.append("ordinary")
        if not ordinary:
            _no_fallback()
        return "ordinary"

    stub.executor = SimpleNamespace(forward=forward, enqueue=forward)
    stub.model = SimpleNamespace(cp4_tp=TP, nranks=RANKS, cp4_round=cp4_round)
    return stub


# ---------------------------------------------------------------- fallback 1: a multi-row plan


def test_a_multi_row_prefill_raises():
    """`if rows != 1: return self.executor.forward(plan)` -- removed.

    Two same-length prompts at position 0 are one Engine step (the planner packs ready rows), and a round is
    one row. Serving it as a round would give row 1 row 0's token; serving it on the ordinary path -- what
    happened -- measures the wrong implementation.
    """
    with pytest.raises(RuntimeError) as caught:
        Runner._forward_cp4(runner(), plan(2, [DEEP, DEEP], [ROUND, ROUND]))
    message = str(caught.value)
    assert "ONE row" in message and "has 2 rows" in message
    # which rows are the rounds, with their numbers, so the crash does not just move the debugging
    assert f"row 0 (start {DEEP}" in message and f"n_real {ROUND}" in message
    assert "prefill_rows_per_step=1" in message


def test_a_two_row_decode_is_not_refused():
    """The deliberate exclusion: decode is a phase, not a fallback."""
    reached = []
    stub = runner()
    stub.executor = SimpleNamespace(forward=lambda p, *a, **k: reached.append(p) or "out")
    out = Runner._forward_cp4(stub, plan(2, [500, 500], [1, 1], phase=BatchPhase.DECODE))
    assert out == "out" and len(reached) == 1


# ---------------------------------------------------------------- allowed: selection


def test_a_prompt_at_or_below_the_policy_threshold_takes_the_ordinary_path():
    """`<= CP4_MIN_TOKENS` is SELECTION, not a fallback: the ordinary path is the cheaper one there, and the
    policy keeps it. A raise here would be a crash on a perfectly ordinary prompt.

    Both sides of the boundary are asserted, because an off-by-one here silently moves 2,048 tokens of
    traffic onto the slower arm -- or leaves 2,049 on it.
    """
    assert C4.CP4_MIN_TOKENS == 2048, "the policy threshold moved; this test's boundary is now wrong"
    assert not C4.selected(True, TP, 2047, RANKS, TMAX), "2,047 must take the ordinary path"
    assert C4.selected(True, TP, 2048, RANKS, TMAX), "2,048 must take CP4 (a padded round at start 0)"
    assert C4.selected(True, TP, 2049, RANKS, TMAX), "2,049 must take CP4"
    for length in (1, 512, 1024, TMAX - 1):
        assert not C4.selected(True, TP, length, RANKS, TMAX), length
        stub = runner(ordinary=True)
        rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [0], [length])
        assert rnd is None and reason is None, (length, rnd, reason)
        assert Runner._forward_cp4(stub, plan(1, [0], [length])) == "ordinary"
        assert stub.called == ["ordinary"]


def test_the_runner_routes_with_the_models_round_geometries(monkeypatch):
    """The route is asked with the MODEL's round geometries (`C4.round_tps(m)`): a process that built the
    2,048-token round as well (`cp4_round_tps = (512, 1024)`) routes a 2,048-token prompt to it, and a stub
    that names only `cp4_tp` keeps its single-geometry route."""
    seen = []
    real_route = C4.plan_route

    def route(tp, *args, **kwargs):
        seen.append(tp)
        return None, None

    monkeypatch.setattr(C4, "plan_route", route)
    stub = runner(ordinary=True)
    assert Runner._forward_cp4(stub, plan(1, [0], [2048])) == "ordinary"
    assert seen == [(1024,)], seen
    stub = runner(ordinary=True)
    stub.model.cp4_round_tps = (512, 1024)
    assert Runner._forward_cp4(stub, plan(1, [0], [2048])) == "ordinary"
    assert seen == [(1024,), (512, 1024)], seen
    # and the real router takes the short round for that row
    rnd, reason = real_route((512, 1024), RANKS, TMAX, 1, [0], [2048])
    assert reason is None and rnd == C4.Round(512, 0, 2048, RANKS) and not rnd.is_padded


# ---------------------------------------------------------------- allowed: the tail


def test_a_tail_shorter_than_the_ring_takes_the_ordinary_path():
    """An ALLOWED TAIL. A 4,100-token prompt is one 4,096 round plus a 4-token tail; the tail cannot be a
    round (a padded round shorter than its window ring has the ring reach before the round) and a
    176-token round would be ~95% padding. The ordinary path serves it, reading the KV and the Engram
    Context the round before it wrote -- which is what the round's 176-row window-ring publication is for.
    """
    # the GEOMETRIC tail: shorter than the round's window ring, so it cannot be padded at all
    tail = C4.MIN_ROUND_TOKENS - 1
    assert C4.plan_round(TP, DEEP, DEEP + tail, RANKS) is None
    # the prompt END is above the policy threshold, so this is a tail and not selection
    assert C4.selected(True, TP, DEEP + tail, RANKS, TMAX)
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [DEEP], [tail])
    assert rnd is None and reason is None, reason
    stub = runner(ordinary=True)
    assert Runner._forward_cp4(stub, plan(1, [DEEP], [tail])) == "ordinary"
    assert stub.called == ["ordinary"]
    # and the same row at position 0 (its prompt ends BELOW the threshold) is selection, not a tail: both
    # land on the ordinary path, and the distinction matters because only the tail reads the round's
    # published state
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [0], [tail])
    assert rnd is None and reason is None
    assert not C4.selected(True, TP, tail, RANKS, TMAX)


def test_a_tail_below_the_policy_floor_takes_the_ordinary_path():
    """The POLICY tail: a row shorter than ``CP4_MIN_ROUND_TOKENS`` (2,560) whose prompt ends above the
    threshold. The measured case is the prefix-cache tail: every aligned split of a long prompt ends in a
    256-token row (``replay_suffix_tokens``), which as a padded round cost 1.607 s -- a padded round is a
    full 4,096-token round in SHAPE -- against ~0.1 s as an ordinary row.

    It is still expressible as a round (`plan_round` is the geometric question), so this is the ROUTE's
    decision and the boundary is asserted on both sides of the floor.
    """
    floor = C4.CP4_MIN_ROUND_TOKENS
    assert floor == 2048 and C4.MIN_ROUND_TOKENS == 176
    # the 256-token tail of a 20,480-token prompt: above the threshold, below the floor
    assert C4.selected(True, TP, 20480, RANKS, TMAX)
    assert C4.plan_round(TP, 20480 - 256, 20480, RANKS).n_real == 256
    assert C4.plan_route(TP, RANKS, TMAX, 1, [20480 - 256], [256]) == (None, None)
    stub = runner(ordinary=True)
    assert Runner._forward_cp4(stub, plan(1, [20480 - 256], [256])) == "ordinary"
    assert stub.called == ["ordinary"]
    # the floor itself: a row of `floor` tokens IS a round (a padded one unless it fills the round)
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [20480 - floor], [floor])
    assert reason is None and rnd is not None and rnd.n_real == floor
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [20480 - (floor - 1)], [floor - 1])
    assert rnd is None and reason is None


def test_the_refusal_is_never_a_short_row():
    """The raise must distinguish "this row should have been a round" from "this row is legitimately a
    tail". Swept over row lengths at four starts, straddling the policy threshold: the ONLY lengths that
    raise are rows longer than one round. A short row never raises, at any start."""
    for start in (0, ROUND, DEEP, DEEP + ROUND):
        for length in range(1, 2 * ROUND + 2, 7):
            end = start + length
            rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [start], [length])
            planned = (
                C4.plan_round(TP, start, end, RANKS)
                if C4.selected(True, TP, end, RANKS, TMAX)
                else None
            )
            if planned is not None and planned.n_real != length:
                # a row that is MORE than one round: the one refusal that is a chunking bug
                assert reason is not None and "longer than one round" in reason, (start, length)
                continue
            # otherwise the row is selection (at or below the threshold), an allowed tail, or a round --
            # and none of those may raise. This is the whole point: the refusal never fires on a short row.
            assert reason is None, (start, length, reason)
            if planned is not None and length < C4.CP4_MIN_ROUND_TOKENS:
                # an allowed tail BY POLICY: expressible as a padded round, not worth running as one
                assert rnd is None, (start, length)
                continue
            assert rnd == planned, (start, length)
            # `rnd is None` here means selection (the prompt ends at or below the threshold, so even a row
            # longer than a round is the ordinary path's business -- the chunker splits it) or an allowed
            # tail. Neither is a refusal, which is what this sweep is about.


# ---------------------------------------------------------------- fallback 3: not a whole round


def test_a_row_longer_than_a_round_raises():
    """A row longer than one round cannot happen (the Engine caps a prefill row at the round's span) and is
    not a short row: it is a chunking bug, and it raises."""
    long = ROUND + 1
    rnd = C4.plan_round(TP, DEEP, DEEP + long, RANKS)
    assert rnd is not None and rnd.n_real == ROUND != long
    with pytest.raises(RuntimeError) as caught:
        Runner._forward_cp4(runner(), plan(1, [DEEP], [long]))
    message = str(caught.value)
    assert f"n_real={ROUND}" in message and f"is {long} tokens" in message


def test_a_padded_round_is_served():
    """The control: a row that IS a round is served, and the round is `plan_round`'s own.

    Without this, every refusal test could pass by refusing everything.
    """
    # a padded round: 3000 real tokens of a 4096-token round, at a prompt end above the threshold
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [DEEP], [3000])
    assert reason is None and rnd == C4.plan_round(TP, DEEP, DEEP + 3000, RANKS)
    # and exactly one round
    rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [DEEP], [ROUND])
    assert reason is None and rnd == C4.plan_round(TP, DEEP, DEEP + ROUND, RANKS)


# ---------------------------------------------------------------- fallback 4: the enqueue path


def test_an_enqueued_prefill_raises():
    """`self.enqueue = self.executor.enqueue` in a CP4 process -- removed.

    The executor's `enqueue` sends a non-decode plan to `forward_native`, so an enqueued prefill ran the
    ordinary path without ever reaching `_forward_cp4`. The guard is new, so this test first asserts it EXISTS
    (the wiring is what was missing) and then that it refuses.
    """
    guard = getattr(Runner, "_cp4_enqueue", None)
    assert guard is not None, (
        "CP4 mode does not guard `enqueue`: a PREFILL plan handed to it runs the executor's own step, i.e. "
        "the ordinary full-layer path, with no round, no log and no error"
    )
    reached = []
    stub = object.__new__(Runner)
    stub.rank = 0
    stub.model = SimpleNamespace(cp4_tp=TP, nranks=RANKS, cp4_round=cp4_round)
    guarded = guard(stub, lambda p, *a, **k: reached.append(p) or "out")
    with pytest.raises(RuntimeError) as caught:
        guarded(plan(1, [DEEP], [ROUND]))
    assert "IS a CP4 round and reached `enqueue`" in str(caught.value)
    assert reached == []
    # a SHORT prefill passes through: `enqueue` runs the executor's own step, and for a prompt at or below
    # the threshold that IS the ordinary path -- the deliberate answer, not a delegation
    assert guarded(plan(1, [0], [1000])) == "out"
    assert len(reached) == 1
    # and decode passes through
    assert guarded(plan(1, [0], [1], phase=BatchPhase.DECODE)) == "out"
    assert len(reached) == 2


# ---------------------------------------------------------------- fallback 5: the media wrapper


def test_the_media_wrapper_keeps_the_forward_it_wraps():
    """`_forward_media` called `self.executor.forward`, discarding whatever forward was installed above it --
    in a CP4 process, the round. It takes the forward it wraps as an argument now."""
    calls = []
    stub = object.__new__(Runner)
    stub._prepare_media = lambda p: calls.append(("media", p))
    # the executor's own forward, reachable but NOT the thing to call
    stub.executor = SimpleNamespace(forward=lambda p, *a, **k: calls.append(("executor", p)) or "executor")
    wrapped = Runner._forward_media(stub, lambda p, *a, **k: calls.append(("inner", p)) or "out")
    assert wrapped("PLAN") == "out"
    assert [kind for kind, _ in calls] == ["media", "inner"], (
        f"the media wrapper called {[k for k, _ in calls]}: it must call the forward it wraps"
    )


# ---------------------------------------------------------------- allowed: short rows in one step


def test_a_multi_row_plan_of_short_rows_takes_the_ordinary_path():
    """Two rows at or below the ordinary width in one step is not a CP4 plan at all: no row is a round, so
    the ordinary path serves the whole step. Refusing this would make batch prefill of short prompts
    unavailable, which is a legitimate input."""
    stub = runner(ordinary=True)
    assert Runner._forward_cp4(stub, plan(2, [0, 0], [1000, 1000])) == "ordinary"
    assert stub.called == ["ordinary"]


def test_a_multi_row_plan_of_tails_takes_the_ordinary_path():
    """Two tails of long prompts in one step: no row is a round either, so the ordinary path serves them.
    The raise is for a plan that carries a ROUND beside another row, not for a plan of tails."""
    stub = runner(ordinary=True)
    assert Runner._forward_cp4(stub, plan(2, [DEEP, DEEP], [4, 4])) == "ordinary"
    assert stub.called == ["ordinary"]


# ---------------------------------------------------------------- one derivation


def test_plan_route_agrees_with_the_planner():
    """`plan_route` must not restate `selected`/`plan_round`: it calls them and returns `plan_round`'s own
    Round. This pins the agreement over the interesting lengths, so a future change to either predicate
    cannot leave the runner's decision disagreeing with the planner's."""
    for length in (1, 175, 176, 2048, 2560, 4096):
        for start in (0, 4096, DEEP):
            rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [start], [length])
            assert reason is None, (length, start, reason)
            planned = (
                C4.plan_round(TP, start, start + length, RANKS)
                if C4.selected(True, TP, start + length, RANKS, TMAX)
                else None
            )
            # `plan_round` is the geometric question; the ROUTE adds the policy floor on a row's length
            if planned is not None and length < C4.CP4_MIN_ROUND_TOKENS:
                assert rnd is None, (length, start)
                continue
            assert rnd == planned, (length, start)


def test_a_served_round_is_counted_without_any_debug_switch(monkeypatch):
    """THE COUNTER AN ARTIFACT NEEDS. `compiles_after_start` is a graph count, not rounds, and every other trace of
    a round lives behind `RESIN_DS41_CP4_DEBUG`/`HOST_PROF` -- which a production boot does not set. So
    `cp4_rounds` increments where a round is TAKEN, and it is what makes "the 20k prompt ran CP4 rounds" a fact in
    a record rather than a claim about a log line that was never printed."""
    monkeypatch.delenv("RESIN_DS41_CP4_DEBUG", raising=False)
    monkeypatch.delenv("RESIN_DS41_CP4_HOST_PROF", raising=False)

    class Reached(Exception):
        """Stops `_forward_cp4` at the first thing a round does, so the count is observable without a device."""

    def stop(*_args, **_kwargs):
        raise Reached

    stub = runner(ordinary=True)
    assert stub.cp4_rounds == 0
    stub._cp4_bind_window_page = stop
    with pytest.raises(Reached):
        Runner._forward_cp4(stub, plan(1, [DEEP], [ROUND]))
    assert stub.cp4_rounds == 1, "a served round was not counted"
    with pytest.raises(Reached):
        Runner._forward_cp4(stub, plan(1, [DEEP + ROUND], [ROUND]))
    assert stub.cp4_rounds == 2
    # SELECTION and an ALLOWED TAIL are not rounds, and a decode step is not a round: none of them counts
    assert Runner._forward_cp4(stub, plan(1, [0], [1000])) == "ordinary"
    assert Runner._forward_cp4(stub, plan(1, [DEEP], [4])) == "ordinary"
    assert Runner._forward_cp4(stub, plan(1, [0], [1], phase=BatchPhase.DECODE)) == "ordinary"
    assert stub.cp4_rounds == 2, "something that is not a round was counted"


# ---------------------------------------------------------------- the CP4-OFF arm

# The tests above pin what a CP4 process may serve. This section pins the OTHER arm, which had the same defect in
# a different disguise: with `RESIN_DS41_CP4` unset, `cp4.selected` returns False for every prompt, so every
# prefill ran the ordinary full-layer path -- silently, with no log and no counter. That is how a 512k "production"
# smoke came to measure a pipeline the product does not ship. The rule is the design's own: at or below
# `CP4_MIN_TOKENS` the ordinary path is the cheaper answer BY POLICY; above it, the ordinary path is not the
# product's prefill, and a CP4-off process must refuse rather than answer. `ENABLE_DEBUG_ONLY_CONFIGS` keeps the
# debug arm runnable, because the ordinary path is exactly what an A/B measures.


def _cp4_off(monkeypatch):
    """A process that has taken the debug escape hatch: CP4 is off, and no debug label is set."""
    monkeypatch.setenv(C4.DISABLE_ENV, "1")
    monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)


def _guarded(reached):
    from resin_models_gaudi.deepseek_v41.runner import _ordinary_prefill_guard

    return _ordinary_prefill_guard(lambda p, *a, **k: reached.append(p) or "ordinary", 0)


def test_cp4_off_refuses_a_prefill_above_the_threshold_before_execution(monkeypatch):
    """The forbidden case, in the arm where CP4 is off: 2,049 tokens of prefill is CP4's business, so the
    ordinary path must NOT run it -- and the refusal comes before the executor is called, not after."""
    _cp4_off(monkeypatch)
    assert C4.CP4_MIN_TOKENS == 2048, "the policy threshold moved; this test's boundary is now wrong"
    reached = []
    guarded = _guarded(reached)
    with pytest.raises(RuntimeError) as caught:
        guarded(plan(1, [0], [C4.CP4_MIN_TOKENS + 1]))
    message = str(caught.value)
    assert "CP4 prefill is OFF" in message and C4.DISABLE_ENV in message
    assert "lengths [2049]" in message and "at or above 2048 tokens" in message
    assert "ENABLE_DEBUG_ONLY_CONFIGS" in message
    assert reached == [], "the ordinary path ran a prefill it must refuse"
    # THE TOTAL IS REFUSED TOO, not only a single row: three 4,096-token rows in one step is 12,288 tokens
    with pytest.raises(RuntimeError, match="total 12288"):
        guarded(plan(3, [0, 0, 0], [ROUND, ROUND, ROUND]))
    assert reached == []


def test_cp4_off_serves_the_ordinary_path_below_the_threshold(monkeypatch):
    """2,048 is the POLICY threshold, not a capability limit: below it the ordinary path IS the answer
    (`cp4.selected` says so), so a CP4-off process serves it and the executor is reached. A refusal here would
    break every short prompt."""
    _cp4_off(monkeypatch)
    reached = []
    guarded = _guarded(reached)
    assert guarded(plan(1, [0], [C4.CP4_MIN_TOKENS - 1])) == "ordinary"
    # two rows whose TOTAL is below the threshold: also ordinary
    assert guarded(plan(2, [0, 0], [1024, 1023])) == "ordinary"
    assert len(reached) == 2
    # decode is not a prefill and is untouched, at any length
    assert guarded(plan(1, [0], [1], phase=BatchPhase.DECODE)) == "ordinary"
    assert len(reached) == 3


def test_the_debug_env_keeps_the_ordinary_path_runnable(monkeypatch):
    """The debug arm must stay measurable. `ENABLE_DEBUG_ONLY_CONFIGS` is the same switch the production gate
    honours, so a 512k prefill on the ordinary path is an explicitly labelled debug run -- and the production
    gate's own metadata says `debug_only_config` for it."""
    monkeypatch.setenv(C4.DISABLE_ENV, "1")
    monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", "1")
    reached = []
    guarded = _guarded(reached)
    assert guarded(plan(1, [0], [512_000])) == "ordinary"
    assert len(reached) == 1


def test_with_cp4_on_a_20k_prefill_is_a_round_or_a_refusal_never_the_ordinary_path(monkeypatch):
    """The other arm, at the same length. With the debug switch unset CP4 is ON by default, so a 20k prompt is
    CP4's business: `plan_route` serves rounds or refuses, and it never answers "the ordinary path" for a row
    above the threshold. The CP4-off guard is not in this process's chain at all (the wiring test below pins that)."""
    monkeypatch.delenv(C4.DISABLE_ENV, raising=False)
    monkeypatch.delenv("RESIN_DS41_CP4", raising=False)
    assert C4.selected(True, TP, 20_000, RANKS, TMAX), "20k is above the threshold, so CP4 must select it"
    # a row longer than one round: refused, never delegated
    with pytest.raises(RuntimeError) as caught:
        Runner._forward_cp4(runner(), plan(1, [DEEP], [20_000]))
    assert "longer than one round" in str(caught.value)
    # round-sized rows at 20k: rounds, from `plan_route`'s own `plan_round`
    for start in (DEEP, DEEP + ROUND):
        rnd, reason = C4.plan_route(TP, RANKS, TMAX, 1, [start], [ROUND])
        assert reason is None and rnd == C4.plan_round(TP, start, start + ROUND, RANKS)
    # and the CP4-off guard would have refused this row outright, which is why the arms must not be confused
    reached = []
    with pytest.raises(RuntimeError, match="CP4 prefill is OFF"):
        monkeypatch.setenv(C4.DISABLE_ENV, "1")
        monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
        _guarded(reached)(plan(1, [DEEP], [20_000]))
    assert reached == []


def test_the_runner_installs_the_cp4_off_guard_on_both_prefill_paths():
    """The guard has to be WIRED, on `forward` and on `enqueue`, in the arm where CP4 is off -- the same two
    places `_forward_cp4`/`_cp4_enqueue` occupy when it is on, in `attach`, where the executor is built and the
    switch is read. A guard that exists but is not installed is decoration, and this file exists because
    decoration is what the previous version had."""
    import inspect

    source = inspect.getsource(Runner.attach).splitlines()
    for path in ("forward", "enqueue"):
        at = next(
            (
                i
                for i, line in enumerate(source)
                if f"_ordinary_prefill_guard(self.{path}" in line
            ),
            None,
        )
        assert at is not None, (
            f"the CP4-off guard is not installed on `{path}`: with {C4.DISABLE_ENV}=1 a prefill above "
            f"{C4.CP4_MIN_TOKENS} tokens would run the ordinary full-layer path with no log and no error"
        )
        before = [
            line.strip()
            for line in source[:at]
            if line.strip() and not line.strip().startswith("#")
        ]
        assert before[-1] == "else:", (
            f"the guard on `{path}` is not the CP4-off arm of the switch (it follows {before[-1]!r})"
        )


def test_cp4_is_default_on_for_4_ranks_and_the_debug_switch_is_the_only_switch(monkeypatch):
    """CP4 is what a 4-rank DSv4.1 process does BY DEFAULT -- no environment variable is needed -- and
    `DEBUG_DISABLE_RESIN_DS41_CP4` is the only switch, a debug-only A/B escape hatch.

    The three readers -- `cp4.py` (the package), the runner's CP4-off guard and `deploy.production` (the
    pre-claim gate) -- name the same switch and agree on every spelling. The legacy `RESIN_DS41_CP4` is not a
    switch any more: its ON spellings are harmless, and its OFF spellings RAISE rather than silently running
    CP4 when the caller meant to turn it off."""
    from deploy import production
    from deploy.models import get_model
    from resin_models_gaudi.deepseek_v41 import model as M
    from resin_models_gaudi.deepseek_v41.runner import _ordinary_prefill_allowed

    four = get_model("deepseek_v41-gaudi2-tp4")
    eight = get_model("deepseek_v41-gaudi2")
    assert C4.DISABLE_ENV == production.CP4_DISABLE_ENV == "DEBUG_DISABLE_RESIN_DS41_CP4"
    assert C4.TP == TP == 1024 and production.CP4_RANKS == C4.RANKS == RANKS
    assert M.CP4_TP == C4.TP, "the model's round width no longer derives from the package's"
    assert not hasattr(C4, "TP_ENV") and not hasattr(production, "CP4_TP_ENV")
    # DEFAULT-ON: unset, empty and 0 all mean CP4 is on, and the gate has no violation on 4 ranks
    for value in (None, "", "0"):
        if value is None:
            monkeypatch.delenv(C4.DISABLE_ENV, raising=False)
        else:
            monkeypatch.setenv(C4.DISABLE_ENV, value)
        assert C4.enabled(RANKS) is True
        assert C4.enabled(8) is False, "the eight-rank preset runs the ordinary prefill"
        assert production.cp4_violations(four) == [], value
        assert production.cp4_violations(eight) == [], value
    # the debug switch turns it OFF: the package's reader and the gate agree
    for value in ("1", "on", "yes", "true"):
        monkeypatch.setenv(C4.DISABLE_ENV, value)
        assert C4.enabled(RANKS) is False
        assert production.cp4_violations(four), value
        assert production.cp4_violations(eight) == [], value
    # an unknown value is refused by the package and named by the gate, never read as off
    monkeypatch.setenv(C4.DISABLE_ENV, "2")
    with pytest.raises(C4.Cp4GeometryError):
        C4.enabled(RANKS)
    assert "is not a switch" in production.cp4_violations(four)[0]
    monkeypatch.delenv(C4.DISABLE_ENV, raising=False)
    assert production.cp4_violations(four) == []
    # the LEGACY variable is no longer a switch: its ON spellings are harmless, its OFF spellings raise
    for value in ("1", "on", "yes", "true"):
        monkeypatch.setenv("RESIN_DS41_CP4", value)
        assert C4.enabled(RANKS) is True, value
    for value in ("0", "off", "no", "false"):
        monkeypatch.setenv("RESIN_DS41_CP4", value)
        with pytest.raises(C4.Cp4GeometryError, match="DEBUG_DISABLE_RESIN_DS41_CP4"):
            C4.enabled(RANKS)
    monkeypatch.delenv("RESIN_DS41_CP4")
    # on a NON-four-rank process the retired variable is a harmless no-op: CP4 is off there regardless, so a
    # stale RESIN_DS41_CP4=0 must not crash an eight-rank run
    monkeypatch.setenv("RESIN_DS41_CP4", "0")
    assert C4.enabled(8) is False
    monkeypatch.delenv("RESIN_DS41_CP4")
    # the round width is inert in the environment
    monkeypatch.setenv("RESIN_DS41_CP4_TP", "2048")
    assert production.cp4_violations(four) == [], "an environment value still moves the round width"
    monkeypatch.delenv("RESIN_DS41_CP4_TP")
    # and the debug switch's spellings are one fact too
    for value in (None, "", "0", "1", "on", "yes", "true", "TRUE", " On ", "no", "2"):
        if value is None:
            monkeypatch.delenv("ENABLE_DEBUG_ONLY_CONFIGS", raising=False)
        else:
            monkeypatch.setenv("ENABLE_DEBUG_ONLY_CONFIGS", value)
        assert _ordinary_prefill_allowed() == production._enabled(), value
