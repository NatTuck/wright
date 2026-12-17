from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from bench_helpers import text_workload
from output_helpers import forward_output

from resin import (
    BatchPhase,
    CacheGroupLayout,
    CacheLayout,
    Engine,
    RunnerConfig,
    SamplingParams,
)
from resin.backend.speculative import SpeculativeStats
from resin.bench import (
    BenchCase,
    BenchmarkRunner,
    decode_output_budget,
    distributed_reducer,
    run_sweep,
)


class Runner:
    vocab_size = 1024
    # Optional counter probed by BenchmarkRunner via hasattr; only set on runners that take the CP4 path.
    cp4_rounds: int

    def __init__(self, *, chunked=False, drafts=0):
        self.runner_config = RunnerConfig(
            max_batch_tokens=5 if chunked else None,
            prefill_chunk_size=3 if chunked else None,
            continuation_prefill=chunked,
            cache_write_lookahead_tokens=drafts,
            cache_layout=CacheLayout(parent_capacity=256, groups=[CacheGroupLayout(2)])
            if drafts
            else None,
        )
        self.speculative_tokens = drafts
        self._speculation = SpeculativeStats(drafts)
        self.plans = []
        self.processed_counts = []

    def bind_resources(self, resources):
        pass

    def forward(self, plan):
        self.plans.append(plan)
        if plan.phase == BatchPhase.DECODE and self.speculative_tokens:
            drafts = [[2] * self.speculative_tokens for _ in plan.sequence_ids]
            targets = [[9] * (self.speculative_tokens + 1) for _ in plan.sequence_ids]
            acceptance = self._speculation.accept(drafts, targets)
            self.processed_counts.append(acceptance.processed_counts)
            return forward_output(acceptance.token_rows)
        return forward_output([0] * plan.num_sequences)


def without_host(records):
    """The records without their host load, which differs from run to run."""
    return [{key: value for key, value in r.items() if key != "host"} for r in records]


def test_distributed_benchmark_forwards_preparation_without_rebuilding_it():
    prepared, context = object(), object()
    output = forward_output([3])

    class PreparedRunner(Runner):
        def forward_distributed(self, plan, step_context, *, prepared):
            assert step_context is context
            assert prepared is preparation
            return output

    preparation = prepared
    runner = BenchmarkRunner(PreparedRunner())
    assert runner.forward_distributed(None, context, prepared=prepared) is output
    assert runner._plan is None


def test_benchmark_does_not_wrap_noncallable_result_as_pending():
    class InvalidRunner(Runner):
        def enqueue(self, plan, *, feedback=None):
            return SimpleNamespace(result=[])

    runner = InvalidRunner()
    runner.runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=16, groups=[CacheGroupLayout(128)]),
        cache_write_lookahead_tokens=2,
    )
    engine = Engine(BenchmarkRunner(runner))
    request = engine.submit([1], sampling_params=SamplingParams(max_output_tokens=8))
    assert [event.token_id for event in engine.step()] == [0]
    with pytest.raises(
        TypeError, match=r"runner.enqueue\(\) must return ForwardOutput"
    ):
        engine.step()
    assert engine.poisoned and not engine.overlap_pending and not request.done


def test_prefill_measures_actual_chunked_inputs_and_keeps_engine_resident():
    raw = Runner(chunked=True)
    runner = BenchmarkRunner(raw)
    engine = Engine(
        runner, max_running_requests=2, context_length=64, prefix_cache=True
    )
    records = run_sweep(
        engine,
        [BenchCase(phase="prefill", context_length=7, batch_size=2)],
        runner=runner,
        workloads=[text_workload(steps=1, output_tokens=1, prompt=(1, 2, 3))],
        warmup_steps=1,
        measure_steps=1,
        metadata={"model": "test"},
    )
    record = records[0]
    assert record["input_tokens"] == 14
    assert record["prefill_tokens"] == 14 / record["measure_steps"]
    assert record["measure_steps"] > 1  # A whole cohort spans several steps.
    assert record["warmup_steps"] == record["measure_steps"]
    assert record["committed_tokens"] == 2
    assert record["measured_global_batch_size_min"] == 2
    assert record["measured_global_batch_size_max"] == 2
    assert record["window_seconds"] == sum(record["step_seconds"])
    assert record["prefill_seconds"] == [record["window_seconds"]]
    assert record["metadata"] == {"model": "test"}
    assert not engine.has_work()
    # run_sweep never closes a caller-owned resident engine.
    assert (
        engine.submit(
            [1], sampling_params=SamplingParams(max_output_tokens=1)
        ).cached_tokens
        == 0
    )


def test_a_runner_that_counts_cp4_rounds_reports_them_in_the_record():
    """`cp4_rounds` beside `compiles_after_start`, because they answer different questions: a graph count says
    whether anything compiled after warmup, a round count says whether the prefill actually took the CP4 path. A
    runner with no counter (every non-CP4 model) has no such field, rather than a misleading zero."""
    raw = Runner(chunked=True)
    raw.cp4_rounds = 5
    runner = BenchmarkRunner(raw)
    engine = Engine(runner, max_running_requests=1, context_length=64)
    record = run_sweep(
        engine,
        [BenchCase(phase="prefill", context_length=7, batch_size=1)],
        runner=runner,
        workloads=[text_workload(steps=1, output_tokens=1, prompt=(1, 2, 3))],
        warmup_steps=1,
        measure_steps=1,
    )[0]
    assert record["cp4_rounds"] == 5
    plain = BenchmarkRunner(Runner(chunked=True))
    engine = Engine(plain, max_running_requests=1, context_length=64)
    other = run_sweep(
        engine,
        [BenchCase(phase="prefill", context_length=7, batch_size=1)],
        runner=plain,
        workloads=[text_workload(steps=1, output_tokens=1, prompt=(1, 2, 3))],
        warmup_steps=1,
        measure_steps=1,
    )[0]
    assert "cp4_rounds" not in other


def test_decode_counts_real_steps_and_keeps_cohort_until_window_completes():
    runner = BenchmarkRunner(Runner())
    engine = Engine(runner, max_running_requests=2, context_length=64)
    record = run_sweep(
        engine,
        [BenchCase(phase="decode", context_length=4, batch_size=2)],
        runner=runner,
        workloads=[text_workload(steps=3, output_tokens=decode_output_budget(warmup_steps=2, measure_steps=3, draft_tokens=0, overlap=False))],
        warmup_steps=2,
        measure_steps=3,
    )[0]
    assert record["measure_steps"] == 3
    assert record["committed_tokens"] == 6
    assert (
        record["measured_context_start_min"]
        == record["measured_context_start_max"]
        == 6
    )
    assert record["measured_context_end_min"] == record["measured_context_end_max"] == 9
    assert record["input_tokens"] == 0
    assert record["measured_accept_rate"] is None
    assert not engine.has_work()


def test_overlap_benchmark_defers_reduction_and_observes_harvested_positions():
    from test_engine_overlap import AsyncRunner

    class PipelinedRunner(AsyncRunner):
        vocab_size = 1024
        speculative_tokens = 2

        def __init__(self):
            super().__init__()
            self.harvested = 0

        def enqueue(self, plan, *, feedback=None):
            completion = super().enqueue(plan, feedback=feedback)
            completion.positions = torch.tensor(
                plan.positions.tolist() if feedback is None else feedback.positions
            )
            result = completion.result

            def harvest():
                rows = result()
                self.harvested += 1
                return rows

            completion.result = harvest
            return completion

    raw = PipelinedRunner()
    runner = BenchmarkRunner(raw)
    engine = Engine(runner, max_running_requests=2, context_length=512)
    reductions, synchronizations = [], []

    def reduce_step(value):
        reductions.append(raw.harvested)
        return value

    try:
        record = run_sweep(
            engine,
            [BenchCase(phase="decode", context_length=4, batch_size=2)],
            runner=runner,
            workloads=[text_workload(steps=3, output_tokens=decode_output_budget(warmup_steps=1, measure_steps=3, draft_tokens=2, overlap=True))],
            warmup_steps=1,
            measure_steps=3,
            synchronize=lambda: synchronizations.append(raw.harvested),
            reduce_step=reduce_step,
        )[0]
        assert record["committed_tokens"] == 12
        assert record["measured_context_start_min"] == 6
        assert record["measured_context_end_max"] == 12
        # GPU work must not progress in untimed per-step synchronization or
        # reduction calls. All measured reductions happen after all harvests.
        assert synchronizations == []
        assert reductions == [0, 4, 4, 4]  # Prefill, then the measured window.
        assert engine.overlap_stats[1] >= 3
        assert record["overlap_counts"] == {"enqueues": 3, "continuations": 3}
        assert not engine.has_work()
    finally:
        engine.close()
        raw.shutdown()


@pytest.mark.parametrize("batch_size", [1, 3])
def test_decode_trace_uses_live_full_cohort_without_changing_measurements(
    monkeypatch, batch_size
):
    clock = iter(range(1000))
    monkeypatch.setattr("resin.bench.time.perf_counter", lambda: next(clock))
    case = BenchCase(phase="decode", context_length=4, batch_size=batch_size)
    traces = []

    class GraphRunner(Runner):
        @property
        def cuda_graph_stats(self):
            count = sum(plan.phase == BatchPhase.DECODE for plan in self.plans)
            return {
                "decode": {
                    "replay_count": count,
                    "eager_fallback_count": 0,
                    "fallback_counts": {},
                }
            }

    def run(traced):
        raw = GraphRunner(drafts=4)
        runner = BenchmarkRunner(raw, accepted_drafts=4)
        # Reserve the prompt, prefill sample and five maximum-acceptance
        # steps: warmup, two measured, then two traced completions.
        engine = Engine(runner, max_running_requests=batch_size, context_length=30)

        def trace(actual_case, step):
            assert actual_case is case
            assert engine.has_work() and engine.next_phase() == BatchPhase.DECODE
            assert engine.active_request_count == batch_size
            assert len(raw.plans) == 4  # Prefill, warmup, then two measured steps.
            traced_step = step()
            assert list(raw.plans[-1].context_lengths) == [19] * batch_size
            assert traced_step["sequences"] == batch_size
            assert traced_step["committed_tokens"] == 5 * batch_size
            traces.append(traced_step)
            second = step()
            assert list(raw.plans[-1].context_lengths) == [24] * batch_size
            assert second["committed_tokens"] == 5 * batch_size

        completed = []

        def on_result(record):
            assert not engine.has_work()
            completed.append(record)

        records = run_sweep(
            engine,
            [case],
            runner=runner,
            workloads=[text_workload(steps=2, output_tokens=decode_output_budget(warmup_steps=1, measure_steps=2, draft_tokens=4, overlap=False, trace_passes=2 if traced else 0))],
            warmup_steps=1,
            measure_steps=2,
            trace_step=trace if traced else None,
            on_result=on_result,
        )
        assert not engine.has_work()
        assert completed == records
        assert len(raw.plans) == (6 if traced else 4)
        return records

    baseline, profiled = run(False), run(True)
    assert without_host(baseline) == without_host(profiled)
    record = profiled[0]
    assert record["step_seconds"] == [1, 1]
    assert record["graph_counts"]["decode.replay_count"] == 2
    assert record["committed_tokens"] == 10 * batch_size
    assert record["measured_accept_rate"] == 1.0
    assert record["measured_context_start_min"] == 9
    assert record["measured_context_end_max"] == 19
    assert len(traces) == 1


def test_prefill_trace_runs_two_fresh_complete_cohorts_outside_measurements(
    monkeypatch,
):
    monkeypatch.setattr("resin.bench.time.perf_counter", iter(range(1000)).__next__)
    traces = []

    def run(traced):
        raw = Runner(chunked=True)
        runner = BenchmarkRunner(raw)
        engine = Engine(
            runner, max_running_requests=2, context_length=64, prefix_cache=True
        )
        case = BenchCase(phase="prefill", context_length=7, batch_size=2)

        def trace(actual_case, run_pass):
            assert actual_case is case and not engine.has_work()
            for _ in range(2):
                first_plan = len(raw.plans)
                result = run_pass()
                assert not engine.has_work()
                assert result["input_tokens"] == 14
                assert result["steps"] > 1
                assert raw.plans[first_plan].context_lengths.tolist() == [0, 0]
                assert all(
                    plan.phase == BatchPhase.PREFILL for plan in raw.plans[first_plan:]
                )
                traces.append(result)

        records = run_sweep(
            engine,
            [case],
            runner=runner,
            workloads=[text_workload(steps=1, output_tokens=1)],
            warmup_steps=1,
            measure_steps=1,
            trace_step=trace if traced else None,
        )
        assert not engine.has_work()
        return records

    assert without_host(run(False)) == without_host(run(True))
    assert len(traces) == 2


def test_overlap_trace_has_two_full_completions_without_metric_collectives():
    from test_engine_overlap import AsyncRunner

    class PipelinedRunner(AsyncRunner):
        vocab_size = 1024
        speculative_tokens = 2

    raw = PipelinedRunner()
    runner = BenchmarkRunner(raw)
    engine = Engine(runner, max_running_requests=2, context_length=64)
    reductions, traces = [], []

    def reduce_step(value):
        reductions.append(value)
        return value

    def trace(case, run_pass):
        before = len(reductions)
        for _ in range(2):
            value = run_pass()
            assert value["sequences"] == 2
            assert value["committed_tokens"] == 4
            traces.append(value)
        assert len(reductions) == before

    try:
        record = run_sweep(
            engine,
            [BenchCase(phase="decode", context_length=4, batch_size=2)],
            runner=runner,
            workloads=[text_workload(steps=2, output_tokens=decode_output_budget(warmup_steps=1, measure_steps=2, draft_tokens=2, overlap=True, trace_passes=3))],
            warmup_steps=1,
            measure_steps=2,
            trace_step=trace,
            reduce_step=reduce_step,
        )[0]
        assert record["committed_tokens"] == 8
        assert len(traces) == 2
        assert not engine.has_work()
    finally:
        engine.close()
        raw.shutdown()


@pytest.mark.parametrize("context", [513, 560])
@pytest.mark.parametrize("warmup", [0, 3])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("drafts,accepted", [(0, 0), (3, 0), (3, 3)])
def test_decode_trace_submits_two_fresh_forwards_with_exact_context_headroom(
    monkeypatch, context, warmup, overlap, drafts, accepted
):
    class PipelinedRunner(Runner):
        def __init__(self):
            super().__init__(drafts=drafts)
            self.runner_config = RunnerConfig(
                cache_layout=CacheLayout(
                    parent_capacity=256, groups=[CacheGroupLayout(64)]
                ),
                cache_write_lookahead_tokens=drafts + 1 if drafts else 0,
            )

        def output(self, plan, feedback=None):
            tokens = plan.token_ids.tolist() if feedback is None else feedback.tokens
            positions = (
                plan.context_lengths.tolist()
                if feedback is None
                else feedback.positions
            )
            rows = [[token + i + 1 for i in range(accepted + 1)] for token in tokens]
            return forward_output(rows), SimpleNamespace(
                tokens=[row[-1] for row in rows],
                positions=[position + accepted + 1 for position in positions],
            )

        def forward(self, plan):
            self.plans.append(plan)
            if plan.phase == BatchPhase.PREFILL:
                return forward_output([2] * plan.num_sequences)
            return self.output(plan)[0]

        def enqueue(self, plan, *, feedback=None):
            self.plans.append(plan)
            output, next_feedback = self.output(plan, feedback)
            return SimpleNamespace(feedback=next_feedback, result=lambda: output)

    def run(traced):
        monkeypatch.setattr("resin.bench.time.perf_counter", iter(range(1000)).__next__)
        raw = PipelinedRunner()
        runner = BenchmarkRunner(raw)
        headroom = decode_output_budget(
            warmup_steps=warmup,
            measure_steps=2,
            draft_tokens=drafts,
            overlap=overlap,
            trace_passes=2 + int(overlap) if traced else 0,
            cache_write_lookahead_tokens=raw.runner_config.cache_write_lookahead_tokens,
        )
        engine = Engine(
            runner,
            max_running_requests=2,
            context_length=context + headroom,
            enable_overlap=overlap,
        )
        reductions = []

        def reduce_step(value):
            reductions.append(value)
            return value

        def trace(case, run_pass):
            before = len(raw.plans)
            before_reductions = len(reductions)
            for _ in range(2 + int(overlap)):
                result = run_pass()
                assert result["sequences"] == 2
                assert result["committed_tokens"] == 2 * (accepted + 1)
            # Counting completions alone misses a pre-profiler carry-in. These
            # are actual new forward/enqueue calls made inside the trace scope.
            assert len(raw.plans) - before >= 2
            assert len(reductions) == before_reductions

        try:
            record = run_sweep(
                engine,
                [BenchCase(phase="decode", context_length=context, batch_size=2)],
                runner=runner,
                workloads=[text_workload(steps=2, output_tokens=headroom)],
                warmup_steps=warmup,
                measure_steps=2,
                trace_step=trace if traced else None,
                reduce_step=reduce_step,
            )[0]
            assert not engine.has_work()
            return record
        finally:
            engine.close()

    baseline, traced = run(False), run(True)
    for field in (
        "step_seconds",
        "committed_tokens",
        "measure_steps",
        "measured_context_start_min",
        "measured_context_end_max",
    ):
        assert baseline[field] == traced[field]


@pytest.mark.parametrize("traced", [False, True])
def test_zero_measure_steps_fail_before_any_work_or_tracing(traced):
    raw = Runner()
    runner = BenchmarkRunner(raw)
    engine = Engine(runner)
    traces = []
    try:
        with pytest.raises(ValueError, match="measure_steps must be an integer >= 1"):
            run_sweep(
                engine,
                [BenchCase(phase="decode", context_length=4, batch_size=1)],
                runner=runner,
                workloads=[text_workload(steps=0, output_tokens=8)],
                warmup_steps=0,
                measure_steps=0,
                trace_step=(lambda *args: traces.append(args)) if traced else None,
            )
        assert not raw.plans and not traces and not engine.has_work()
    finally:
        engine.close()


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_trace_failure_cleans_up_requests(phase):
    runner = BenchmarkRunner(Runner(drafts=4), accepted_drafts=0)
    engine = Engine(runner, max_running_requests=2, context_length=64)
    completed = []

    def failing_trace(case, run_pass):
        assert case.phase == phase
        run_pass()
        if phase == "decode":
            assert engine.has_work()
        raise RuntimeError("trace export failed")

    with pytest.raises(RuntimeError, match="trace export failed"):
        run_sweep(
            engine,
            [BenchCase(phase=phase, context_length=4, batch_size=2)],
            runner=runner,
            workloads=[text_workload(steps=1, output_tokens=decode_output_budget(warmup_steps=0, measure_steps=1, draft_tokens=4, overlap=True))],
            warmup_steps=0,
            measure_steps=1,
            trace_step=failing_trace,
            on_result=completed.append,
        )
    assert not completed
    assert not engine.has_work()
    assert engine.active_request_count == 0


@pytest.mark.parametrize("accepted", [0, 3, 4])
def test_fixed_acceptance_changes_engine_commit_and_model_rollback_depth(accepted):
    raw = Runner(drafts=4)
    runner = BenchmarkRunner(raw, accepted_drafts=accepted)
    engine = Engine(runner, max_running_requests=2, context_length=128)
    record = run_sweep(
        engine,
        [BenchCase(phase="decode", context_length=4, batch_size=2)],
        runner=runner,
        workloads=[text_workload(steps=2, output_tokens=decode_output_budget(warmup_steps=1, measure_steps=2, draft_tokens=4, overlap=True))],
        warmup_steps=1,
        measure_steps=2,
    )[0]
    assert record["committed_tokens"] == 2 * 2 * (accepted + 1)
    assert record["measured_accept_rate"] == accepted / 4
    # THE RECORD CARRIES THE COUNTS ITS RATE IS A RATIO OF, so the rate can be re-derived from the same record
    # rather than reconstructed by hand: 2 rows a step over 2 measured steps, each step drafting the full width
    # of 4 and accepting `accepted` of them.
    assert record["accepted_drafts"] == accepted * 2 * 2, "the measured count, not the override"
    assert record["drafts_total"] == 4 * 2 * 2
    assert record["verify_steps"] == 2
    assert record["benchmark_accepted_drafts"] == accepted, "the override, under the crate's own name"
    assert record["measured_accept_rate"] == (
        record["accepted_drafts"] / record["drafts_total"]
    )
    assert record["measured_context_start_min"] == 4 + accepted + 1
    assert record["measured_context_end_max"] == 4 + 3 * (accepted + 1)
    assert raw.processed_counts == [[accepted + 1] * 2] * 3
    decode = [p for p in raw.plans if p.phase == BatchPhase.DECODE]
    assert [list(p.context_lengths) for p in decode] == [
        [4 + step * (accepted + 1)] * 2 for step in range(3)
    ]


def test_the_accept_rate_is_checkable_from_the_counts_in_the_same_record():
    """A DERIVED NUMBER WITH ABSENT INPUTS IS NOT A NUMBER. The record carried `measured_accept_rate` and
    `draft_tokens` (the CONFIGURATION, 3) while `accepted_drafts` held the benchmark's override, which is null
    unless `--accepted-drafts` was given. So `measured_accept_rate 0.3333` beside `committed_tokens 375` over
    `measure_steps 300` had to be reconciled by hand -- `accepted = 375 - 300 = 75`, `drafts = 3v`,
    `75/(3v) = 1/3`, `v = 75` verify steps -- which is a derivation a reader must trust, not a check they can
    run. `draft_counts` is what makes it a check.

    THE IDENTITY IS PINNED ON THE SHAPE IT HOLDS FOR and its boundary is pinned too: a plain step commits one
    token a row, a verify step one plus its accepted drafts, so `accepted == committed - rows` where every row
    commits -- and it is FALSE where a row commits nothing, because a terminal or refused row is still a row and
    commits zero. Asserting the general case would be the false generality this project keeps paying for.
    """
    from resin.bench import draft_counts

    # 75 verify steps of 3 drafts each, each accepting exactly 1, plus 225 plain steps: the shape that produced
    # `measured_accept_rate 0.3333` and `committed_tokens 375 / 300 steps` in the record that started this.
    samples = [
        {"drafts": 3, "accepted": 1, "committed_tokens": 2, "sequences": 1}
        for _ in range(75)
    ] + [
        {"drafts": 0, "accepted": 0, "committed_tokens": 1, "sequences": 1}
        for _ in range(225)
    ]
    counts = draft_counts(samples)
    assert counts == {"drafts_total": 225, "accepted_total": 75, "verify_steps": 75}
    # the rate reproduces from the counts alone, which is the whole point
    assert counts["accepted_total"] / counts["drafts_total"] == pytest.approx(1 / 3)
    # and the identity, on this shape: every row commits -- 75 verify steps of 2 tokens plus 225 plain of 1
    committed = sum(s["committed_tokens"] for s in samples)
    rows = sum(s["sequences"] for s in samples)
    assert committed == 375 and rows == 300
    assert counts["accepted_total"] == committed - rows == 75
    # IT DOES NOT HOLD WHERE A ROW COMMITS NOTHING: a terminal row is still a row and commits zero, so the
    # identity would read `accepted = -1`. Pinned so nobody asserts the general case later.
    terminal = [{"drafts": 0, "accepted": 0, "committed_tokens": 0, "sequences": 1}]
    assert (
        sum(s["committed_tokens"] for s in terminal)
        - sum(s["sequences"] for s in terminal)
        == -1
    )
    # a step that drafted nothing is not a verify step, and 0/0 stays undefined rather than becoming a rate
    assert draft_counts([]) == {"drafts_total": 0, "accepted_total": 0, "verify_steps": 0}


def test_graph_counters_exclude_prefill_and_decode_warmup():
    class GraphRunner(Runner):
        def __init__(self):
            super().__init__()
            self.replays = {"decode": 0, "prefill": 0}

        @property
        def cuda_graph_stats(self):
            return {
                mode: {
                    "replay_count": count,
                    "eager_fallback_count": count,
                    "fallback_counts": {"test": count},
                }
                for mode, count in self.replays.items()
            }

        def forward(self, plan):
            self.replays[
                "prefill" if plan.phase == BatchPhase.PREFILL else "decode"
            ] += 1
            return super().forward(plan)

    runner = BenchmarkRunner(GraphRunner())
    record = run_sweep(
        Engine(runner, context_length=64),
        [BenchCase(phase="decode", context_length=4, batch_size=1)],
        runner=runner,
        workloads=[text_workload(steps=3, output_tokens=decode_output_budget(warmup_steps=2, measure_steps=3, draft_tokens=0, overlap=True))],
        warmup_steps=2,
        measure_steps=3,
    )[0]
    assert record["graph_counts"] == {
        f"{mode}.{name}": 3 if mode == "decode" else 0
        for mode in ("decode", "prefill")
        for name in ("replay_count", "eager_fallback_count", "fallback.test")
    }


def test_benchmark_graph_counts_avoid_diagnostic_catalogs():
    class GraphRunner(Runner):
        def __init__(self):
            super().__init__()
            self.replays = 0

        @property
        def cuda_graph_counts(self):
            return {
                "decode": {
                    "replay_count": self.replays,
                    "eager_fallback_count": 0,
                    "fallback_counts": {},
                }
            }

        @property
        def cuda_graph_stats(self):
            raise AssertionError("benchmark rebuilt per-shape graph diagnostics")

        def forward(self, plan):
            if plan.phase == BatchPhase.DECODE:
                self.replays += 1
            return super().forward(plan)

    runner = BenchmarkRunner(GraphRunner())
    record = run_sweep(
        Engine(runner, context_length=64),
        [BenchCase(phase="decode", context_length=4, batch_size=1)],
        runner=runner,
        workloads=[text_workload(steps=3, output_tokens=decode_output_budget(warmup_steps=2, measure_steps=3, draft_tokens=0, overlap=True))],
        warmup_steps=2,
        measure_steps=3,
    )[0]
    assert record["graph_counts"] == {
        "decode.replay_count": 3,
        "decode.eager_fallback_count": 0,
    }


def test_partial_admission_is_canceled_on_failure():
    class EngineAdapter:
        def __init__(self, runner):
            self.local = Engine(runner, max_running_requests=2, context_length=64)
            self.calls = 0

        def submit(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise ValueError("admission failed")
            return self.local.submit(*args, **kwargs)

        def cancel(self, lease):
            return self.local.cancel(lease)

    runner = BenchmarkRunner(Runner())
    engine = EngineAdapter(runner)
    with pytest.raises(ValueError, match="admission failed"):
        run_sweep(
            engine,
            [BenchCase(phase="prefill", context_length=4, batch_size=2)],
            runner=runner,
            workloads=[text_workload(steps=1, output_tokens=1)],
            warmup_steps=0,
            measure_steps=1,
        )
    assert not engine.local.has_work()


@pytest.mark.parametrize(
    "drafts,targets", [([[1, 2]], [[3, 4, 5]]), ([[1, 2, 3]], [[4]])]
)
def test_fixed_acceptance_retains_shape_validation_without_updating_stats(
    drafts, targets
):
    stats = SpeculativeStats(4, benchmark_accepted_drafts=3)
    with pytest.raises(ValueError):
        stats.accept(drafts, targets)
    assert stats.blocks == stats.drafts == stats.accepted == stats.emitted == 0


def test_rejects_unsupported_or_incomplete_measurements():
    assert BenchmarkRunner(Runner(), accepted_drafts=0).accepted_drafts == 0
    with pytest.raises(ValueError, match="balanced experts"):
        BenchmarkRunner(Runner(), balanced_experts=True)
    for kwargs in ({"accepted_drafts": -1}, {"accepted_drafts": 5}):
        with pytest.raises(ValueError, match="accepted_drafts"):
            BenchmarkRunner(Runner(drafts=4), **kwargs)
    runner = BenchmarkRunner(Runner())
    engine = Engine(runner, max_running_requests=1, context_length=16)
    case = BenchCase(phase="decode", context_length=10, batch_size=1)
    with pytest.raises(ValueError, match="cannot fit the text output"):
        run_sweep(engine, [case], runner=runner, workloads=[text_workload(steps=20, output_tokens=27)])
    assert not engine.has_work()
    with pytest.raises(ValueError, match="reducer"):
        run_sweep(
            engine, [case], runner=runner, workloads=[text_workload(steps=20, output_tokens=27)], gpu_count=2, attn_dp=2
        )
    with pytest.raises(RuntimeError, match="BenchmarkRunner"):
        run_sweep(
            Engine(Runner(), context_length=64),
            [case],
            runner=runner,
            workloads=[text_workload(steps=1, output_tokens=8)],
            warmup_steps=0,
            measure_steps=1,
        )


def test_driver_reduction_uses_slowest_time_and_unique_replica_totals():
    from types import SimpleNamespace

    class Distributed:
        @staticmethod
        def all_gather_object(values, local, *, group):
            values[:] = [
                local,
                {
                    **local,
                    "seconds": 2 * local["seconds"],
                    "device_phase_ms": {
                        key: 2 * value
                        for key, value in local["device_phase_ms"].items()
                    },
                },
            ]

    groups = SimpleNamespace(
        drivers=SimpleNamespace(size=2, handle=object()), distributed=Distributed()
    )
    reduced = distributed_reducer(groups)(
        {
            "seconds": 0.1,
            "device_phase_ms": {
                "draft": 5.0,
                "target_verify": 15.0,
                "device_total": 20.0,
            },
            "input_tokens": 4,
            "committed_tokens": 2,
            "overlap_counts": {"enqueues": 3, "continuations": 2},
            "drafts": 4,
            "accepted": 3,
            "sequences": 2,
            "context_start_min": 3,
            "context_start_max": 4,
            "context_end_min": 4,
            "context_end_max": 5,
        }
    )
    assert reduced == {
        "seconds": 0.2,
        "device_phase_ms": {"draft": 10.0, "target_verify": 30.0, "device_total": 40.0},
        "replica_sequences": [2, 2],
        "input_tokens": 8,
        "committed_tokens": 4,
        "drafts": 8,
        "accepted": 6,
        "sequences": 4,
        "graph_counts": {},
        "overlap_counts": {"enqueues": 6, "continuations": 4},
        "context_start_min": 3,
        "context_start_max": 4,
        "context_end_min": 4,
        "context_end_max": 5,
    }


def test_completed_case_is_saved_before_later_failure_and_requests_are_cleaned(
    tmp_path, capsys
):
    import json

    from scripts.bench import _result_callback

    runner = BenchmarkRunner(Runner())

    class FailingAdmission:
        def __init__(self):
            self.local = Engine(runner, max_running_requests=2, context_length=64)
            self.calls = 0

        def __getattr__(self, name):
            return getattr(self.local, name)

        def submit(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 3:
                raise ValueError("second case admission failed")
            return self.local.submit(*args, **kwargs)

    engine = FailingAdmission()
    output = tmp_path / "results.json"
    save = _result_callback(output)
    completed = []

    def on_result(record):
        # Decode leases have been canceled before user I/O begins.
        assert not engine.local.has_work()
        save(record)
        completed.append(record)

    with pytest.raises(ValueError, match="second case admission failed"):
        run_sweep(
            engine,
            [
                BenchCase(phase="decode", context_length=4, batch_size=1),
                BenchCase(phase="prefill", context_length=8, batch_size=2),
            ],
            runner=runner,
            workloads=[text_workload(steps=2, output_tokens=decode_output_budget(warmup_steps=0, measure_steps=2, draft_tokens=0, overlap=True))],
            warmup_steps=0,
            measure_steps=2,
            on_result=on_result,
        )
    assert len(completed) == 1
    assert json.loads(output.read_text()) == completed
    assert not output.with_suffix(".json.tmp").exists()
    assert not engine.local.has_work()
    point, error = capsys.readouterr().out.strip().splitlines()
    assert point.startswith("[bench-result] ")
    assert json.loads(point.split(" ", 1)[1]) == completed[0]
    assert error.startswith("[bench-error] ")
    assert "second case admission failed" in json.loads(error.split(" ", 1)[1])["error"]


def test_decode_reports_when_cache_admission_only_fits_part_of_the_cohort(capsys):
    import json

    raw = Runner()
    raw.runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=4, groups=[CacheGroupLayout(4)])
    )
    runner = BenchmarkRunner(raw)
    engine = Engine(runner, max_running_requests=4, context_length=64)
    with pytest.raises(RuntimeError, match="scheduled_global=2, expected_global=4"):
        run_sweep(
            engine,
            [BenchCase(phase="decode", context_length=4, batch_size=4)],
            runner=runner,
            workloads=[text_workload(steps=1, output_tokens=decode_output_budget(warmup_steps=0, measure_steps=1, draft_tokens=0, overlap=True))],
            warmup_steps=0,
            measure_steps=1,
        )
    line = capsys.readouterr().out.strip()
    assert line.startswith("[bench-error] ")
    diagnostic = json.loads(line.split(" ", 1)[1])
    assert diagnostic["observation"]["sequences"] == 2
    assert diagnostic["cache"]["cache_parent_capacity"] == 4
    assert diagnostic["cache"]["ready_request_count"] == 4
    assert diagnostic["cache"]["active_request_count"] == 4
    assert not engine.has_work()


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_shared_prefix_is_seeded_once_and_forks_real_pages_for_private_work(phase):
    raw = Runner()
    raw.runner_config = RunnerConfig(
        cache_layout=CacheLayout(
            parent_capacity=4 if phase == "prefill" else 64,
            groups=[CacheGroupLayout(4)],
        ),
        continuation_prefill=True,
        prefill_chunk_size=4,
        max_batch_tokens=8,
    )
    runner = BenchmarkRunner(raw)
    engine = Engine(
        runner, max_running_requests=2, context_length=64, prefix_cache=True
    )
    record = run_sweep(
        engine,
        [
            BenchCase(
                phase=phase, context_length=12, batch_size=2, shared_prefix_tokens=8
            )
        ],
        runner=runner,
        workloads=[text_workload(steps=1, output_tokens=decode_output_budget(warmup_steps=1, measure_steps=1, draft_tokens=0, overlap=True), prompt=(10,))],
        warmup_steps=1,
        measure_steps=1,
    )[0]
    assert (
        record["shared_prefix_tokens"]
        == record["cached_tokens_min"]
        == record["cached_tokens_max"]
        == 8
    )
    assert record["private_prompt_tokens"] == 4
    if phase == "prefill":
        assert record["input_tokens"] == record["prefill_tokens"] == 8
        assert record["measured_context_start_min"] == 8
        assert record["measured_context_end_max"] == 12
    else:
        assert record["measured_context_start_min"] == 13
        assert record["measured_context_end_max"] == 14
    # Two seed chunks, followed only by private suffixes on all later prefill rows.
    prefills = [plan for plan in raw.plans if plan.phase == BatchPhase.PREFILL]
    assert [plan.context_lengths.tolist() for plan in prefills[:2]] == [[0], [4]]
    assert all(plan.context_lengths.tolist() == [8, 8] for plan in prefills[2:])
    group = prefills[2].cache_groups[0]
    first, second = group.block_slab_ids[:3], group.block_slab_ids[3:]
    assert first[:2].tolist() == second[:2].tolist()  # Shared physical parents.
    assert first[2] != second[2]  # Private suffixes own distinct parents.
    assert not engine.has_work() and engine.cache_occupied_block_count == 0


def test_shared_prefix_requires_real_enabled_cache_and_exact_checkpoint_reuse():
    raw = Runner()
    raw.runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=64, groups=[CacheGroupLayout(4)]),
        continuation_prefill=True,
    )
    runner = BenchmarkRunner(raw)
    case = BenchCase(
        phase="prefill", context_length=12, batch_size=2, shared_prefix_tokens=7
    )
    for enabled, error in ((False, "require Engine"), (True, "requested=7, cached=4")):
        engine = Engine(
            runner, max_running_requests=2, context_length=64, prefix_cache=enabled
        )
        with pytest.raises(ValueError, match=error):
            run_sweep(
                engine,
                [case],
                runner=runner,
                workloads=[text_workload(steps=1, output_tokens=1)],
                warmup_steps=0,
                measure_steps=1,
            )
        assert not engine.has_work()
