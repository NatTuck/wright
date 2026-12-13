from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from output_helpers import forward_output

from resin import (
    BatchPhase,
    BatchPlan,
    CacheGroupLayout,
    CacheLayout,
    ForwardOutput,
    Parallelism,
    ResourceBinding,
    RunnerConfig,
    SamplingParams,
)
from resin.backend.distributed import (
    DistributedEngine,
    DistributedExecutionError,
    DistributedWorker,
)
from resin.backend.step_transport import GlooStepTransport
from resin.backend.topology import ParallelGroups, ParallelismCapabilities


@dataclass
class LocalRunner:
    forward: Callable[[BatchPlan], ForwardOutput]
    runner_config: RunnerConfig = field(default_factory=RunnerConfig)
    bind_resources: Callable[[ResourceBinding], None] = lambda _: None
    release: Callable[[list[int]], None] = lambda _: None


class CollectiveRunner:
    """CPU reference execution: context shards → EP route/combine → TP/CP sums."""

    def __init__(self, groups, case):
        self.groups, self.case = groups, case
        self.calls, self.released, self.bindings = [], [], []
        self.runner_config = RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=64, groups=[CacheGroupLayout(2)]),
            max_batch_tokens=4,
            prefill_chunk_size=2,
            continuation_prefill=case != "prepare_failure",
        )

    def bind_resources(self, binding):
        self.bindings.append(binding.cache_pool_id)

    def release(self, ids):
        if self.case == "release_failure" and self.groups.rank == 1:
            raise RuntimeError("injected release failure")
        self.released.extend(map(int, ids))

    def validate_distributed(self, plan, context):
        if self.case == "preflight_failure" and self.groups.rank == 1:
            raise ValueError("injected preflight failure")
        assert context.placeholder == (plan is None)
        if plan is not None:
            assert plan.phase == context.phase
            assert plan.num_sequences <= context.max_num_sequences
            assert len(plan.token_ids) <= context.max_num_tokens
        if self.case == "normal":
            return context.step_id, plan

    def forward_distributed(self, plan, context, *, prepared=None):
        if self.case == "normal":
            assert prepared is not None
            assert prepared[0] == context.step_id and prepared[1] is plan
        else:
            assert prepared is None
        groups = self.groups
        _, cp, _, tp = groups.topology.coordinates(groups.rank)
        prefill = context.phase == BatchPhase.PREFILL
        offset, stride = (cp, groups.topology.cp) if prefill else (0, 1)
        tokens, rows = [], []
        if plan is not None:
            for row, (start, end) in enumerate(
                zip(plan.token_indptr[:-1], plan.token_indptr[1:], strict=True)
            ):
                for position in range(int(start) + offset, int(end), stride):
                    tokens.append(int(plan.token_ids[position]))
                    rows.append(row)
        # Real variable-size expert exchange, including completely empty senders.
        order = sorted(
            range(len(tokens)), key=lambda index: tokens[index] % groups.ep.size
        )
        counts = torch.tensor(
            [
                sum(token % groups.ep.size == expert for token in tokens)
                for expert in range(groups.ep.size)
            ],
            dtype=torch.int64,
        )
        received_counts = torch.empty_like(counts)
        dist.all_to_all_single(received_counts, counts, group=groups.ep.handle)
        incoming = torch.empty(int(received_counts.sum()), dtype=torch.int64)
        outgoing = torch.tensor([tokens[index] for index in order], dtype=torch.int64)
        dist.all_to_all_single(
            incoming,
            outgoing,
            received_counts.tolist(),
            counts.tolist(),
            group=groups.ep.handle,
        )
        processed = incoming * 2 + groups.ep.local_rank + 1
        returned = torch.empty_like(outgoing)
        dist.all_to_all_single(
            returned,
            processed,
            counts.tolist(),
            received_counts.tolist(),
            group=groups.ep.handle,
        )
        contributions = torch.zeros(max(context.num_sequences, 1), dtype=torch.int64)
        for index, value in zip(order, returned.tolist(), strict=True):
            contributions[rows[index]] += value * (tp + 1)
        dist.all_reduce(contributions, group=groups.attn_tp.handle)
        if prefill:
            dist.all_reduce(contributions, group=groups.cp.handle)
        replicated = [None] * groups.attn_replication.size
        dist.all_gather_object(
            replicated, contributions.tolist(), group=groups.attn_replication.handle
        )
        assert all(value == replicated[0] for value in replicated)
        dist.barrier(group=groups.expert_tp.handle)
        self.calls.append(
            {
                "step": context.step_id,
                "phase": str(context.phase),
                "placeholder": context.placeholder,
                "rows": context.num_sequences,
                "max_rows": context.max_num_sequences,
            }
        )
        if self.case == "forward_failure" and groups.rank == 1:
            raise RuntimeError("injected forward failure")
        if plan is None:
            return None
        expected = [
            sum(
                2 * int(token) + int(token) % groups.ep.size + 1
                for token in plan.token_ids[start:end]
            )
            * (groups.attn_tp.size * (groups.attn_tp.size + 1) // 2)
            % 127
            for start, end in zip(
                plan.token_indptr[:-1], plan.token_indptr[1:], strict=True
            )
        ]
        output = (contributions[: plan.num_sequences] % 127).numpy().astype(np.uint32)
        np.testing.assert_array_equal(output, expected)
        if self.case == "malformed_output" and groups.rank == 0:
            # Deliberately violate the native-only completed-result contract.
            return [[] for _ in output]
        # Exercise the same array handoff while coordinator metadata remains separate.
        scores = np.full(len(output), -0.25, np.float32)
        return ForwardOutput(
            token_ids=output,
            token_indptr=np.arange(len(output) + 1, dtype=np.uint32),
            logprobs=scores,
            top_indptr=np.arange(0, 2 * len(output) + 1, 2, dtype=np.uint32),
            top_token_ids=np.repeat(output, 2),
            top_logprobs=np.tile(np.array([-0.25, -2.0], np.float32), len(output)),
        )


def test_a_step_failure_captures_this_ranks_diag_and_never_masks_it():
    """THE FAILURE PATH'S EVIDENCE. A stalled collective is a property of the GROUP, but the deadline path writes a
    diag only on the rank whose gate expires -- the ranks that were merely ahead are killed by the launcher before
    their own deadlines fire, so a four-rank stall produced ONE file and the error's own advice ("compare the ranks'
    collective counts") could not be followed. Every rank that sees a step failure now writes its own, and a capture
    that fails must never mask the failure it documents."""
    from types import SimpleNamespace

    captured = []

    class Device:
        def diag_capture(self, reason):
            captured.append(reason)
            return True

    worker = object.__new__(DistributedWorker)
    worker.runner = SimpleNamespace(device=Device())
    worker.groups = SimpleNamespace(rank=2)
    worker._capture_diag("collective 3120 (all_gather) pending after 60 s")
    assert len(captured) == 1
    # the reason names the rank and the collective, which is what a cross-rank comparison needs
    assert "rank 2" in captured[0] and "collective 3120" in captured[0]
    # a runner with no device, or a device that offers no capture, is tolerated
    worker.runner = SimpleNamespace()
    worker._capture_diag("x")
    worker.runner = SimpleNamespace(device=object())
    worker._capture_diag("x")
    # and a capture that raises is swallowed: the failure it documents is what must surface
    class Broken:
        def diag_capture(self, reason):
            raise RuntimeError("no file")

    worker.runner = SimpleNamespace(device=Broken())
    worker._capture_diag("x")
    assert len(captured) == 1


def test_the_capture_is_on_the_failure_path_only():
    """Instrument-only: the capture must not run on the success path. Both call sites in `distributed.py` sit inside
    an `except` branch, so a healthy step pays nothing."""
    from pathlib import Path

    lines = Path("resin/backend/distributed.py").read_text().splitlines()
    sites = [
        at
        for at, line in enumerate(lines)
        if "_capture_diag(" in line and "def " not in line
    ]
    assert len(sites) == 2, sites
    for at in sites:
        window = [line.strip() for line in lines[max(0, at - 12) : at]]
        assert any(line.startswith("except ") for line in window), (
            f"the capture at line {at + 1} is not inside an except branch: {window}"
        )


def _run_case(groups, case, transport=None):
    runner = CollectiveRunner(groups, case)
    worker = DistributedWorker(runner, groups, transport=transport)
    request_results, failed, local_poisoned = [], False, False
    if not groups.is_driver:
        try:
            worker.serve()
        except DistributedExecutionError as exc:
            assert "injected" in str(exc) or case in (
                "prepare_failure",
                "malformed_output",
                "initialize_failure",
                "serialize_failure",
            )
            failed = True
    else:
        options = (
            {"max_running_requests": 0}
            if case == "initialize_failure" and groups.rank == 0
            else {"max_running_requests": 2}
        )
        try:
            engine = DistributedEngine(worker, **options)
        except DistributedExecutionError:
            assert case == "initialize_failure"
            failed = True
        else:
            dp = groups.topology.coordinates(groups.rank)[0]
            requests = []
            if case == "normal":
                if dp == 0:
                    requests = [
                        engine.submit(
                            [1, 2, 3, 4, 5],
                            sampling_params=SamplingParams(
                                max_output_tokens=3, top_logprobs=2
                            ),
                        ),
                        engine.submit(
                            [6], sampling_params=SamplingParams(max_output_tokens=2)
                        ),
                    ]
            else:
                requests = [
                    engine.submit(
                        [1, 2, 3] if case == "prepare_failure" and dp == 0 else [7],
                        sampling_params=SamplingParams(max_output_tokens=1),
                    )
                ]
            if case == "serialize_failure" and dp == 0:
                engine.cancel(requests.pop())
                requests.append(
                    engine.submit(
                        [7],
                        sampling_params=SamplingParams(max_output_tokens=1),
                        media=SimpleNamespace(
                            token_ids=(7,),
                            cache_key=(1,),
                            token_spans=(),
                            injected=lambda: None,
                        ),
                    )
                )
            steps = 0
            try:
                while engine.has_work():
                    events = engine.step()
                    steps += 1
                    assert steps < 30
                    for event in events:
                        if event.logprobs is not None:
                            assert event.logprobs.logprob == -0.25
                    if case == "normal" and steps == 1 and dp == 1:
                        requests.append(
                            engine.submit(
                                [11],
                                sampling_params=SamplingParams(max_output_tokens=3),
                            )
                        )
                    if case == "normal" and steps == 2 and dp == 0:
                        cancelled = engine.submit(
                            [21], sampling_params=SamplingParams(max_output_tokens=2)
                        )
                        assert (
                            engine.cancel(cancelled) and cancelled.take_result() == []
                        )
                assert engine.step() == []
                request_results = [request.take_result() for request in requests]
            except DistributedExecutionError:
                failed = True
                assert engine.poisoned
                local_poisoned = engine.local.poisoned
                if case in ("preflight_failure", "forward_failure"):
                    assert engine.local.cache_occupied_block_count is not None
                    assert engine.local.cache_occupied_block_count > 0
                with pytest.raises(DistributedExecutionError):
                    engine.step()
            finally:
                try:
                    engine.close()
                except DistributedExecutionError:
                    assert failed
                assert engine.closed
                if not failed:
                    assert engine.local.cache_free_parent_count == 64
    assert failed == (case != "normal")
    return {
        "calls": runner.calls,
        "bindings": runner.bindings,
        "released": runner.released,
        "failed": failed,
        "local_poisoned": local_poisoned,
        "results": request_results,
    }


def _shared_experts_case(groups):
    runner = CollectiveRunner(groups, "normal")
    worker = DistributedWorker(runner, groups)
    if groups.is_driver:
        engine = DistributedEngine(worker)
        dp = groups.topology.coordinates(groups.rank)[0]
        request = engine.submit(
            [7], sampling_params=SamplingParams(max_output_tokens=dp * 3 + 1)
        )
        while engine.has_work():
            engine.step()
        assert len(request.take_result()) == dp * 3 + 1
        engine.close()
    else:
        worker.serve()
    return runner.calls


def _tensor_only_case(groups, transport=None):
    class ForwardOnly:
        calls = 0

        def forward(self, plan):
            self.calls += 1
            values = torch.tensor(
                [int(plan.token_ids[end - 1]) for end in plan.token_indptr[1:]],
                dtype=torch.int64,
            )
            values *= groups.attn_tp.local_rank + 1
            dist.all_reduce(values, group=groups.attn_tp.handle)
            return forward_output((values % 127).tolist())

    runner = ForwardOnly()
    worker = DistributedWorker(runner, groups, transport=transport)
    if groups.is_driver:
        engine = DistributedEngine(worker)
        request = engine.submit(
            [2], sampling_params=SamplingParams(max_output_tokens=3)
        )
        while engine.has_work():
            engine.step()
        expected, value = [], 2
        for _ in range(3):
            value = value * (groups.attn_tp.size * (groups.attn_tp.size + 1) // 2) % 127
            expected.append(value)
        assert request.take_result() == expected
        engine.close()
    else:
        worker.serve()
    return runner.calls


def _distributed_process(rank, world_size, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    with pytest.raises(ValueError, match="agree"):
        ParallelGroups.create(
            Parallelism(world_size=8, attn_tp=8)
            if rank == 0
            else Parallelism(world_size=8, cp=2, attn_dp=2, attn_tp=2, ep=4),
            device_backend="gloo",
        )
    with pytest.raises(ValueError, match="world size"):
        ParallelGroups.create(Parallelism(world_size=4), device_backend="gloo")
    groups = ParallelGroups.create(
        Parallelism(world_size=8, cp=2, attn_dp=2, attn_tp=2, ep=4),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    with pytest.raises(DistributedExecutionError, match="forward_distributed"):
        DistributedWorker(LocalRunner(forward=lambda plan: forward_output([1])), groups)
    unsupported = CollectiveRunner(groups, "normal")
    setattr(unsupported, "parallelism_capabilities", ParallelismCapabilities())
    with pytest.raises(DistributedExecutionError, match="does not support attn_dp"):
        DistributedWorker(unsupported, groups)
    divergent = CollectiveRunner(groups, "normal")
    if rank == 1:
        divergent.runner_config = RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=63, groups=[CacheGroupLayout(2)]),
            max_batch_tokens=4,
            prefill_chunk_size=2,
            continuation_prefill=True,
        )
    with pytest.raises(DistributedExecutionError, match="configurations must agree"):
        DistributedWorker(divergent, groups)
    for lookaheads in ((0, 2), (2, 5)):
        divergent = CollectiveRunner(groups, "normal")
        divergent.runner_config = RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=64, groups=[CacheGroupLayout(2)]),
            cache_write_lookahead_tokens=lookaheads[
                groups.topology.coordinates(rank)[0]
            ],
        )
        with pytest.raises(DistributedExecutionError, match="lookahead must agree"):
            DistributedWorker(divergent, groups)
        assert divergent.calls == []

    # Attention-DP replicas keep independent cache capacities and scheduling
    # limits; only the collective decode protocol must match across them.
    independent = CollectiveRunner(groups, "normal")
    replica = groups.topology.coordinates(rank)[0]
    independent.runner_config = RunnerConfig(
        cache_layout=CacheLayout(
            parent_capacity=64 + replica, groups=[CacheGroupLayout(2)]
        ),
        max_batch_tokens=4 + replica,
        prefill_chunk_size=2 + replica,
        continuation_prefill=bool(replica),
        cache_write_lookahead_tokens=2,
    )
    DistributedWorker(independent, groups)
    records = {}
    try:
        for case in (
            "normal",
            "preflight_failure",
            "forward_failure",
            "malformed_output",
            "release_failure",
            "prepare_failure",
            "initialize_failure",
            "serialize_failure",
        ):
            records[case] = _run_case(groups, case)
            dist.barrier()
    finally:
        groups.close()
    shared = ParallelGroups.create(
        Parallelism(world_size=8, cp=2, attn_dp=2, attn_tp=2),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    try:
        records["shared_experts"] = _shared_experts_case(shared)
        dist.barrier()
    finally:
        shared.close()
    tensor_only = ParallelGroups.create(
        Parallelism(world_size=8, attn_tp=8),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    try:
        records["tensor_only_steps"] = _tensor_only_case(tensor_only)
        dist.barrier()
    finally:
        tensor_only.close()
    overlap = ParallelGroups.create(
        Parallelism(world_size=8, ep=8, attn_dp=4, attn_tp=2),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    try:
        records["overlap"] = _run_case(overlap, "normal")
        dist.barrier()
    finally:
        overlap.close()
    replicated = ParallelGroups.create(
        Parallelism(world_size=8, ep=4, attn_dp=2, cp=2),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    try:
        records["replicated_attention"] = _run_case(replicated, "normal")
        dist.barrier()
    finally:
        replicated.close()
        dist.destroy_process_group()
    Path(directory, f"{rank}.json").write_text(json.dumps(records))


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_real_tp_cp_ep_and_attn_dp_processes(tmp_path):
    world_size = 8
    process = mp.start_processes(
        _distributed_process,
        args=(world_size, f"file://{tmp_path / 'rendezvous'}", str(tmp_path)),
        nprocs=world_size,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 110
    try:
        while not process.join(timeout=1):
            if time.monotonic() > deadline:
                # ty misbinds pytest's decorated helper and drops its reason parameter.
                pytest.fail(
                    "distributed prototype did not shut down within 110 seconds"  # ty: ignore[invalid-argument-type]
                )
    finally:
        for child in process.processes:
            if child.is_alive():
                child.terminate()
        for child in process.processes:
            child.join(timeout=5)
    records = [
        json.loads((tmp_path / f"{rank}.json").read_text())
        for rank in range(world_size)
    ]
    calls = [record["normal"]["calls"] for record in records]
    phases = [(call["step"], call["phase"]) for call in calls[0]]
    assert all(
        [(call["step"], call["phase"]) for call in rank_calls] == phases
        for rank_calls in calls
    )
    assert any(call["placeholder"] for call in calls[0])
    assert any(call["placeholder"] for call in calls[4])
    assert list(map(len, records[0]["normal"]["results"])) == [3, 2]
    assert list(map(len, records[4]["normal"]["results"])) == [3]
    for replica in ((0, 1, 2, 3), (4, 5, 6, 7)):
        assert all(
            records[rank]["normal"]["bindings"]
            == records[replica[0]]["normal"]["bindings"]
            for rank in replica
        )
        assert all(
            records[rank]["normal"]["released"]
            == records[replica[0]]["normal"]["released"]
            for rank in replica
        )
    assert all(not record["preflight_failure"]["calls"] for record in records)
    assert all(not record["prepare_failure"]["calls"] for record in records)
    assert records[0]["forward_failure"]["local_poisoned"]
    assert records[4]["forward_failure"]["local_poisoned"]
    assert all(len(record["shared_experts"]) == 4 for record in records)
    assert [call["placeholder"] for call in records[0]["shared_experts"]] == [
        False,
        True,
        True,
        True,
    ]
    assert all(not call["placeholder"] for call in records[4]["shared_experts"])
    assert all(record["tensor_only_steps"] == 3 for record in records)
    assert list(map(len, records[0]["overlap"]["results"])) == [3, 2]
    assert list(map(len, records[2]["overlap"]["results"])) == [3]
    assert list(map(len, records[0]["replicated_attention"]["results"])) == [3, 2]
    assert list(map(len, records[4]["replicated_attention"]["results"])) == [3]
    for replica in ((0, 1, 2, 3), (4, 5, 6, 7)):
        assert all(
            records[rank]["replicated_attention"]["calls"]
            == records[replica[0]]["replicated_attention"]["calls"]
            for rank in replica
        )
        assert all(
            records[rank]["replicated_attention"]["bindings"]
            == records[replica[0]]["replicated_attention"]["bindings"]
            for rank in replica
        )
    assert all(not record["serialize_failure"]["calls"] for record in records)


def test_external_failure_preserves_native_resources_and_disables_cleanup():
    releases = []
    runner = LocalRunner(
        runner_config=RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=4, groups=[CacheGroupLayout(2)])
        ),
        bind_resources=lambda binding: None,
        forward=lambda plan: forward_output([3]),
        release=lambda ids: releases.extend(ids),
    )
    from resin import Engine

    engine = Engine(runner)
    request = engine.submit([1, 2], sampling_params=SamplingParams(max_output_tokens=3))
    engine.step()
    before = engine.cache_occupied_block_count
    engine.poison("peer execution failed")
    assert engine.poisoned and not request.done
    assert engine.cache_occupied_block_count == before
    with pytest.raises(RuntimeError, match="peer execution failed"):
        engine.close()
    assert releases == []


def _single_rank_groups():
    from resin.backend.topology import RankGroup

    singleton = RankGroup((0,), None, 0)
    return ParallelGroups(
        Parallelism(),
        0,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        singleton,
        None,
        [],
    )


def test_single_rank_replica_keeps_preparation_local_and_skips_serialization(
    monkeypatch,
):
    import resin.backend.distributed as implementation

    def unexpected_serialization(*args, **kwargs):
        raise AssertionError("a single-rank replica has no plan consumer")

    monkeypatch.setattr(
        implementation.PlanTransport, "prepare", unexpected_serialization
    )

    class PreparedRunner:
        runner_config = RunnerConfig()
        calls = 0
        validations = 0

        def validate_distributed(self, plan, context):
            self.validations += 1
            return context.step_id, plan

        def forward_distributed(self, plan, context, *, prepared=None):
            assert prepared is not None
            assert prepared[0] == context.step_id and prepared[1] is plan
            assert plan.media[0].callback() == 19
            self.calls += 1
            return forward_output([3])

    runner = PreparedRunner()
    engine = DistributedEngine(DistributedWorker(runner, _single_rank_groups()))
    request = engine.submit(
        [1],
        sampling_params=SamplingParams(max_output_tokens=1),
        media=SimpleNamespace(
            token_ids=(1,), cache_key=(1,), token_spans=(), callback=lambda: 19
        ),
    )
    engine.step()
    assert request.take_result() == [3]
    assert runner.calls == runner.validations == 1
    engine.close()


def test_control_failure_after_model_work_keeps_the_accepted_batch():
    groups = _single_rank_groups()
    releases = []
    calls = []
    runner = LocalRunner(
        runner_config=RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=4, groups=[CacheGroupLayout(2)])
        ),
        bind_resources=lambda binding: None,
        forward=lambda plan: calls.append(plan) or forward_output([3]),
        release=lambda ids: releases.extend(ids),
    )

    class FailingCompletion(GlooStepTransport):
        def finished(self, step_id, error):
            # The completion gate after model.forward returned.
            raise RuntimeError("injected transport completion failure")

    worker = DistributedWorker(runner, groups, transport=FailingCompletion(groups))
    engine = DistributedEngine(worker)
    request = engine.submit([1, 2], sampling_params=SamplingParams(max_output_tokens=2))
    with pytest.raises(DistributedExecutionError, match="transport completion"):
        engine.step()
    assert len(calls) == 1
    assert engine.local.poisoned and not request.done
    assert engine.local.ready_request_count == 0  # Kept in quarantine, not requeued.
    assert engine.local.cache_occupied_block_count is not None
    assert engine.local.cache_occupied_block_count > 0
    assert releases == []
    with pytest.raises(DistributedExecutionError):
        engine.close()


def test_ctrl_c_in_a_step_fails_the_step_on_every_rank_and_stops_as_ctrl_c():
    groups = _single_rank_groups()
    seen = []

    class Recording(GlooStepTransport):
        def finished(self, step_id, error):
            seen.append(error)
            return super().finished(step_id, error)

    def interrupted(plan):
        raise KeyboardInterrupt

    runner = LocalRunner(
        runner_config=RunnerConfig(),
        bind_resources=lambda binding: None,
        forward=interrupted,
        release=lambda ids: None,
    )
    worker = DistributedWorker(runner, groups, transport=Recording(groups))
    engine = DistributedEngine(worker)
    engine.submit([1, 2], sampling_params=SamplingParams(max_output_tokens=2))
    with pytest.raises(KeyboardInterrupt):
        engine.step()
    # The completion gate carried the failure to the other ranks.
    assert seen == ["interrupted"]
    assert worker.failure == "interrupted"


class RefusedRowsError(ValueError):
    """A plan error naming the rows it refused (the native runner's contract)."""

    _resin_failed_rows: list[int]


def _refusing_runner(releases, calls, refuse_at: int, rows: list[int]):
    """A runner whose `refuse_at`-th forward refuses `rows` of its plan, then decodes on."""

    def forward(plan):
        calls.append(plan)
        if len(calls) == refuse_at:
            error = RefusedRowsError(
                "row 1 at position 122141: token 2147483647 is outside the vocabulary"
            )
            error._resin_failed_rows = rows
            raise error
        return forward_output(
            [plan.token_ids[end - 1] + 1 for end in plan.token_indptr[1:]]
        )

    return LocalRunner(
        runner_config=RunnerConfig(
            cache_layout=CacheLayout(parent_capacity=4, groups=[CacheGroupLayout(2)])
        ),
        bind_resources=lambda binding: None,
        forward=forward,
        release=lambda ids: releases.extend(ids),
    )


def test_a_refused_row_through_the_distributed_worker_fails_its_request_not_the_process():
    """The default serving transport wraps the runner in DistributedWorker, which reduces every
    local forward exception to a string at the gate. A refusal must survive that: the engine fails
    the refused request, the survivor decodes on, and the process lives."""
    releases, calls = [], []
    runner = _refusing_runner(releases, calls, refuse_at=2, rows=[1])
    engine = DistributedEngine(DistributedWorker(runner, _single_rank_groups()))
    first = engine.submit([1], sampling_params=SamplingParams(max_output_tokens=3))
    second = engine.submit([2], sampling_params=SamplingParams(max_output_tokens=3))
    engine.step()  # both prefill
    assert not first.done and not second.done
    events = engine.step()  # the decode step refuses row 1 (second)
    assert events == []
    assert not engine.local.poisoned
    assert second.done
    assert "outside the vocabulary" in second.failure
    assert second.take_result() == []
    assert releases == [second]
    while engine.local.has_work():
        engine.step()
    assert first.done
    assert first.take_result() == [2, 3, 4]
    engine.close()


def test_a_refusal_is_contained_only_when_every_rank_made_the_same_one():
    """The transport's unanimity rule, which decides whether a distributed step's refusal is
    contained: every rank refused, the same rows, and nothing else. The rows come back OUT OF BAND
    (a ``Refusal``), never in the message: a non-unanimous failure must carry no marker at all, or
    the worker's gate would contain it by mistake."""
    from resin.backend.step_transport import (
        REFUSED_ROWS,
        Refusal,
        gate_verdict,
        refused_message,
        refused_rows,
        strip_refusal,
        unanimous_refusal,
    )
    from resin.backend.topology import RankGroup

    group = RankGroup((0, 1), None, 0)
    message = refused_message("row 1: token 2147483647 is outside the vocabulary", [1])
    assert REFUSED_ROWS in message
    assert refused_rows(message) == [1]
    assert refused_rows("a plain failure") is None
    assert refused_rows(None) is None
    assert refused_rows(f"{REFUSED_ROWS}not-json") is None
    assert strip_refusal(message) == "row 1: token 2147483647 is outside the vocabulary"
    assert strip_refusal("a plain failure") == "a plain failure"
    # unanimous and identical: contained, with the rows and a client-safe message
    assert unanimous_refusal([message, message]) == [1]
    verdict = gate_verdict(group, [message, message])
    assert isinstance(verdict, Refusal) and verdict.rows == [1]
    assert REFUSED_ROWS not in verdict.message
    # the three cases that MUST be fatal: mixed, only one rank refused, different rows -- and in
    # every one the text carries no marker, so nothing downstream can contain it
    other = refused_message("row 0: bad token", [0])
    for errors, why in (
        ([message, None], "one rank refused, one was clean"),
        ([None, message], "the other way round"),
        ([message, other], "different rows"),
        ([message, "rank 1: CUDA error"], "a refusal beside a real failure"),
        ([None, None], "no refusal at all"),
    ):
        verdict = gate_verdict(group, errors)
        assert not isinstance(verdict, Refusal), (errors, why)
        assert verdict is None or REFUSED_ROWS not in verdict, (errors, why, verdict)
    # the first rank's refusal is not silently promoted: its text is stripped, its rows are not kept
    assert gate_verdict(group, [message, other]) == "rank 0: row 1: token 2147483647 is outside the vocabulary"
    # a gate with no failures at all
    assert gate_verdict(group, [None, None]) is None


def test_the_socket_transport_applies_the_same_unanimity_rule():
    """The default --step-transport is the socket on a one-box TP4: its driver's gate must decide
    containment the same way the Gloo transport does, not fall back to first_error (which would
    carry a refuser's marker into the worker's gate)."""
    from resin.backend.socket_transport import SocketStepTransport
    from resin.backend.step_transport import REFUSED_ROWS, Refusal, refused_message
    from resin.backend.topology import RankGroup

    class FakeChannel:
        def __init__(self, replies):
            self.replies = replies

        def gather(self, kind, seq, timeout, what):
            # the real channel hands back numpy records
            return [
                (rank, status, np.frombuffer(payload, np.uint8))
                for rank, status, payload in self.replies
            ]

    class FakeGroups:
        replica = RankGroup((0, 1), None, 0)
        rank = 0

    def transport(replies):
        t = SocketStepTransport.__new__(SocketStepTransport)
        t.groups = cast(ParallelGroups, FakeGroups())
        t._driver = True
        t._channel = FakeChannel(replies)
        t._seq = 0
        t.timeout = 1.0
        return t

    message = refused_message("row 1: bad token", [1])
    # unanimous: the driver's verdict is a Refusal, not a string
    t = transport([(0, 1, message.encode())])
    verdict = t.finished(1, message)
    assert isinstance(verdict, Refusal) and verdict.rows == [1]
    # not unanimous: a plain failure whose text has no marker
    t = transport([(0, 0, b"")])
    verdict = t.finished(1, message)
    assert not isinstance(verdict, Refusal)
    assert REFUSED_ROWS not in (verdict or "")
    # the GO of a refusal carries no failure to the followers: every rank's own engine contains it,
    # so the followers must not raise. (prepared is the gate that sends GO.)
    sent = []
    t = transport([(0, 1, message.encode())])
    t._send = lambda *args: sent.append(args)
    t.prepared(1, message)
    assert sent, "the driver must still close the gate"
    assert all(not args[2] for args in sent), sent  # status 0: no failure for the followers


class BadMarkerError(ValueError):
    """A plan error whose marker is not a list of rows: the runner's bug."""

    _resin_failed_rows: tuple[int, ...]


def test_a_malformed_failed_rows_marker_is_not_contained():
    """A runner that sets _resin_failed_rows to something that is not a list of row indices must
    not be contained as a refusal: the step fails (the marker is dropped, the failure is the
    runner's own), nothing is silently re-queued, and the Rust side's parser -- which would reject
    a non-list loudly -- never sees a half-formed containment."""

    def forward(plan):
        error = BadMarkerError("row 0: a bad marker")
        error._resin_failed_rows = (0,)  # a tuple, not a list
        raise error

    runner = LocalRunner(
        runner_config=RunnerConfig(),
        bind_resources=lambda binding: None,
        forward=forward,
        release=lambda ids: None,
    )
    engine = DistributedEngine(DistributedWorker(runner, _single_rank_groups()))
    request = engine.submit([1], sampling_params=SamplingParams(max_output_tokens=1))
    with pytest.raises(DistributedExecutionError, match="a bad marker"):
        engine.step()
    assert not request.done
    assert request.failure is None
