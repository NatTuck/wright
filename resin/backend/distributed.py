"""Serving over shared ranks with attention and expert meshes.

The Rust Engine retains scheduling and page ownership. This module coordinates
its existing step boundary; model runtimes own partitioning and device collectives.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace
from typing import Protocol

from resin import BatchPhase, BatchPlan, Engine, ForwardOutput, Runner, RunnerConfig
from resin._resin import _HistogramAccumulator
from resin.backend.control_plane import ControlPlane
from resin.backend.metrics import RunnerMetrics
from resin.backend.plan_transport import PlanTransport
from resin.backend.step_transport import (
    GlooStepTransport,
    Refusal,
    StepTransport,
    refused_message,
)
from resin.backend.step_transport import first_error as _first_error
from resin.backend.topology import ParallelGroups, RankGroup


class DistributedExecutionError(RuntimeError):
    """A coordinated failure is fatal: another rank may have changed model state.

    A unanimous refusal carries the rows every rank refused (``_resin_failed_rows``) and no
    ``_resin_post_accept``: the engine contains it to those requests. Every other failure is fatal.
    """

    _resin_post_accept = True

    def __init__(self, message: str | None, *, rows: list[int] | None = None) -> None:
        super().__init__(message)
        if rows is not None:
            self._resin_failed_rows = rows
            # a refusal is not post-accept: the runner promised no row's state changed
            self._resin_post_accept = False


def _message(error: BaseException | None) -> str | None:
    return None if error is None else f"{type(error).__name__}: {error}"


def _runner_signature(config: RunnerConfig):
    layout = config.cache_layout
    geometry = (
        None
        if layout is None
        else (
            layout.parent_capacity,
            layout.replay_suffix_tokens,
            tuple(
                (
                    group.block_tokens,
                    group.blocks_per_slab,
                    int(group.family),
                    int(group.retention),
                    group.window_tokens,
                    group.read_window_tokens,
                )
                for group in layout.groups
            ),
        )
    )
    return (
        config.max_batch_tokens,
        config.prefill_chunk_size,
        config.continuation_prefill,
        config.cache_write_lookahead_tokens,
        geometry,
    )


@dataclass(frozen=True)
class StepContext:
    """Logical replica capacities; CP sharding and graph buckets belong to the model."""

    groups: ParallelGroups
    step_id: int
    phase: BatchPhase
    replica_sizes: tuple[tuple[int, int], ...]
    num_sequences: int
    num_tokens: int

    @property
    def placeholder(self) -> bool:
        return self.num_sequences == 0

    @property
    def max_num_sequences(self) -> int:
        return max(rows for rows, _ in self.replica_sizes)

    @property
    def max_num_tokens(self) -> int:
        return max(tokens for _, tokens in self.replica_sizes)


class DistributedRunner(Protocol):
    """Model-owned execution over explicit process groups, including empty ranks."""

    runner_config: RunnerConfig

    def forward_distributed(
        self, plan: BatchPlan | None, context: StepContext
    ) -> ForwardOutput | None: ...


class DistributedWorker:
    """One model runtime per rank; only the replica source is called by an Engine.

    CP/EP/attention-DP runtimes implement forward_distributed(plan_or_none, context),
    including empty participation. Optional validate_distributed performs host
    checks before a domain-wide readiness vote. A non-None validation result is
    passed to forward_distributed as the keyword-only ``prepared`` argument;
    runners can reuse validated host metadata without retaining pending state.
    The forward callback finishes device work before returning. Optional enqueue
    callbacks return an owned completion with GPU feedback; the Engine retains
    scheduling and cache leases while it overlaps the next submission.
    Bind/release may communicate within a replica;
    collectives across replicas belong only in the forward callback.
    Replica commands and step gates use ``transport``, Gloo by default.
    """

    def __init__(
        self,
        runner: Runner | DistributedRunner,
        groups: ParallelGroups,
        *,
        transport: StepTransport | None = None,
    ):
        self.runner, self.groups = runner, groups
        self.closed = False
        self.failure = None
        self._entered = False
        self._step_id, self._phase = 0, None
        self._forward, self._validate, self._enqueue = None, None, None
        self._completion = None
        self._metrics: _HistogramAccumulator | None = None
        self._control = ControlPlane(groups.distributed)
        self._plans = PlanTransport()
        self._transport = GlooStepTransport(groups) if transport is None else transport
        lookahead = None
        error = None
        try:
            self._forward = getattr(runner, "forward_distributed", None)
            self._validate = getattr(runner, "validate_distributed", None)
            self._enqueue = (
                getattr(runner, "enqueue_distributed", None)
                if self._forward is not None
                else getattr(runner, "enqueue", None)
            )
            self.runner_config = getattr(runner, "runner_config", RunnerConfig())
            capabilities = getattr(runner, "parallelism_capabilities", None)
            if capabilities is not None:
                capabilities.validate(groups.topology, model=type(runner).__name__)
            if (
                groups.topology.cp > 1
                or groups.topology.ep > 1
                or groups.topology.attn_dp > 1
            ) and not callable(self._forward):
                raise ValueError(
                    "CP, EP, and attention DP require forward_distributed(plan_or_none, context)"
                )
            signature = _runner_signature(self.runner_config)
            lookahead = self.runner_config.cache_write_lookahead_tokens
        except BaseException as exc:
            signature, error = None, _message(exc)
        configs = self._gather(groups.replica, (signature, error))
        error = next((item[1] for item in configs if item[1]), error)
        if any(item[0] != configs[0][0] for item in configs):
            error = "runner configurations must agree within each attention replica"
        # Replicas own independent caches and limits, but the lookahead fixes
        # the distributed decode protocol and captured token capacities.
        contracts = self._gather(groups.domain, (lookahead, error))
        failure = _first_error(groups.domain, [item[1] for item in contracts])
        if failure:
            raise DistributedExecutionError(failure)
        if any(item[0] != contracts[0][0] for item in contracts):
            raise DistributedExecutionError(
                "cache write lookahead must agree across the expert communication domain"
            )

    def _gather(self, group: RankGroup, value):
        if group.size == 1:
            return [value]
        results = [None] * group.size
        try:
            self.groups.distributed.all_gather_object(
                results, value, group=group.handle
            )
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc
        return results

    def _vote(self, group, operation, values=(), *, error=None):
        metrics = self._metrics
        timed = (
            metrics is not None
            and self.groups.topology.attn_dp > 1
            and (group is self.groups.domain or group is self.groups.drivers)
        )
        started = perf_counter() if timed else 0.0
        try:
            return self._control.gather(group, operation, values, error=error)
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc
        finally:
            if timed:
                assert metrics is not None
                metrics.observe(perf_counter() - started)

    def configure_metrics(self, *, enabled: bool = True) -> None:
        """Configure all replica ranks once; metrics reads never communicate."""

        command = {"operation": "metrics", "metrics": enabled}
        self._send(command)
        self._local_command(command)

    def metrics_snapshot(self) -> RunnerMetrics:
        """Return this rank's physical execution and coordinator observations."""

        snapshot = getattr(self.runner, "metrics_snapshot", None)
        result = RunnerMetrics() if snapshot is None else snapshot()
        metrics = self._metrics
        if metrics is None:
            return result
        return metrics.attach(result)

    def collect_metrics(self) -> tuple[tuple[int, RunnerMetrics], ...]:
        """Publish every physical rank at a coordinated serving boundary.

        This is an explicit CPU collective, separate from the nonblocking local
        snapshot hook. The serving loop calls it periodically; scrapes read the
        published result without entering inference or process groups.
        """

        command = {"operation": "metrics_snapshot"}
        self._send(command)
        return self._collect_metrics()

    def _collect_metrics(self) -> tuple[tuple[int, RunnerMetrics], ...]:
        snapshot, error = None, None
        try:
            snapshot = self.metrics_snapshot().as_dict()
            payload = json.dumps(
                (snapshot, None), separators=(",", ":"), allow_nan=False
            ).encode()
        except BaseException as exc:
            snapshot = None
            error = _message(exc)
            payload = json.dumps((None, error)).encode()
        group = self.groups.replica
        value = (snapshot, error)
        if group.size == 1:
            gathered = [value]
        else:
            # Bounded UTF-8 records, without Python object pickling.
            records = self._transport.gather_bytes(payload)
            if records is None:
                # This rank sent its record and does not receive the others.
                if error:
                    raise DistributedExecutionError(f"rank {self.groups.rank}: {error}")
                return ()
            gathered = [json.loads(record) for record in records]
        failure = _first_error(self.groups.replica, [item[1] for item in gathered])
        if failure:
            raise DistributedExecutionError(failure)
        snapshots = []
        for rank, (value, _) in zip(group.ranks, gathered, strict=True):
            assert isinstance(value, dict)
            snapshots.append((rank, RunnerMetrics(**value)))
        return tuple(snapshots)

    def _gate(self, gate, *args, domain=True):
        """Run one step gate; raise if any rank failed or the transport failed."""

        metrics = self._metrics
        # Like _vote: only the domain-wide gates of attention DP are timed.
        timed = metrics is not None and domain and self.groups.topology.attn_dp > 1
        started = perf_counter() if timed else 0.0
        try:
            verdict = gate(*args)
        except KeyboardInterrupt:
            self.failure = self.failure or "interrupted"
            raise
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc
        finally:
            if timed:
                assert metrics is not None
                metrics.observe(perf_counter() - started)
        # a refusal every rank made of the same rows: contained, the rows out of band (the transport
        # decided unanimity; the text plays no part). Anything else is fatal.
        if isinstance(verdict, Refusal):
            raise DistributedExecutionError(verdict.message, rows=verdict.rows)
        if verdict:
            raise DistributedExecutionError(verdict)

    @property
    def _driver_group(self) -> RankGroup:
        group = self.groups.drivers
        if group is None:
            raise RuntimeError("only replica drivers coordinate serving")
        return group

    def _drivers(self, operation, value):
        group = self._driver_group
        if operation in {"initialize", "commit", "close"}:
            _, errors = self._vote(group, operation, error=value)
            return errors
        if operation == "work":
            records, errors = self._vote(
                group, operation, (int(value[0]),), error=value[1]
            )
            return [(bool(row[0]), error) for row, error in zip(records, errors)]
        if operation == "phase":
            phases = (None, "prefill", "decode")
            records, errors = self._vote(
                group,
                operation,
                (
                    phases.index(value[0]),
                    int(value[2]),
                    int(value[3]),
                    int(value[4]),
                ),
                error=value[1],
            )
            return [
                (phases[row[0]], error, bool(row[1]), bool(row[2]), bool(row[3]))
                for row, error in zip(records, errors)
            ]
        if operation == "prepare":
            records, errors = self._vote(
                group,
                operation,
                (value[0], value[1], int(value[3]), int(value[4])),
                error=value[2],
            )
            return [
                (row[0], row[1], error, bool(row[2]), bool(row[3]))
                for row, error in zip(records, errors)
            ]
        # Startup configuration can carry arbitrary objects; a serving round's agreement
        # rides the step gate's own vote. Their fixed header must still match hot step votes
        # before any rank enters a different collective or model callback.
        self._vote(group, operation)
        results = self._gather(group, (operation, value))
        if any(kind != operation for kind, _ in results):
            raise DistributedExecutionError(
                "drivers called collective engine operations in different orders"
            )
        return [value for _, value in results]

    def driver_vote(self, operation: str, values=(), *, error: str | None = None):
        """Exchange a small fixed integer record and optional failure on drivers.

        Successful votes never serialize Python objects. Error text is gathered
        only when a participant reports failure, after operation-order validation.
        """
        return self._vote(self._driver_group, operation, values, error=error)

    def _send(self, command):
        self._transmit(self._transport.send, command)

    def _finish_step(self, failure: str | None):
        self._transmit(self._transport.finish, failure)

    def _transmit(self, send, value):
        if self.closed:
            raise DistributedExecutionError("workers are closed")
        if self.groups.replica.size > 1:
            try:
                send(value)
            except KeyboardInterrupt:
                self.failure = self.failure or "interrupted"
                raise
            except BaseException as exc:
                # Keep the first failure: a send after a failed step names its consequence.
                self.failure = self.failure or _message(exc)
                raise DistributedExecutionError(self.failure) from exc

    def _local_command(self, command):
        operation = command["operation"]
        if operation == "metrics_snapshot":
            # Do not harvest the pending inference completion: observation must
            # not drain the GPU pipeline even when driver snapshots communicate.
            self._collect_metrics()
            return
        error = None
        try:
            if self._completion is not None:
                self._completion.result()
                self._completion = None
            if operation == "metrics":
                enabled = command["metrics"]
                self._metrics = _HistogramAccumulator() if enabled else None
                configure = getattr(self.runner, "configure_metrics", None)
                if configure is not None:
                    configure(enabled=enabled)
            elif operation == "bind":
                getattr(self.runner, "bind_resources")(
                    SimpleNamespace(
                        cache_pool_id=command["cache_pool_id"],
                        cache_layout=self.runner_config.cache_layout,
                    )
                )
            elif operation == "release":
                release = getattr(self.runner, "release", None)
                if release is not None:
                    release(command["ids"])
                self._plans.release(command["ids"])
            else:
                raise ValueError(f"unknown worker operation: {operation}")
        except BaseException as exc:
            error = _message(exc)
        self._gate(self._transport.acknowledge, error, domain=False)

    def bind_resources(self, binding):
        command = {"operation": "bind", "cache_pool_id": binding.cache_pool_id}
        self._send(command)
        self._local_command(command)

    def release(self, sequence_ids):
        if self.failure:
            raise DistributedExecutionError(self.failure)
        command = {"operation": "release", "ids": list(sequence_ids)}
        self._send(command)
        self._local_command(command)

    def forward(self, plan: BatchPlan):
        try:
            return self._coordinate(plan)
        except DistributedExecutionError:
            raise
        except KeyboardInterrupt:
            # Ctrl-C stops the process as it does elsewhere; the ranks cannot step again.
            self.failure = self.failure or "interrupted"
            raise
        except BaseException as exc:
            # A transport exception can occur after kernels have changed state.
            # All exits from this callback must carry the acceptance marker.
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc

    def enqueue(self, plan: BatchPlan, *, feedback=None):
        try:
            return self._coordinate(plan, enqueue=True, feedback=feedback is not None)
        except DistributedExecutionError:
            raise
        except KeyboardInterrupt:
            self.failure = self.failure or "interrupted"
            raise
        except BaseException as exc:
            self.failure = _message(exc)
            raise DistributedExecutionError(self.failure) from exc

    def _coordinate(
        self,
        plan: BatchPlan | None,
        error: str | None = None,
        *,
        enqueue=False,
        feedback=False,
    ):
        self._entered = True
        payload = None
        try:
            if plan is not None:
                if plan.phase != self._phase:
                    raise ValueError("local plan disagrees with the coordinated phase")
                if self.groups.replica.size > 1:
                    payload = self._plans.prepare(plan)
        except BaseException as exc:
            error = _message(exc)
        descriptors = self._drivers(
            "prepare",
            (
                0 if plan is None else plan.num_sequences,
                0 if plan is None else len(plan.token_ids),
                error,
                bool(enqueue and self._enqueue is not None),
                bool(feedback),
            ),
        )
        failure = _first_error(self._driver_group, [item[2] for item in descriptors])
        if failure:
            raise DistributedExecutionError(failure)
        sizes = tuple((item[0], item[1]) for item in descriptors)
        asynchronous = all(item[3] for item in descriptors)
        if any(item[4] for item in descriptors) and not asynchronous:
            raise DistributedExecutionError(
                "decode continuations must enqueue together across attention replicas"
            )
        if not any(rows for rows, _ in sizes):
            return None
        command = {
            "operation": "forward",
            "payload": payload,
            "step_id": self._step_id,
            "phase": "prefill" if self._phase == BatchPhase.PREFILL else "decode",
            "sizes": sizes,
            "enqueue": asynchronous,
            "feedback": bool(feedback),
        }
        self._send(command)
        return self._execute(command, plan)

    def _execute(self, command, plan=None):
        error, context, prepared, interrupt = None, None, None, None
        try:
            if plan is None and command["payload"] is not None:
                plan = self._plans.restore(command["payload"])
            context = StepContext(
                self.groups,
                command["step_id"],
                BatchPhase.PREFILL
                if command["phase"] == "prefill"
                else BatchPhase.DECODE,
                command["sizes"],
                0 if plan is None else plan.num_sequences,
                0 if plan is None else len(plan.token_ids),
            )
            if self._validate is not None:
                prepared = self._validate(plan, context)
        except KeyboardInterrupt as exc:
            error, interrupt = "interrupted", exc
        except BaseException as exc:
            error = _message(exc)
        self._step_gate(self._transport.prepared, command["step_id"], error, interrupt)
        result, error = None, None
        previous = self._completion
        try:
            asynchronous = command.get("enqueue", False)
            if not asynchronous and previous is not None:
                previous.result()
                self._completion = None
                previous = None
            if asynchronous:
                enqueue = self._enqueue
                if enqueue is None:
                    raise RuntimeError(
                        "coordinated enqueue requires an asynchronous runner"
                    )
                kwargs = {} if prepared is None else {"prepared": prepared}
                if command.get("feedback", False):
                    if previous is None:
                        raise RuntimeError(
                            "device continuation has no previous completion"
                        )
                    kwargs["feedback"] = previous.feedback
                result = (
                    enqueue(plan, context, **kwargs)
                    if self._forward is not None
                    else enqueue(plan, **kwargs)
                )
                self._completion = (
                    result if callable(getattr(result, "result", None)) else None
                )
                # Resolve the previous copy only after current GPU submission.
                # Followers harvest too, so their release/poison lifetime agrees.
                if previous is not None:
                    previous.result()
            elif self._forward is not None:
                result = (
                    self._forward(plan, context)
                    if prepared is None
                    else self._forward(plan, context, prepared=prepared)
                )
            elif plan is not None:
                result = getattr(self.runner, "forward")(plan)
        except KeyboardInterrupt as exc:
            error, interrupt = "interrupted", exc
        except BaseException as exc:
            # the exception's message, not `Type: message`: a Python class name is not for a client
            error = str(exc) or type(exc).__name__
            # THE EVIDENCE, ON EVERY RANK THAT SEES THE FAILURE. The deadline path writes a diag only on the rank
            # whose gate expires; the ranks that were merely ahead are killed by the launcher before their own
            # deadlines fire, so a group stall produced ONE file and the error's own advice -- "compare the ranks'
            # collective counts" -- could not be followed. This is best effort and must never mask the failure.
            self._capture_diag(error)
            # a refusal names its rows: the gate contains it only if every rank refused the same ones
            rows = getattr(exc, "_resin_failed_rows", None)
            if isinstance(rows, list) and rows:
                error = refused_message(error, [int(row) for row in rows])
        self._step_gate(self._transport.finished, command["step_id"], error, interrupt)
        return result

    def _capture_diag(self, reason: str) -> None:
        """Write this rank's diag file for a step failure (best effort; never raises, never blocks)."""
        device = getattr(self.runner, "device", None)
        capture = getattr(device, "diag_capture", None)
        if capture is None:
            return
        rank = getattr(self.groups, "rank", "?")
        try:
            capture(f"resin diag: step failure on rank {rank}: {reason}"[:400])
        except Exception:  # noqa: BLE001 - a capture must never mask the failure it is documenting
            pass

    def _step_gate(self, gate, step_id, error, interrupt):
        """A gate of a step. After Ctrl-C in this rank's step, the other ranks still learn at
        the gate that the step failed, and then Ctrl-C stops this process."""
        if interrupt is None:
            self._gate(gate, step_id, error)
            return
        try:
            self._gate(gate, step_id, error)
        except DistributedExecutionError:
            pass
        self.failure = self.failure or "interrupted"
        raise interrupt

    def serve(self):
        """Follower loop; failures remain contained until the driver closes it."""
        if self.groups.is_driver:
            raise ValueError("replica drivers construct DistributedEngine instead")
        while True:
            command = self._transport.receive()
            operation = command["operation"]
            if operation == "close":
                if self._completion is not None and not command["error"]:
                    self._completion.result()
                    self._completion = None
                self.closed = True
                self._transport.close()
                if command["error"]:
                    raise DistributedExecutionError(command["error"])
                self._plans.clear()
                return
            try:
                if operation == "forward":
                    self._execute(command)
                elif operation == "finish":
                    self.failure = self.failure or command["error"]
                else:
                    self._local_command(command)
            except DistributedExecutionError as exc:
                self._capture_diag(str(exc))
                self.failure = self.failure or str(exc)


class DistributedEngine:
    """One native request engine per attention-DP replica, plus coordinated steps.

    Drivers in the same topology call has_work(), step(), and close() in the
    same order. submit/cancel are local to an attention replica. There is no
    distributed request router or pending step API.
    """

    def __init__(self, worker: DistributedWorker, **engine_options):
        if not worker.groups.is_driver:
            raise ValueError("only replica drivers own a request engine")
        self.worker, self.closed = worker, False
        # Any rank asked the serving loop to stop: every rank learned it at the step gate.
        self.stopping = False
        self._step_id, self._last_phase = 0, None
        self._local: Engine | None = None
        error = None
        try:
            self._local = Engine(worker, **engine_options)
        except BaseException as exc:
            error = _message(exc)
        errors = worker._drivers("initialize", error)
        failure = _first_error(worker._driver_group, errors)
        if failure:
            self._record_failure(failure)
            worker._send({"operation": "close", "error": failure})
            worker.closed = self.closed = True
            worker._transport.close()
            raise DistributedExecutionError(failure)

    @property
    def local(self) -> Engine:
        assert self._local is not None
        return self._local

    @property
    def poisoned(self):
        return self.worker.failure is not None or self.local.poisoned

    def _check(self):
        if self.closed:
            raise RuntimeError("distributed engine is closed")
        if self.poisoned:
            raise DistributedExecutionError(
                self.worker.failure or self.local.poison_error
            )

    def submit(self, *args, **kwargs):
        self._check()
        return self.local.submit(*args, **kwargs)

    def cancel(self, request):
        self._check()
        try:
            return self.local.cancel(request)
        except BaseException as exc:
            if self.local.poisoned:
                self.worker.failure = _message(exc)
            raise

    def _finish(self, failure):
        self._record_failure(failure)
        self.worker._finish_step(failure)
        if failure:
            raise DistributedExecutionError(failure)

    def _record_failure(self, failure):
        if failure:
            self.worker.failure = self.worker.failure or failure
            if self._local is not None:
                self._local.poison(failure)

    def has_work(self):
        if self.closed:
            return False
        states = self.worker._drivers(
            "work",
            (self.local.has_work(), self.worker.failure or self.local.poison_error),
        )
        failure = _first_error(
            self.worker._driver_group, [error for _, error in states]
        )
        if failure:
            self._finish(failure)
        return any(work for work, _ in states)

    def step(self, *, allow_overlap=True, stopping=False):
        """One coordinated step, or an empty one when no rank has work.

        `stopping` asks every rank to stop after this step; `self.stopping` says whether any
        rank did. The agreement rides this gate's own phase vote, so a serving loop needs no
        collective of its own to shut the ranks down.
        """
        if self.closed:
            raise RuntimeError("distributed engine is closed")
        _bd = os.environ.get("RESIN_STEP_BREAKDOWN") not in (None, "", "0")
        _t0 = perf_counter() if _bd else 0.0
        proposal, error = None, self.worker.failure
        try:
            phase = self.local.next_phase()
            proposal = (
                None
                if phase is None
                else ("prefill" if phase == BatchPhase.PREFILL else "decode")
            )
        except BaseException as exc:
            error = _message(exc)
        proposals = self.worker._drivers(
            "phase",
            (
                proposal,
                error,
                self.local.overlap_pending,
                bool(allow_overlap and self.local.overlap and self.local.overlap_ready),
                bool(stopping),
            ),
        )
        self.stopping = any(item[4] for item in proposals)
        failure = _first_error(
            self.worker._driver_group, [item[1] for item in proposals]
        )
        if failure:
            self._finish(failure)
        available = {item[0] for item in proposals} - {None}
        active = [item for item in proposals if item[0] is not None]
        allow_overlap = (
            all(item[0] in (None, "decode") and item[3] for item in proposals)
            and len({item[2] for item in active}) == 1
        )
        if not available:
            return []
        # A mixed domain alternates phases, bounding starvation of either cohort.
        phase = (
            "decode"
            if "decode" in available
            and (self._last_phase == "prefill" or "prefill" not in available)
            else "prefill"
        )
        self._last_phase = phase
        self._step_id += 1
        self.worker._step_id = self._step_id
        self.worker._phase = (
            BatchPhase.PREFILL if phase == "prefill" else BatchPhase.DECODE
        )
        self.worker._entered = False
        events, error, interrupt = [], None, None
        _t1 = perf_counter() if _bd else 0.0
        try:
            events = self.local.step(
                phase=self.worker._phase, allow_overlap=allow_overlap
            )
        except KeyboardInterrupt as exc:
            error, interrupt = "interrupted", exc
        except BaseException as exc:
            error = _message(exc)
        _t2 = perf_counter() if _bd else 0.0
        if not self.worker._entered:
            # Empty, mismatched, or rejected preparation still joins the vote.
            try:
                # Idle attention replicas still enqueue every expert collective.
                # Their zero-row completion belongs to the worker, with no local
                # scheduler/cache continuation and no token feedback to consume.
                self.worker._coordinate(None, error, enqueue=allow_overlap)
            except KeyboardInterrupt as exc:
                error, interrupt = error or "interrupted", interrupt or exc
            except BaseException as exc:
                error = error or _message(exc)
        errors = self.worker._drivers("commit", error)
        failure = _first_error(self.worker._driver_group, errors)
        if interrupt is not None:
            # The other drivers voted on the failed step; Ctrl-C then stops this process.
            try:
                self._finish(failure or "interrupted")
            except DistributedExecutionError:
                pass
            raise interrupt
        self._finish(failure)
        if _bd:
            _t3 = perf_counter()
            print(
                f"[engbrk] phase_vote {(_t1 - _t0) * 1e3:.2f} local {(_t2 - _t1) * 1e3:.2f} "
                f"commit_vote {(_t3 - _t2) * 1e3:.2f} phase {phase}",
                flush=True,
            )
        return events

    def close(self):
        if self.closed:
            return
        self._record_failure(self.worker.failure or self.local.poison_error)
        error = self.worker.failure
        try:
            if not self.local.poisoned:
                self.local.close()
                if self.worker._completion is not None:
                    self.worker._completion.result()
                    self.worker._completion = None
        except BaseException as exc:
            error = error or _message(exc)
        errors = self.worker._drivers("close", error)
        failure = _first_error(self.worker._driver_group, errors)
        self._record_failure(failure)
        self.worker._send({"operation": "close", "error": failure})
        self.worker.closed = self.closed = True
        self.worker._transport.close()
        if failure:
            raise DistributedExecutionError(failure)
        self.worker._plans.clear()


__all__ = [
    "DistributedEngine",
    "DistributedExecutionError",
    "DistributedRunner",
    "DistributedWorker",
    "StepContext",
]
