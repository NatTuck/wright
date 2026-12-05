"""Serve a distributed engine: one HTTP thread on the frontend, one inference loop per rank.

The frontend (a replica's first rank) owns every client. It renders a request, names it with a
client id it allocated, and hands its rank an `Admit`; the rank's engine submits it, steps, and
reports token events whose request id is that client id again. The two sides meet at
`resin._resin._Inference`, which owns the engine side and the socket to the other ranks.

The ranks still agree on *whether* to step, because TP4's all-reduce is a barrier: a rank that
enters `step()` while another does not hangs the mesh. That agreement is the engine's own gate
(`DistributedEngine.step` coordinates the phase, supports an empty participant and propagates
the first failure), so a serving round is one call, not nine collectives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from resin._resin import (
    _Inference,
    _runner_metrics_prometheus_protobuf,
)
from resin.backend.distributed import DistributedExecutionError
from resin.server.transport import open_inference_link

if TYPE_CHECKING:
    from resin.backend.distributed import DistributedEngine
    from resin.recipe import Recipe

#: How long a rank waits for its peers to join the inference link.
LINK_TIMEOUT = 600.0


class DistributedHttpCoordinator:
    """One inference loop per driver; only the first driver owns clients.

    Construct collectively on replica drivers. The first driver's native HTTP thread drives its
    loop, and the remaining drivers call serve(). Client ids and token events cross the link;
    leases, KV, recipes, media, and parsers stay on the rank that owns them.
    """

    def __init__(
        self,
        engine: DistributedEngine,
        recipe: Recipe,
        *,
        stream_interval: int = 1,
        model: str = "resin",
    ):
        self.engine = engine
        self.model = model
        self.group = engine.worker._driver_group
        self.rank = self.group.local_rank
        self.routed_dp_size = self.group.size
        self.is_root = self.rank == 0
        self.closed = False
        self.running = False
        self._shutdown = False
        # Only a rank whose engine collects metrics has figures to report.
        self._metrics = engine.local.metrics_enabled
        self.inference = None
        error = None
        try:
            self.inference = self._start(engine, stream_interval)
        except BaseException as exc:
            error = str(exc)
        failure = self._vote("initialize", error)
        if failure:
            self._close(failure)

    @property
    def is_frontend(self):
        return self.is_root

    @property
    def size(self):
        return self.routed_dp_size

    def shutdown(self):
        """Ask the ranks to stop at the next round boundary.

        Only the frontend can stop the ranks; a follower's request reaches them through the
        engine's own step gate, which every rank votes in.
        """
        self._shutdown = True

    def close(self, error=None):
        """Root startup/shutdown cleanup; peers must be in their serve loop.

        `error` names why the frontend is going, when it failed rather than being asked to
        stop: the ranks that cannot see it are told, so that they stop for the same reason.
        """
        self._close(error, quiet=True)

    def _vote(self, stage, error):
        """One startup/shutdown agreement across the replica's drivers.

        `driver_vote` returns every rank's record and failure rather than raising, so a rank
        that failed is named here and every rank stops for the same reason.
        """
        try:
            _, errors = self.engine.worker.driver_vote(f"http {stage}", error=error)
        except DistributedExecutionError as exc:
            return str(exc)
        return next(
            (
                f"HTTP {stage} failed on rank {rank}: {error}"
                for rank, error in zip(self.group.ranks, errors, strict=True)
                if error is not None
            ),
            None,
        )

    def _start(self, engine, stream_interval):
        """Join this rank's end of the link and build its inference loop."""
        with open_inference_link(
            engine.worker, self.group, timeout=LINK_TIMEOUT
        ) as link:
            return _Inference(
                engine.local,
                stepper=engine,
                path=link.path,
                token=link.token,
                followers=list(link.followers),
                rank=link.rank,
                timeout=LINK_TIMEOUT,
            )

    def serve(self):
        """Block on a non-root driver until the frontend closes all replicas."""
        if self.is_root:
            raise ValueError("the first replica driver serves the HTTP frontend")
        assert self.inference is not None
        self.running = True
        failure = None
        failure_text = None
        # This rank's own figures, when the frontend asks for them: it publishes every rank's.
        metrics = None
        try:
            while not self.closed:
                if self._shutdown:
                    self.inference.request_stop()
                stopping, failure, wanted = self.inference.round(metrics=metrics)
                metrics = None
                if wanted and self._metrics:
                    try:
                        metrics = list(self.metrics())
                    except BaseException as exc:
                        # A rank that cannot report its own figures has failed: say so through
                        # the engine, whose own gate is how every rank learns of a failure.
                        failure_text = f"metrics snapshot failed: {exc}"
                        self.engine._record_failure(failure_text)
                        metrics = None
                if stopping:
                    failure_text = failure or failure_text
                    break
        except BaseException as exc:
            failure = str(exc)
        self._close(failure or failure_text)

    def metrics(self):
        """The frontend's own figures: its engine, and every physical rank's runner.

        Each driver's own snapshot and its replica's runners publish through the replica
        transport, so this is a per-rank explicit collective -- the one scrape-triggered
        snapshot, once a second. The other drivers' arrive over the inference link.
        """
        snapshot = self.engine.local._metrics_prometheus_protobuf(
            model_name=self.model,
            rank=self.engine.worker.groups.rank,
            attn_dp_rank=self.rank,
            include_runner=False,
        )
        physical = self.engine.worker.collect_metrics()
        return [
            snapshot,
            *(
                _runner_metrics_prometheus_protobuf(
                    observation,
                    model_name=self.model,
                    rank=rank,
                    attn_dp_rank=self.rank,
                )
                for rank, observation in physical
            ),
        ]

    def _close(self, failure=None, *, quiet=False):
        """Close collectively even when native admission or parsing has failed.

        `quiet` reports the failure without raising it, for a caller that is already unwinding
        and must not mask the error it is unwinding from.
        """
        if self.closed:
            if failure and not quiet:
                raise DistributedExecutionError(failure)
            return
        error = None
        try:
            if self.inference is not None:
                self.inference.close(error=failure)
        except BaseException as exc:
            error = str(exc)
        failure = failure or error
        try:
            self.engine.close()
        except BaseException as exc:
            failure = failure or str(exc)
        finally:
            self.closed = True
            self.running = False
        if failure and not quiet:
            raise DistributedExecutionError(failure)
