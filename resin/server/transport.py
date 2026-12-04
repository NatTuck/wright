"""The inference link: how a replica's driver and its other ranks reach each other.

The ranks of one request replica exchange one frame each way per round -- the frontend's
commands in, the engine's reports out -- over Unix sockets in a private directory. Nothing here
is a step barrier: the engine's own step gate already agrees the phase, so a command that
arrives a round late is applied a round late.

The sockets are the step channel's, so the run token and the same-user check are the ones the
step transport already uses. Only startup uses a collective: rank 0 offers a path and a token,
and every rank learns every failure so that they stop together.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from resin.backend.distributed import DistributedExecutionError, DistributedWorker
from resin.backend.step_transport import first_error, socket_directory

if TYPE_CHECKING:
    from resin.backend.topology import RankGroup

__all__ = ["InferenceLink", "open_inference_link"]


@dataclass(frozen=True)
class InferenceLink:
    """One rank's end of the link: the keyword arguments `_Inference` joins with."""

    path: str | None = None
    token: bytes | None = None
    followers: tuple[int, ...] = ()
    rank: int = 0

    def arguments(self) -> dict[str, object]:
        """The link's arguments for `_Inference`, or nothing when this rank serves alone."""
        if self.path is None:
            return {}
        return {
            "path": self.path,
            "token": self.token,
            "followers": list(self.followers),
            "rank": self.rank,
        }


def _message(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


@contextlib.contextmanager
def open_inference_link(
    worker: DistributedWorker, group: RankGroup, *, timeout: float
) -> Iterator[InferenceLink]:
    """This rank's end of its replica's link; a collective over the replica's drivers.

    A driver group of one rank serves alone: no socket, no token, no collective. The socket's
    directory lives until the `with` block ends, so the ranks' `_Inference` constructors can
    join inside it.
    """
    local = group.local_rank
    if group.size == 1:
        yield InferenceLink()
        return
    distributed = worker.groups.distributed
    directory, error = None, None
    offer: list = [None]
    if local == 0:
        try:
            directory = socket_directory("wright-inference-")
            offer = [
                (
                    os.path.join(directory, "inference"),
                    secrets.token_bytes(16),
                    None,
                )
            ]
        except BaseException as exc:
            error = _message(exc)
            offer = [(None, None, error)]
    try:
        distributed.broadcast_object_list(offer, src=group.source, group=group.handle)
        path, token, failure = offer[0]
        error = failure
        if failure is None and (path is None or token is None):
            error = "rank 0 offered no socket for the inference link"
        # Every rank learns every setup failure, so that all of them stop together.
        errors = [None] * group.size
        distributed.all_gather_object(errors, error, group=group.handle)
        failure = first_error(group, errors)
        if failure:
            raise DistributedExecutionError(
                f"the inference link did not start: {failure}"
            )
        yield InferenceLink(path, token, tuple(range(1, group.size)), local)
    finally:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
