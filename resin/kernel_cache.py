"""Content-validated cache records for runtime-built kernel libraries.

The cache never consults mtimes.  A record is usable only when its ABI,
logical identity, relative path, byte count, and BLAKE3 digest match the
artifact currently on disk.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import stat
import tempfile
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeVar

from blake3 import blake3

_SCHEMA_VERSION = 2
_DEFAULT_RECORD_SUFFIX = ".resin-cache.json"
_T = TypeVar("_T")
_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    """The durable inputs used to decide whether an artifact is reusable."""

    schema: int
    abi: str
    identity: str
    artifact: str
    size: int
    blake3: str


class CorruptCacheError(RuntimeError):
    """A present cache artifact whose readiness record disagrees with its bytes.

    Raised (under the builder lock) instead of silently rebuilding, so a corrupt entry is named with
    its path and the exact mismatch (size, BLAKE3, identity, ...) and can be removed individually.
    """


class ArtifactCache:
    """A filesystem namespace for content-validated compiled artifacts.

    ``root`` is a storage location chosen by the host runtime. ``abi`` is one
    safe path component describing every compatibility input the caller cares
    about, such as the GPU architecture and compiler/library versions.  Resin
    does not prescribe either value or know how the storage is mounted.

    A compiled artifact can either remain at the backend's build path or be
    atomically copied from local scratch into this namespace.  In both cases a
    small readiness record is published next to it only after the finished
    bytes have been hashed.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        abi: str,
        *,
        record_suffix: str = _DEFAULT_RECORD_SUFFIX,
    ) -> None:
        if not abi or Path(abi).parts != (abi,) or abi in {".", ".."}:
            raise ValueError("abi must be one non-empty path component")
        if not record_suffix or "/" in record_suffix or os.sep in record_suffix:
            raise ValueError("record_suffix must not contain a path separator")

        self._storage_root = Path(root).expanduser().resolve(strict=False)
        self._abi = abi
        self._root = (self._storage_root / abi).resolve(strict=False)
        self._record_suffix = record_suffix
        self._hits = 0
        self._misses = 0
        self._stats_lock = threading.Lock()

    @property
    def abi(self) -> str:
        return self._abi

    @property
    def root(self) -> Path:
        """The ABI-scoped directory kernel backends should write beneath."""

        return self._root

    @property
    def hits(self) -> int:
        """Number of validated loads performed through load/build methods."""

        with self._stats_lock:
            return self._hits

    @property
    def misses(self) -> int:
        """Number of build fallbacks performed through load/build methods."""

        with self._stats_lock:
            return self._misses

    def record_path(self, artifact: str | os.PathLike[str]) -> Path:
        """Return the sidecar path for an artifact inside this ABI namespace."""

        artifact_path, _ = self._artifact_path(artifact)
        return artifact_path.with_name(f"{artifact_path.name}{self._record_suffix}")

    def validate(self, artifact: str | os.PathLike[str], *, identity: str) -> bool:
        """Return whether a sidecar exactly describes the artifact's bytes."""

        self._check_identity(identity)
        try:
            artifact_path, relative_path = self._artifact_path(artifact)
            record_path = artifact_path.with_name(
                f"{artifact_path.name}{self._record_suffix}"
            )
            if not artifact_path.is_file() or not record_path.is_file():
                return False
            raw_record = json.loads(record_path.read_text(encoding="utf-8"))
            if not isinstance(raw_record, dict):
                return False
            size, digest = _fingerprint(artifact_path)
        except (OSError, ValueError, json.JSONDecodeError):
            return False

        return raw_record == asdict(
            ArtifactRecord(
                schema=_SCHEMA_VERSION,
                abi=self._abi,
                identity=identity,
                artifact=relative_path.as_posix(),
                size=size,
                blake3=digest,
            )
        )

    def _raise_if_corrupt(self, artifact_path: Path, *, identity: str) -> None:
        """Raise a named error if a present artifact's readiness record disagrees with its bytes.

        Called only under the builder lock, where no publish can interleave: an absent artifact or an
        absent record is a normal miss (the caller builds), but a present record that does not describe
        the present bytes is corruption. The error names the entry and exactly how it failed so the bad
        record can be inspected and removed individually, rather than deleting the whole cache blind.
        """

        if not artifact_path.is_file():
            return
        record_path = artifact_path.with_name(f"{artifact_path.name}{self._record_suffix}")
        if not record_path.is_file():
            return
        try:
            raw_record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            # An unreadable record is an incomplete publication (e.g. a killed builder), not corruption of
            # committed bytes: name it loudly, then fall back to building (the self-healing contract).
            _log.warning(
                "cache: %s: readiness record %s is unreadable (%s); rebuilding this entry",
                artifact_path, record_path.name, error,
            )
            return
        if not isinstance(raw_record, dict):
            _log.warning(
                "cache: %s: readiness record %s is not a JSON object; rebuilding this entry",
                artifact_path, record_path.name,
            )
            return
        size, digest = _fingerprint(artifact_path)
        try:
            relative = artifact_path.relative_to(self._root).as_posix()
        except ValueError:
            relative = artifact_path.name
        expected = asdict(
            ArtifactRecord(
                schema=_SCHEMA_VERSION,
                abi=self._abi,
                identity=identity,
                artifact=relative,
                size=size,
                blake3=digest,
            )
        )
        if raw_record == expected:
            return
        diffs = []
        for field in ("schema", "abi", "identity", "artifact", "size", "blake3"):
            want, got = expected[field], raw_record.get(field)
            if want != got:
                diffs.append(f"{field}: record={got!r} actual={want!r}")
        raise CorruptCacheError(
            f"{artifact_path}: corrupt cache entry — readiness record disagrees with the artifact "
            f"({'; '.join(diffs)}). Inspect/remove this entry (artifact + {record_path.name}) to rebuild "
            f"it; the rest of the cache is unaffected."
        )

    def publish(
        self, artifact: str | os.PathLike[str], *, identity: str
    ) -> ArtifactRecord:
        """Hash an artifact and atomically publish its validation record."""

        self._check_identity(identity)
        artifact_path, relative_path = self._artifact_path(artifact)
        size, digest = _fingerprint(artifact_path)
        record = ArtifactRecord(
            schema=_SCHEMA_VERSION,
            abi=self._abi,
            identity=identity,
            artifact=relative_path.as_posix(),
            size=size,
            blake3=digest,
        )
        record_path = artifact_path.with_name(
            f"{artifact_path.name}{self._record_suffix}"
        )
        _atomic_write_json(record_path, asdict(record))
        return record

    def publish_from(
        self,
        source: str | os.PathLike[str],
        artifact: str | os.PathLike[str],
        *,
        identity: str,
    ) -> ArtifactRecord:
        """Atomically copy a finished build into the cache and mark it ready.

        ``source`` may live on a compiler-friendly local filesystem while
        ``artifact`` lives in the durable ABI namespace.  The destination is
        replaced only after the complete source has been copied, flushed, and
        fingerprinted.  Its validation record is published last, so a reader
        can observe a miss during publication but can never accept a partial
        artifact.

        If source and destination resolve to the same path, no copy is made and
        this method has the same behavior as :meth:`publish`.
        """

        self._check_identity(identity)
        artifact_path, relative_path = self._artifact_path(artifact)
        source_path = Path(source).expanduser().resolve(strict=False)
        if source_path == artifact_path:
            return self.publish(artifact_path, identity=identity)

        size, digest = _atomic_copy_artifact(source_path, artifact_path)
        record = ArtifactRecord(
            schema=_SCHEMA_VERSION,
            abi=self._abi,
            identity=identity,
            artifact=relative_path.as_posix(),
            size=size,
            blake3=digest,
        )
        record_path = artifact_path.with_name(
            f"{artifact_path.name}{self._record_suffix}"
        )
        _atomic_write_json(record_path, asdict(record))
        return record

    def load_or_build(
        self,
        artifact: str | os.PathLike[str],
        *,
        identity: str,
        load: Callable[[Path], _T],
        build: Callable[[], _T],
    ) -> _T:
        """Load a validated artifact, or build and record it on any miss."""

        artifact_path, _ = self._artifact_path(artifact)
        return self.load_or_build_from(
            artifact_path,
            source=artifact_path,
            identity=identity,
            load=load,
            build=build,
        )

    def load_or_build_from(
        self,
        artifact: str | os.PathLike[str],
        *,
        source: str | os.PathLike[str],
        identity: str,
        load: Callable[[Path], _T],
        build: Callable[[], _T],
    ) -> _T:
        """Load a durable artifact, or build locally and publish from source.

        ``build`` must finish ``source`` before returning.  A failed build or
        publication is propagated and never creates a new readiness record.
        Miss accounting includes failed build and publication attempts, which
        matches :meth:`load_or_build`'s historical behavior.

        On a miss, builders of one artifact take turns, across processes and
        threads, through a lock on a hidden file next to the artifact. A caller
        that waited for another builder loads what that builder published.
        """

        artifact_path, _ = self._artifact_path(artifact)
        if self.validate(artifact_path, identity=identity):
            with self._stats_lock:
                self._hits += 1
            return load(artifact_path)

        # One builder at a time per artifact, across processes and threads. Without this, two processes that
        # build different bytes can interleave their artifact and record replacements, and leave the bytes of
        # one with the record of the other: an artifact that no reader accepts. A process that waited here
        # loads what the builder published instead of building it again.
        with _exclusive(_lock_path(artifact_path)):
            if self.validate(artifact_path, identity=identity):
                with self._stats_lock:
                    self._hits += 1
                return load(artifact_path)
            # Under the builder lock no concurrent publish can interleave, so a present artifact whose
            # readiness record disagrees with its bytes is genuine corruption, not a publication race:
            # name it and how it failed instead of silently rebuilding over the evidence.
            self._raise_if_corrupt(artifact_path, identity=identity)
            with self._stats_lock:
                self._misses += 1
            result = build()
            self.publish_from(source, artifact_path, identity=identity)
            return result

    def _artifact_path(self, artifact: str | os.PathLike[str]) -> tuple[Path, Path]:
        candidate = Path(artifact).expanduser()
        if not candidate.is_absolute():
            candidate = self._root / candidate
        resolved = candidate.resolve(strict=False)
        try:
            relative = resolved.relative_to(self._root)
        except ValueError as error:
            raise ValueError(
                f"artifact escaped ABI cache namespace {self._root}: {resolved}"
            ) from error
        if relative == Path("."):
            raise ValueError("artifact must name a file below the ABI cache namespace")
        return resolved, relative

    @staticmethod
    def _check_identity(identity: str) -> None:
        if not isinstance(identity, str) or not identity:
            raise ValueError("identity must be a non-empty string")


def _lock_path(artifact_path: Path) -> Path:
    """The hidden file whose lock serializes builders of ``artifact_path``."""

    return artifact_path.with_name(f".{artifact_path.name}.lock")


@contextmanager
def _exclusive(path: Path) -> Generator[None]:
    """Hold an exclusive lock on ``path`` (created if missing) for the block.

    ``flock`` locks belong to one open file description, so each holder opens the
    file itself: two threads of one process exclude each other as two processes
    do. The kernel releases the lock when its holder exits.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _fingerprint(path: Path) -> tuple[int, str]:
    digest = blake3()
    size = 0
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _atomic_copy_artifact(source: Path, destination: Path) -> tuple[int, str]:
    """Copy and fingerprint ``source``, then atomically replace destination."""

    # Open the source before creating anything at the destination.  A missing,
    # unreadable, or non-file build output therefore cannot disturb an existing
    # durable artifact or readiness record.
    try:
        source_file = source.open("rb")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"build output {source} is missing before it can be published to "
            f"{destination}: {error}. The build may not have finished it, or the scratch "
            "directory may have been removed."
        ) from error
    with source_file:
        source_mode = stat.S_IMODE(os.fstat(source_file.fileno()).st_mode)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        digest = blake3()
        size = 0
        try:
            with os.fdopen(descriptor, "wb") as temporary:
                os.fchmod(temporary.fileno(), source_mode)
                for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                    temporary.write(chunk)
                    size += len(chunk)
                    digest.update(chunk)
                temporary.flush()
                _fsync_if_supported(temporary.fileno())
            os.replace(temporary_path, destination)
            _fsync_directory(destination.parent)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    return size, digest.hexdigest()


def _atomic_write_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as temporary:
            temporary.write(payload)
            temporary.flush()
            _fsync_if_supported(temporary.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(directory, flags)
    except OSError as error:
        if error.errno in _UNSUPPORTED_FSYNC_ERRNOS:
            return
        raise
    try:
        _fsync_if_supported(descriptor)
    finally:
        os.close(descriptor)


_UNSUPPORTED_FSYNC_ERRNOS = {
    errno.EBADF,
    errno.EINVAL,
    errno.ENOSYS,
    errno.ENOTSUP,
    getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
}


def _fsync_if_supported(descriptor: int) -> None:
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in _UNSUPPORTED_FSYNC_ERRNOS:
            raise
