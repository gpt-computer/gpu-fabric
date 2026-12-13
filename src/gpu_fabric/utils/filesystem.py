"""Filesystem helpers."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from gpu_fabric.exceptions import ArtifactError


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically using a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def ensure_directory(path: Path) -> Path:
    path = path.expanduser()
    path.mkdir(parents=True, exist_ok=True)
    if not os.access(path, os.W_OK):
        raise ArtifactError(f"Directory is not writable: {path}")
    return path


def free_disk_bytes(path: Path) -> int:
    path = path.expanduser()
    while not path.exists() and path.parent != path:
        path = path.parent
    usage = os.statvfs(path) if hasattr(os, "statvfs") else None
    if usage is None:  # pragma: no cover - non-POSIX
        return -1
    return usage.f_bavail * usage.f_frsize


def directory_size(path: Path, *, limit_bytes: int | None = None) -> int:
    total = 0
    if not path.exists():
        return 0
    for entry in path.rglob("*"):
        if entry.is_file() and not entry.is_symlink():
            total += entry.stat().st_size
            if limit_bytes is not None and total > limit_bytes:
                raise ArtifactError(f"Directory exceeds size limit ({limit_bytes} bytes): {path}")
    return total


@contextmanager
def temporary_directory(prefix: str = "gpu-fabric-") -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
        yield Path(directory)
