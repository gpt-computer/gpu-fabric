"""Source bundling and hardened archive extraction."""

from __future__ import annotations

import hashlib
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

from gpu_fabric.exceptions import UnsafeArchiveError
from gpu_fabric.security.validation import resolve_within

DEFAULT_IGNORES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    "target",
    ".gpu-fabric",
    ".idea",
    ".vscode",
    ".ipynb_checkpoints",
}
SECRET_NAMES = {".env", "kaggle.json", "credentials.json", "secrets.toml", "id_rsa", "id_ed25519"}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
DEFAULT_MAX_MEMBERS = 50_000
DEFAULT_MAX_COMPRESSION_RATIO = 1_000


def is_ignored(relative: Path) -> bool:
    parts = set(relative.parts)
    if parts & DEFAULT_IGNORES:
        return True
    for part in relative.parts:
        if (
            part in SECRET_NAMES
            or part.startswith(".env.")
            or part.endswith(tuple(SECRET_SUFFIXES))
        ):
            return True
    return False


def bundle_source(
    source: Path, destination: Path, max_bytes: int = 500 * 1024 * 1024
) -> tuple[int, str]:
    """Zip ``source`` into ``destination`` and return ``(bytes, sha256)``.

    Symlinks are skipped so a bundle cannot silently capture host files.
    """
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    total = 0
    digest = hashlib.sha256()
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            if path.resolve() == destination_resolved:
                continue
            relative = path.relative_to(source)
            if is_ignored(relative):
                continue
            size = path.stat().st_size
            total += size
            if total > max_bytes:
                raise ValueError(f"Source bundle exceeds configured limit ({max_bytes} bytes)")
            archive.write(path, arcname=PurePosixPath("source", *relative.parts).as_posix())
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return total, digest.hexdigest()


def _validate_members(
    archive: zipfile.ZipFile,
    destination: Path,
    *,
    max_bytes: int,
    max_members: int,
    max_compression_ratio: int,
) -> None:
    members = archive.infolist()
    if len(members) > max_members:
        raise UnsafeArchiveError(f"Archive has too many members ({len(members)} > {max_members})")
    total_uncompressed = 0
    for member in members:
        member_path = PurePosixPath(member.filename.replace("\\", "/"))
        mode = (member.external_attr >> 16) & 0o170000
        if member_path.is_absolute() or ".." in member_path.parts or stat.S_ISLNK(mode):
            raise UnsafeArchiveError(f"Unsafe archive member: {member.filename}")
        target = (destination / Path(*member_path.parts)).resolve()
        if target != destination and destination not in target.parents:
            raise UnsafeArchiveError(f"Archive member escapes destination: {member.filename}")
        total_uncompressed += member.file_size
        if total_uncompressed > max_bytes:
            raise UnsafeArchiveError(
                f"Archive expands beyond limit ({total_uncompressed} > {max_bytes} bytes)"
            )
        if member.compress_size > 0:
            ratio = member.file_size / member.compress_size
            if ratio > max_compression_ratio:
                raise UnsafeArchiveError(
                    f"Suspicious compression ratio for {member.filename}: {ratio:.0f}:1"
                )


def safe_extract_zip(
    archive_path: Path,
    destination: Path,
    *,
    max_bytes: int = 2 * 1024 * 1024 * 1024,
    max_members: int = DEFAULT_MAX_MEMBERS,
    max_compression_ratio: int = DEFAULT_MAX_COMPRESSION_RATIO,
) -> None:
    """Extract a ZIP after rejecting traversal, symlinks, and zip bombs."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        _validate_members(
            archive,
            destination,
            max_bytes=max_bytes,
            max_members=max_members,
            max_compression_ratio=max_compression_ratio,
        )
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename.replace("\\", "/"))
            target = (
                resolve_within(destination, member_path.as_posix())
                if member.filename
                else destination
            )
            if member.is_dir() or member.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
