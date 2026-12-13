"""Artifact manifests and checksum verification."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from gpu_fabric.exceptions import ArtifactError
from gpu_fabric.registry import utc_now
from gpu_fabric.security.archive import sha256_file
from gpu_fabric.utils.filesystem import atomic_write_text


class ArtifactFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    created_at: str = Field(default_factory=utc_now)
    total_bytes: int = Field(default=0, ge=0)
    files: list[ArtifactFile] = Field(default_factory=list)

    def write(self, path: Path) -> None:
        atomic_write_text(path, self.model_dump_json(indent=2))

    @classmethod
    def read(cls, path: Path) -> ArtifactManifest:
        try:
            return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise ArtifactError(f"Invalid artifact manifest {path}: {exc}") from exc

    def verify(self, root: Path, *, extra_files_ok: bool = True) -> list[str]:
        errors: list[str] = []
        listed = {entry.path for entry in self.files}
        for entry in self.files:
            target = root / entry.path
            if not target.is_file():
                errors.append(f"missing: {entry.path}")
                continue
            if target.stat().st_size != entry.size:
                errors.append(f"size mismatch: {entry.path}")
                continue
            if sha256_file(target) != entry.sha256:
                errors.append(f"checksum mismatch: {entry.path}")
        if not extra_files_ok:
            for path in root.rglob("*"):
                if path.is_file() and path.relative_to(root).as_posix() not in listed:
                    errors.append(f"unexpected file: {path.relative_to(root).as_posix()}")
        return errors


def build_artifact_manifest(root: Path, *, exclude: set[str] | None = None) -> ArtifactManifest:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ArtifactError(f"Artifact root does not exist: {root}")
    excluded = exclude or {"artifact-manifest.json"}
    files: list[ArtifactFile] = []
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        size = path.stat().st_size
        total += size
        files.append(ArtifactFile(path=relative, size=size, sha256=sha256_file(path)))
    return ArtifactManifest(total_bytes=total, files=files)


def verify_directory(root: Path, manifest_path: Path | None = None) -> list[str]:
    manifest_path = manifest_path or (root / "artifact-manifest.json")
    manifest = ArtifactManifest.read(manifest_path)
    return manifest.verify(root)
