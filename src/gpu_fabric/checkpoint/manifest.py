"""Checkpoint manifest schema and integrity helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from gpu_fabric.security.archive import sha256_file


class CheckpointFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class CheckpointManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    job_id: str
    attempt_id: str
    generation: int = Field(ge=1)
    timestamp: str
    framework_version: str | None = None
    python_version: str | None = None
    source_revision: str | None = None
    dataset_revision: str | None = None
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    training_configuration: dict[str, Any] = Field(default_factory=dict)
    hardware: dict[str, Any] = Field(default_factory=dict)
    files: list[CheckpointFile] = Field(default_factory=list)
    total_bytes: int = Field(default=0, ge=0)
    complete: bool = False

    def write(self, path: Path) -> None:
        from gpu_fabric.utils.filesystem import atomic_write_text

        atomic_write_text(path, self.model_dump_json(indent=2))

    @classmethod
    def read(cls, path: Path) -> CheckpointManifest:
        return cls.model_validate(json.loads(path.read_text(encoding="utf-8")))

    def verify_files(self, data_root: Path) -> list[str]:
        """Return a list of integrity errors (empty means verified)."""
        errors: list[str] = []
        for entry in self.files:
            target = data_root / entry.path
            if not target.is_file():
                errors.append(f"missing file: {entry.path}")
                continue
            if target.stat().st_size != entry.size:
                errors.append(f"size mismatch: {entry.path}")
                continue
            if sha256_file(target) != entry.sha256:
                errors.append(f"checksum mismatch: {entry.path}")
        return errors


def build_manifest(
    *,
    job_id: str,
    attempt_id: str,
    generation: int,
    timestamp: str,
    data_root: Path,
    framework_version: str | None = None,
    python_version: str | None = None,
    source_revision: str | None = None,
    dataset_revision: str | None = None,
    model_configuration: dict[str, Any] | None = None,
    training_configuration: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
) -> CheckpointManifest:
    entries: list[CheckpointFile] = []
    total = 0
    for path in sorted(data_root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            size = path.stat().st_size
            total += size
            entries.append(
                CheckpointFile(
                    path=path.relative_to(data_root).as_posix(),
                    size=size,
                    sha256=sha256_file(path),
                )
            )
    return CheckpointManifest(
        job_id=job_id,
        attempt_id=attempt_id,
        generation=generation,
        timestamp=timestamp,
        framework_version=framework_version,
        python_version=python_version,
        source_revision=source_revision,
        dataset_revision=dataset_revision,
        model_configuration=model_configuration or {},
        training_configuration=training_configuration or {},
        hardware=hardware or {},
        files=entries,
        total_bytes=total,
        complete=True,
    )
