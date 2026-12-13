"""Artifact storage, integrity, and retrieval."""

from __future__ import annotations

import builtins
import shutil
from pathlib import Path

from gpu_fabric.artifacts.collection import collect_artifacts
from gpu_fabric.artifacts.integrity import (
    ArtifactManifest,
    build_artifact_manifest,
    verify_directory,
)
from gpu_fabric.constants import DEFAULT_ARTIFACT_LIMIT_BYTES
from gpu_fabric.exceptions import ArtifactError
from gpu_fabric.providers.base import BaseProvider


class ArtifactManager:
    def __init__(self, root: Path, *, max_bytes: int = DEFAULT_ARTIFACT_LIMIT_BYTES) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def location(self, run_id: str) -> Path:
        return self.root / run_id

    def register(self, run_id: str, source: Path) -> ArtifactManifest:
        source = source.expanduser().resolve()
        if not source.is_dir():
            raise ArtifactError(f"Artifact source does not exist: {source}")
        location = self.location(run_id)
        if source != location:
            if location.exists():
                shutil.rmtree(location)
            location.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, location)
        manifest = build_artifact_manifest(location)
        if manifest.total_bytes > self.max_bytes:
            shutil.rmtree(location, ignore_errors=True)
            raise ArtifactError(
                f"Artifacts exceed limit ({manifest.total_bytes} > {self.max_bytes} bytes)"
            )
        manifest.write(location / "artifact-manifest.json")
        return manifest

    def list(self, run_id: str) -> builtins.list[dict[str, object]]:
        location = self.location(run_id)
        manifest_path = location / "artifact-manifest.json"
        if not manifest_path.is_file():
            return []
        manifest = ArtifactManifest.read(manifest_path)
        return [entry.model_dump() for entry in manifest.files]

    def manifest(self, run_id: str) -> ArtifactManifest | None:
        path = self.location(run_id) / "artifact-manifest.json"
        return ArtifactManifest.read(path) if path.is_file() else None

    def verify(self, run_id: str) -> builtins.list[str]:
        location = self.location(run_id)
        manifest_path = location / "artifact-manifest.json"
        if not manifest_path.is_file():
            raise ArtifactError(f"No artifact manifest for run {run_id}")
        return verify_directory(location, manifest_path)

    def pull(self, provider: BaseProvider, external_id: str, run_id: str) -> ArtifactManifest:
        destination = self.location(run_id)
        return collect_artifacts(provider, external_id, destination, max_bytes=self.max_bytes)
