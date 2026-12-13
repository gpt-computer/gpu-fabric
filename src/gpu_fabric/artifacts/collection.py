"""Artifact collection through provider adapters."""

from __future__ import annotations

from pathlib import Path

from gpu_fabric.artifacts.integrity import ArtifactManifest, build_artifact_manifest
from gpu_fabric.constants import DEFAULT_ARTIFACT_LIMIT_BYTES
from gpu_fabric.exceptions import ArtifactError
from gpu_fabric.providers.base import BaseProvider
from gpu_fabric.utils.filesystem import directory_size


def collect_artifacts(
    provider: BaseProvider,
    external_id: str,
    destination: Path,
    *,
    max_bytes: int = DEFAULT_ARTIFACT_LIMIT_BYTES,
) -> ArtifactManifest:
    destination = destination.expanduser().resolve()
    provider.collect_artifacts(external_id, destination)
    if not destination.is_dir():
        raise ArtifactError(f"Provider did not produce an artifact directory: {destination}")
    total = directory_size(destination, limit_bytes=max_bytes)
    if total > max_bytes:
        raise ArtifactError(f"Artifacts exceed limit ({total} > {max_bytes} bytes)")
    manifest = build_artifact_manifest(destination)
    manifest.write(destination / "artifact-manifest.json")
    return manifest
