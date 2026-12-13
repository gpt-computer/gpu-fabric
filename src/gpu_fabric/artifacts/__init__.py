"""Artifact integrity, collection, and management."""

from gpu_fabric.artifacts.collection import collect_artifacts
from gpu_fabric.artifacts.integrity import (
    ArtifactFile,
    ArtifactManifest,
    build_artifact_manifest,
    verify_directory,
)
from gpu_fabric.artifacts.manager import ArtifactManager

__all__ = [
    "collect_artifacts",
    "ArtifactFile",
    "ArtifactManifest",
    "build_artifact_manifest",
    "verify_directory",
    "ArtifactManager",
]
