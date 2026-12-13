"""Recovery planning for interrupted jobs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gpu_fabric.checkpoint.manager import CheckpointManager
from gpu_fabric.checkpoint.manifest import CheckpointManifest
from gpu_fabric.models import JobSpec


@dataclass(frozen=True)
class RecoveryPlan:
    job_id: str
    available: bool
    generation: int | None
    checkpoint_path: Path | None
    verified: bool
    message: str

    def as_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "available": self.available,
            "generation": self.generation,
            "checkpoint_path": str(self.checkpoint_path) if self.checkpoint_path else None,
            "verified": self.verified,
            "message": self.message,
        }


def plan_recovery(manager: CheckpointManager, job: JobSpec) -> RecoveryPlan:
    latest = manager.latest(job.id)
    if latest is None:
        return RecoveryPlan(
            job_id=job.id,
            available=False,
            generation=None,
            checkpoint_path=None,
            verified=False,
            message="No verified checkpoint found; the job will start from scratch",
        )
    manifest, checkpoint_dir = latest
    errors = manifest.verify_files(checkpoint_dir / "data")
    return RecoveryPlan(
        job_id=job.id,
        available=True,
        generation=manifest.generation,
        checkpoint_path=checkpoint_dir,
        verified=not errors,
        message=(
            f"Found verified checkpoint generation {manifest.generation}"
            if not errors
            else f"Checkpoint generation {manifest.generation} failed verification"
        ),
    )


def restore_for_retry(
    manager: CheckpointManager, job: JobSpec, destination: Path
) -> CheckpointManifest | None:
    """Restore the latest verified checkpoint into ``destination`` before a retry."""
    latest = manager.latest(job.id)
    if latest is None:
        return None
    manifest, _checkpoint_dir = latest
    manager.restore(job.id, destination, generation=manifest.generation)
    return manifest
