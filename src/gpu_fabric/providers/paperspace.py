"""Paperspace manual-handoff adapter.

Paperspace offers GPU notebooks/VMs, but availability and terms vary and this
project has not verified a stable public job API. No SSH or free-tier behavior is
assumed.
"""

from __future__ import annotations

from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission


class PaperspaceAdapter(BaseProvider):
    info = ProviderInfo(
        name="paperspace",
        execution="manual",
        supports_cpu=True,
        supports_gpu=True,
        description="Manual Paperspace handoff; no invented API or guaranteed free GPU.",
    )
    execution_mode = ExecutionMode.MANUAL
    cost_model = CostModel.UNKNOWN

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="paperspace",
            execution_mode=ExecutionMode.MANUAL,
            supports_cpu=True,
            supports_gpu=True,
            supports_ssh=False,
            supports_scheduled_execution=False,
            supports_remote_execution=False,
            supports_status_tracking=False,
            supports_artifact_collection=False,
            supports_checkpoints=True,
            cost_model=CostModel.UNKNOWN,
            notes=(
                "Requires a user-managed Paperspace account. GPU type, SSH, and billing "
                "are governed by current provider terms and are not assumed."
            ),
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name="paperspace",
            healthy=True,
            detail="Manual handoff; no remote API is queried",
            authenticated=None,
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        return super().validate_job(job) + [
            "Paperspace is manual: verify current terms and GPU availability"
        ]

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        (staging_dir / "HANDOFF.md").write_text(
            "# Paperspace handoff\n\n"
            "1. Create a machine/notebook you are authorized to use.\n"
            "2. Copy the reviewed source and `job.json`.\n"
            "3. Run the command with `GPU_FABRIC_OUTPUT_DIR` on persistent storage.\n"
            "4. Download verified artifacts; do not assume SSH or free GPU capacity.\n",
            encoding="utf-8",
        )
        return staging_dir

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation(
            "Paperspace has no verified public job-submit interface in this project. "
            "Use prepare_job for a manual handoff."
        )

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        return self.submit(job, manifest_path, state_dir)

    def get_job_status(self, external_id: str) -> ProviderStatus:
        return ProviderStatus(
            external_id=external_id,
            state="manual",
            message="Inspect the Paperspace machine",
            terminal=False,
            succeeded=None,
        )

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation("Stop the machine from the Paperspace console")
