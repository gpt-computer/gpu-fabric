"""Lightning AI manual-handoff adapter.

Lightning AI offers hosted GPU environments, but free credits and APIs change.
This adapter deliberately does not invent endpoints, SSH behavior, or free
allowances. It declares capabilities and produces a reproducible handoff.
"""

from __future__ import annotations

from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission


class LightningAdapter(BaseProvider):
    info = ProviderInfo(
        name="lightning",
        execution="manual",
        supports_cpu=True,
        supports_gpu=True,
        description="Manual Lightning AI studio handoff; no invented API or free-tier guarantee.",
    )
    execution_mode = ExecutionMode.MANUAL
    cost_model = CostModel.UNKNOWN

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="lightning",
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
                "Requires a user-managed Lightning AI account. Credits, GPU types, and "
                "SSH access are governed by current provider terms and are not assumed."
            ),
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name="lightning",
            healthy=True,
            detail="Manual handoff; no remote API is queried",
            authenticated=None,
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        return super().validate_job(job) + [
            "Lightning AI is manual: verify current terms, credits, and GPU availability"
        ]

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        (staging_dir / "HANDOFF.md").write_text(
            "# Lightning AI handoff\n\n"
            "1. Create or open a Studio on Lightning AI with the hardware you are authorized to use.\n"
            "2. Copy the reviewed job source and `job.json`.\n"
            "3. Run the manifest command with `GPU_FABRIC_OUTPUT_DIR` pointing at persistent storage.\n"
            "4. Download verified artifacts; do not assume SSH or free credits.\n",
            encoding="utf-8",
        )
        return staging_dir

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation(
            "Lightning AI has no verified public job-submit interface in this project. "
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
            message="Inspect the Lightning AI Studio",
            terminal=False,
            succeeded=None,
        )

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation("Stop the studio from the Lightning AI UI")
