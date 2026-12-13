from __future__ import annotations

from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.notebooks import export_colab_bundle
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission


class ColabManualAdapter(BaseProvider):
    info = ProviderInfo(
        name="colab",
        execution="manual",
        supports_cpu=True,
        supports_gpu=True,
        description="Exports a notebook for a user-operated interactive Colab session; no remote worker dispatch.",
    )
    execution_mode = ExecutionMode.MANUAL
    cost_model = CostModel.FREE_TIER

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="colab",
            execution_mode=ExecutionMode.MANUAL,
            supports_cpu=True,
            supports_gpu=True,
            supports_remote_execution=False,
            supports_scheduled_execution=False,
            supports_status_tracking=False,
            supports_artifact_collection=False,
            supports_checkpoints=True,
            supports_ssh=False,
            cost_model=CostModel.FREE_TIER,
            notes=(
                "Interactive notebook only. Free managed runtimes must not be used as SSH "
                "servers, remote-control hosts, or distributed workers."
            ),
        )

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            name="colab",
            healthy=True,
            detail="Manual handoff adapter; no remote health can be probed",
            authenticated=None,
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        warnings = super().validate_job(job)
        warnings.append("Colab export requires manual notebook execution; no unattended run")
        return warnings

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation(
            "Colab free runtimes are notebook-first and do not support remote-control/distributed-worker use. "
            "Use `gpu-fabric job export-colab` and execute the notebook interactively."
        )

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        return self.submit(job, manifest_path, state_dir)

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        notebook, _bundle = self.export(job, manifest_path, staging_dir)
        return notebook

    def get_job_status(self, external_id: str) -> ProviderStatus:
        return ProviderStatus(
            external_id=external_id,
            state="manual",
            message="Interactive session; inspect the notebook and downloaded output",
            terminal=False,
            succeeded=None,
        )

    def status(self, external_id: str) -> str:
        return "manual: inspect the Colab notebook session and downloaded output"

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation("Stop the Colab runtime from the Colab UI")

    def collect(self, external_id: str, destination: Path) -> Path:
        raise UnsupportedOperation("Download the output archive from the interactive notebook")

    def export(self, job: JobSpec, manifest_path: Path, output_dir: Path) -> tuple[Path, Path]:
        source = Path(job.source_dir)
        if not source.is_absolute():
            source = manifest_path.parent / source
        return export_colab_bundle(job, source, output_dir)
