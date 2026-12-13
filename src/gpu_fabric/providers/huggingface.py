"""Hugging Face Spaces / ZeroGPU adapter (honest, inference-oriented).

ZeroGPU exposes shared, quota-limited GPU time to Spaces. It is **not** a general
dedicated GPU server and has no public API to submit arbitrary long-lived training
jobs. This adapter therefore provides capability checks and a reproducible handoff
bundle, and refuses to pretend it can run unattended training.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission


class HuggingFaceAdapter(BaseProvider):
    info = ProviderInfo(
        name="huggingface",
        execution="manual",
        supports_cpu=False,
        supports_gpu=True,
        description="Hugging Face Spaces/ZeroGPU handoff; inference-oriented and quota-limited.",
    )
    execution_mode = ExecutionMode.MANUAL
    cost_model = CostModel.FREE_TIER

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="huggingface",
            execution_mode=ExecutionMode.MANUAL,
            supports_cpu=False,
            supports_gpu=True,
            supports_ssh=False,
            supports_scheduled_execution=False,
            supports_remote_execution=False,
            supports_status_tracking=False,
            supports_artifact_collection=False,
            supports_checkpoints=True,
            supports_custom_docker=True,
            cost_model=CostModel.FREE_TIER,
            max_timeout_minutes=300,
            notes=(
                "ZeroGPU is shared, quota-limited, inference-oriented GPU time for Spaces. "
                "It is not a dedicated training server and has no public job-submit API."
            ),
        )

    def health_check(self) -> ProviderHealth:
        import os

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        return ProviderHealth(
            name="huggingface",
            healthy=bool(token),
            detail="HF token detected" if token else "No HF_TOKEN detected (optional)",
            authenticated=bool(token),
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        warnings = super().validate_job(job)
        if job.kind in {"gpu-training"} or job.execution.timeout_minutes > 300:
            warnings.append(
                "ZeroGPU is not designed for long training jobs; prefer Kaggle/Colab/local "
                "for training and use ZeroGPU only for inference."
            )
        if not job.kaggle.enable_internet:
            warnings.append("Spaces generally require network access for model downloads")
        return warnings

    def render_space_snippet(self, job: JobSpec) -> str:
        lines = [
            "import spaces",
            "",
            f"@spaces.GPU(duration={min(job.execution.timeout_minutes * 60, 300)})",
            f"def run_{job.id.replace('-', '_')}():",
            "    # gpu-fabric: review and adapt the workload before deploying.",
            "    import subprocess",
            f"    subprocess.run({job.command!r}, check=True)",
            "",
        ]
        return "\n".join(lines)

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        staging_dir.mkdir(parents=True, exist_ok=True)
        source = Path(job.source_dir)
        if not source.is_absolute():
            source = manifest_path.parent / source
        if source.is_dir():
            target = staging_dir / "source"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(
                source, target, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__")
            )
        (staging_dir / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        (staging_dir / "zero_gpu_snippet.py").write_text(
            self.render_space_snippet(job), encoding="utf-8"
        )
        (staging_dir / "README.md").write_text(
            "# gpu-fabric Hugging Face ZeroGPU handoff\n\n"
            "Create a Space with a ZeroGPU runtime, copy the source and "
            "`zero_gpu_snippet.py`, and adapt the function for inference. ZeroGPU "
            "enforces shared quotas and is not a dedicated training server.\n",
            encoding="utf-8",
        )
        return staging_dir

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation(
            "Hugging Face ZeroGPU has no public API for submitting arbitrary jobs. "
            "Use prepare_job to produce a Space handoff bundle."
        )

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        return self.submit(job, manifest_path, state_dir)

    def get_job_status(self, external_id: str) -> ProviderStatus:
        return ProviderStatus(
            external_id=external_id,
            state="manual",
            message="Inspect the Space runtime logs in the Hugging Face UI",
            terminal=False,
            succeeded=None,
        )

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation("Stop the Space from the Hugging Face UI")
