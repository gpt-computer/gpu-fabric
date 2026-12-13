from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import AuthenticationError, ProviderCommandError, ProviderUnavailable
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission
from gpu_fabric.security import bundle_source


class KaggleAdapter(BaseProvider):
    info = ProviderInfo(
        name="kaggle",
        execution="submit",
        supports_cpu=True,
        supports_gpu=True,
        description="Official Kaggle CLI kernel submission; account quota and hardware are provider-controlled.",
    )
    execution_mode = ExecutionMode.SUBMIT
    cost_model = CostModel.FREE_TIER

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="kaggle",
            execution_mode=ExecutionMode.SUBMIT,
            supports_cpu=True,
            supports_gpu=True,
            supports_scheduled_execution=True,
            supports_remote_execution=True,
            supports_status_tracking=True,
            supports_artifact_collection=True,
            supports_checkpoints=True,
            cost_model=CostModel.FREE_TIER,
            notes=(
                "Official Kaggle CLI kernels. Accelerator, quota, and runtime are provider "
                "controlled and not guaranteed. No interactive SSH."
            ),
        )

    def health_check(self) -> ProviderHealth:
        if shutil.which("kaggle") is None:
            return ProviderHealth(
                name="kaggle",
                healthy=False,
                detail="Kaggle CLI not installed (pip install 'gpu-fabric[kaggle]')",
                authenticated=False,
            )
        credential = (
            Path(os.environ.get("KAGGLE_CONFIG_DIR", "~/.kaggle")).expanduser() / "kaggle.json"
        )
        has_credentials = (
            bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
            or credential.is_file()
        )
        return ProviderHealth(
            name="kaggle",
            healthy=has_credentials,
            detail="CLI present; credentials detected"
            if has_credentials
            else "CLI present but no credentials detected",
            authenticated=has_credentials,
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        warnings = super().validate_job(job)
        if job.resources.minimum_vram_gb:
            warnings.append(
                "Kaggle cannot guarantee a specific VRAM amount; the worker verifies it at runtime"
            )
        if job.resources.accelerator == "nvidia" and not (
            job.kaggle.accelerator or job.resources.accelerator
        ):
            warnings.append("No Kaggle accelerator selected; GPU will not be enabled")
        return warnings

    def _run(self, args: list[str], timeout: int = 120) -> str:
        try:
            process = subprocess.run(
                args, capture_output=True, text=True, timeout=timeout, check=False
            )
        except FileNotFoundError as exc:
            raise ProviderUnavailable(
                "Kaggle CLI not found. Install with: pip install 'gpu-fabric[kaggle]'"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ProviderUnavailable(f"Kaggle CLI timed out: {' '.join(args)}") from exc
        output = (process.stdout or "") + (process.stderr or "")
        if process.returncode != 0:
            lowered = output.lower()
            if "authenticat" in lowered or "401" in lowered or "403" in lowered:
                raise AuthenticationError(output.strip() or "Kaggle authentication failed")
            raise ProviderCommandError(
                output.strip() or f"Kaggle command failed ({process.returncode})"
            )
        return output.strip()

    def _stage(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None
    ) -> tuple[Path, str]:
        if shutil.which("kaggle") is None:
            raise ProviderUnavailable(
                "Kaggle CLI not installed. Run: pip install 'gpu-fabric[kaggle]'"
            )
        username = job.kaggle.username or os.environ.get("KAGGLE_USERNAME", "")
        if not username:
            raise AuthenticationError(
                "Set kaggle.username in the manifest or KAGGLE_USERNAME in the environment"
            )
        generated_slug = re.sub(r"[^a-z0-9-]+", "-", job.id.lower()).strip("-")[:41]
        base_slug = job.kaggle.kernel_slug or generated_slug
        if job.resources.accelerator == "nvidia" and not job.kaggle.accelerator:
            accelerator = "NvidiaTeslaT4"
        else:
            accelerator = job.kaggle.accelerator
        if job.resources.accelerator == "none":
            accelerator = ""

        staging_name = run_id or f"{job.id}-{uuid.uuid4().hex[:8]}"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,127}", staging_name):
            raise ValueError("run_id contains unsupported path characters")
        # Each submission gets its own kernel ID, preventing concurrent runs of
        # the same logical job from overwriting one another in Kaggle.
        run_suffix = re.sub(r"[^a-z0-9]+", "", staging_name.lower())[-8:] or uuid.uuid4().hex[:8]
        slug = f"{base_slug[:41].rstrip('-')}-{run_suffix}"[:50]
        staging = state_dir / "staging" / staging_name
        staging.mkdir(parents=True, exist_ok=False)
        shutil.copy2(
            Path(__file__).resolve().parents[1] / "worker" / "kaggle_worker.py", staging / "main.py"
        )
        source = Path(job.source_dir)
        if not source.is_absolute():
            source = manifest_path.parent / source
        max_bytes = int(os.environ.get("GPU_FABRIC_SOURCE_MAX_BYTES", str(500 * 1024 * 1024)))
        bundle_source(source, staging / "source.zip", max_bytes=max_bytes)
        (staging / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")

        # Ask the official CLI to generate its current metadata template, then
        # override only the fields controlled by this manifest.
        self._run(["kaggle", "kernels", "init", "-p", str(staging)], timeout=30)
        metadata_path = staging / "kernel-metadata.json"
        if not metadata_path.is_file():
            raise ProviderCommandError("Kaggle CLI did not create kernel-metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.update(
            {
                "id": f"{username}/{slug}",
                "title": job.name[:80],
                "code_file": "main.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": True,
                "enable_gpu": job.resources.accelerator == "nvidia",
                "enable_internet": bool(job.kaggle.enable_internet),
                "machine_shape": accelerator or "",
            }
        )
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return staging, accelerator

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        staging, _ = self._stage(job, manifest_path, staging_dir.parent.parent, staging_dir.name)
        return staging

    def submit(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        staging, accelerator = self._stage(job, manifest_path, state_dir, run_id)
        args = [
            "kaggle",
            "kernels",
            "push",
            "-p",
            str(staging),
            "--timeout",
            str(job.execution.timeout_minutes * 60),
        ]
        if accelerator:
            args.extend(["--accelerator", accelerator])
        output = self._run(args, timeout=180)
        metadata = json.loads((staging / "kernel-metadata.json").read_text(encoding="utf-8"))
        external_id = str(metadata.get("id", ""))
        return Submission(
            external_id=external_id,
            message=output or "Kernel submitted",
            staging_dir=staging,
            provider_job_id=external_id,
        )

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        return self.submit(job, manifest_path, state_dir, run_id=run_id)

    def status(self, external_id: str) -> str:
        return self._run(["kaggle", "kernels", "status", external_id], timeout=60)

    def get_job_status(self, external_id: str) -> ProviderStatus:
        text = self.status(external_id)
        lowered = text.lower()
        if "complete" in lowered:
            state, terminal, succeeded = "succeeded", True, True
        elif "error" in lowered or "failed" in lowered or "cancel" in lowered:
            state, terminal, succeeded = "failed", True, False
        elif "running" in lowered:
            state, terminal, succeeded = "running", False, None
        elif "queued" in lowered or "pending" in lowered:
            state, terminal, succeeded = "queued", False, None
        else:
            state, terminal, succeeded = "submitted", False, None
        return ProviderStatus(
            external_id=external_id,
            state=state,
            message=text.strip(),
            raw=text,
            terminal=terminal,
            succeeded=succeeded,
        )

    def cancel_job(self, external_id: str) -> bool:
        from gpu_fabric.exceptions import UnsupportedOperation

        raise UnsupportedOperation(
            "Kaggle kernels can be stopped from the Kaggle UI; the CLI has no reliable "
            "documented cancel command, so gpu-fabric does not fake one"
        )

    def collect(self, external_id: str, destination: Path) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        self._run(["kaggle", "kernels", "output", external_id, "-p", str(destination)], timeout=300)
        return destination

    def collect_artifacts(self, external_id: str, destination: Path) -> Path:
        return self.collect(external_id, destination)
