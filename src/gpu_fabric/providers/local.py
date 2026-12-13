from __future__ import annotations

import json
import os
import signal
import subprocess
from pathlib import Path

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.hardware import detect_hardware
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider, ProviderInfo, ProviderStatus, Submission
from gpu_fabric.registry import utc_now


class LocalAdapter(BaseProvider):
    info = ProviderInfo(
        name="local",
        execution="local",
        supports_cpu=True,
        supports_gpu=True,
        description="Executes the manifest command on this machine after explicit user confirmation.",
        live_capacity_known=True,
    )
    execution_mode = ExecutionMode.LOCAL
    cost_model = CostModel.FREE

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="local",
            execution_mode=ExecutionMode.LOCAL,
            supports_cpu=True,
            supports_gpu=True,
            supports_ssh=False,
            supports_scheduled_execution=True,
            supports_remote_execution=False,
            supports_status_tracking=True,
            supports_cancellation=True,
            supports_artifact_collection=True,
            supports_checkpoints=True,
            cost_model=CostModel.FREE,
            notes="Runs on the current machine only; no provider cost.",
        )

    def health_check(self) -> ProviderHealth:
        hardware = detect_hardware()
        return ProviderHealth(
            name="local",
            healthy=True,
            detail=(
                f"cuda_available={hardware.get('cuda_available')} gpu={hardware.get('gpu_name')}"
            ),
            authenticated=True,
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        warnings = super().validate_job(job)
        source = Path(job.source_dir)
        if not source.expanduser().exists():
            warnings.append(f"Source directory does not exist yet: {source}")
        return warnings

    def submit(self, job: JobSpec, manifest_path: Path, state_dir: Path) -> Submission:
        raise UnsupportedOperation("Use run_local() after explicit --confirm-local acknowledgement")

    def run_local(
        self,
        job: JobSpec,
        manifest_path: Path,
        output_dir: Path,
        *,
        log_path: Path | None = None,
    ) -> int:
        source = Path(job.source_dir)
        if not source.is_absolute():
            source = manifest_path.parent / source
        source = source.resolve()
        if not source.is_dir():
            raise ValueError(f"Job source directory does not exist: {source}")
        output_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["GPU_FABRIC_OUTPUT_DIR"] = str(output_dir.resolve())
        env["GPU_FABRIC_JOB_ID"] = job.id
        environment = {
            "job_id": job.id,
            "started_at": utc_now(),
            "source_dir": str(source),
            "output_dir": str(output_dir.resolve()),
            "hardware": detect_hardware(),
            "command": job.command,
        }
        (output_dir / "environment.json").write_text(
            json.dumps(environment, indent=2, default=str), encoding="utf-8"
        )
        log_handle = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("a", encoding="utf-8")
        popen_kwargs: dict[str, object] = {
            "cwd": source,
            "env": env,
        }
        if log_handle is not None:
            popen_kwargs.update({"stdout": log_handle, "stderr": subprocess.STDOUT, "text": True})
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        process = subprocess.Popen(job.command, **popen_kwargs)  # type: ignore[call-overload]
        timeout_seconds = job.execution.timeout_minutes * 60
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _terminate(process)
            return 124
        finally:
            if log_handle is not None:
                log_handle.close()

    def get_job_status(self, external_id: str) -> ProviderStatus:
        return ProviderStatus(
            external_id=external_id,
            state="local",
            message="Local execution is synchronous; inspect the run registry",
            terminal=True,
            succeeded=None,
        )

    def status(self, external_id: str) -> str:
        return "local execution is synchronous; inspect the run registry"

    def collect(self, external_id: str, destination: Path) -> Path:
        source = Path(external_id)
        if source.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            return source
        raise UnsupportedOperation("Local output is already stored in the run output directory")

    def collect_artifacts(self, external_id: str, destination: Path) -> Path:
        return self.collect(external_id, destination)

    def cancel_job(self, external_id: str) -> bool:
        return False


def _terminate(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:  # pragma: no cover - non-POSIX
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:  # pragma: no cover
                process.kill()
            process.wait()
    except ProcessLookupError:
        pass
