"""Common provider execution contract.

Providers must declare *truthful* capabilities. Optional operations default to
raising :class:`UnsupportedOperation` rather than silently succeeding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode, ProviderHealth
from gpu_fabric.exceptions import UnsupportedOperation
from gpu_fabric.models import JobSpec


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    execution: str
    supports_cpu: bool
    supports_gpu: bool
    description: str
    live_capacity_known: bool = False


@dataclass(frozen=True)
class Submission:
    external_id: str
    message: str
    staging_dir: Path | None = None
    provider_job_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderStatus:
    external_id: str
    state: str
    message: str = ""
    raw: str = ""
    terminal: bool = False
    succeeded: bool | None = None


class ProviderAdapter(Protocol):
    info: ProviderInfo

    def capabilities(self) -> Capabilities: ...
    def health_check(self) -> ProviderHealth: ...
    def validate_job(self, job: JobSpec) -> list[str]: ...
    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path: ...
    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission: ...
    def get_job_status(self, external_id: str) -> ProviderStatus: ...
    def cancel_job(self, external_id: str) -> bool: ...
    def collect_artifacts(self, external_id: str, destination: Path) -> Path: ...
    def cleanup(self, external_id: str) -> None: ...


class BaseProvider:
    """Default contract implementation shared by concrete adapters."""

    info: ProviderInfo
    execution_mode: ExecutionMode = ExecutionMode.NONE
    cost_model: CostModel = CostModel.UNKNOWN

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name=self.info.name,
            execution_mode=self.execution_mode,
            supports_cpu=self.info.supports_cpu,
            supports_gpu=self.info.supports_gpu,
            cost_model=self.cost_model,
            notes=self.info.description,
        )

    def health_check(self) -> ProviderHealth:
        caps = self.capabilities()
        return ProviderHealth(
            name=caps.name,
            healthy=False,
            detail="No health probe implemented for this provider",
        )

    def validate_job(self, job: JobSpec) -> list[str]:
        caps = self.capabilities()
        warnings: list[str] = []
        if job.resources.accelerator == "nvidia" and not caps.supports_gpu:
            warnings.append(f"{caps.name} does not support NVIDIA GPU workloads")
        if job.resources.accelerator == "none" and not caps.supports_cpu:
            warnings.append(f"{caps.name} does not support CPU workloads")
        if caps.max_timeout_minutes and job.execution.timeout_minutes > caps.max_timeout_minutes:
            warnings.append(
                f"Requested timeout {job.execution.timeout_minutes}m exceeds "
                f"{caps.name} maximum {caps.max_timeout_minutes}m"
            )
        return warnings

    def prepare_job(self, job: JobSpec, manifest_path: Path, staging_dir: Path) -> Path:
        raise UnsupportedOperation(f"{self.info.name} does not implement prepare_job")

    def submit_job(
        self, job: JobSpec, manifest_path: Path, state_dir: Path, run_id: str | None = None
    ) -> Submission:
        raise UnsupportedOperation(f"{self.info.name} does not implement submit_job")

    def get_job_status(self, external_id: str) -> ProviderStatus:
        raise UnsupportedOperation(f"{self.info.name} does not implement get_job_status")

    def cancel_job(self, external_id: str) -> bool:
        raise UnsupportedOperation(f"{self.info.name} does not implement cancel_job")

    def collect_artifacts(self, external_id: str, destination: Path) -> Path:
        raise UnsupportedOperation(f"{self.info.name} does not implement collect_artifacts")

    def cleanup(self, external_id: str) -> None:
        """Best-effort provider cleanup. Default is a safe no-op."""
        return None
