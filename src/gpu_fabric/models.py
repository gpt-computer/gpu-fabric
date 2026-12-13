from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ResourceRequirements(StrictModel):
    accelerator: Literal["none", "nvidia"] = "none"
    cpu_cores: int = Field(default=2, ge=1, le=256)
    memory_gb: int = Field(default=4, ge=1, le=2048)
    minimum_vram_gb: int | None = Field(default=None, ge=1, le=2048)

    @model_validator(mode="after")
    def check_accelerator(self) -> ResourceRequirements:
        if self.minimum_vram_gb is not None and self.accelerator != "nvidia":
            raise ValueError("minimum_vram_gb is only valid when accelerator is 'nvidia'")
        return self


class RuntimeSpec(StrictModel):
    python: str = "3.11"
    pip_dependencies: list[str] = Field(default_factory=list)

    @field_validator("pip_dependencies")
    @classmethod
    def validate_dependencies(cls, values: list[str]) -> list[str]:
        for item in values:
            if not item or item.startswith(("-", ".", "/")) or "\n" in item:
                raise ValueError(f"Invalid pip dependency declaration: {item!r}")
        return values


class ExecutionSpec(StrictModel):
    timeout_minutes: int = Field(default=180, ge=1, le=720)
    checkpoint_interval_minutes: int = Field(default=10, ge=0, le=720)
    retries: int = Field(default=1, ge=0, le=5)


class ArtifactStoreSpec(StrictModel):
    backend: Literal["local", "huggingface"] = "local"
    required: bool = False
    repo_id: str | None = None
    repo_type: Literal["model", "dataset"] = "dataset"
    token_secret_name: str = "HF_TOKEN"
    checkpoint_key: str | None = None

    @field_validator("checkpoint_key")
    @classmethod
    def validate_checkpoint_key(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}", value):
            raise ValueError(
                "artifact_store.checkpoint_key must be 2-64 safe identifier characters"
            )
        return value

    @model_validator(mode="after")
    def check_remote_store(self) -> ArtifactStoreSpec:
        if self.backend == "huggingface" and not self.repo_id:
            raise ValueError("artifact_store.repo_id is required for the huggingface backend")
        if self.required and self.backend == "local":
            raise ValueError("required remote checkpoint persistence needs a remote backend")
        return self


class CostPolicy(StrictModel):
    maximum_cost_usd: Decimal = Decimal("0")
    allow_interruptions: bool = True
    require_checkpointing: bool = True

    @field_validator("maximum_cost_usd")
    @classmethod
    def enforce_zero_cost(cls, value: Decimal) -> Decimal:
        if value != Decimal("0"):
            raise ValueError("gpu-fabric v0.1 enforces maximum_cost_usd: 0; paid jobs are rejected")
        return value


class KaggleSpec(StrictModel):
    username: str = ""
    kernel_slug: str = ""
    accelerator: str = ""
    enable_internet: bool = True

    @field_validator("kernel_slug")
    @classmethod
    def validate_slug(cls, value: str) -> str:
        if value and not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,49}", value):
            raise ValueError(
                "kaggle.kernel_slug must be 2-50 lowercase letters, digits, or hyphens"
            )
        return value


class JobSpec(StrictModel):
    schema_version: Literal["1.0"]
    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["gpu-training", "gpu-inference", "cpu-build", "dataset-processing", "evaluation"]
    source_dir: str = "."
    command: list[str] = Field(min_length=1)
    resources: ResourceRequirements = Field(default_factory=ResourceRequirements)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    outputs: list[str] = Field(default_factory=list)
    artifact_store: ArtifactStoreSpec = Field(default_factory=ArtifactStoreSpec)
    policy: CostPolicy = Field(default_factory=CostPolicy)
    kaggle: KaggleSpec = Field(default_factory=KaggleSpec)
    priority: int = Field(default=0, ge=0, le=100)
    tags: list[str] = Field(default_factory=list)

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, values: list[str]) -> list[str]:
        for item in values:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}", item):
                raise ValueError(f"Invalid tag: {item!r}")
        return values

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}", value):
            raise ValueError(
                "id must contain only letters, digits, '.', '_' and '-' and start alphanumeric"
            )
        return value

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: list[str]) -> list[str]:
        if any(not part or "\x00" in part for part in value):
            raise ValueError("command must be a non-empty list of non-empty arguments")
        return value

    @field_validator("source_dir")
    @classmethod
    def validate_source_dir(cls, value: str) -> str:
        if not value or "\x00" in value:
            raise ValueError("source_dir must be a non-empty path")
        return value


class JobSetSpec(StrictModel):
    schema_version: Literal["1.0"]
    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    jobs: list[str] = Field(min_length=1, max_length=100)
    max_parallel_submissions: int = Field(default=1, ge=1, le=4)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}", value):
            raise ValueError(
                "id must contain only letters, digits, '.', '_' and '-' and start alphanumeric"
            )
        return value

    @field_validator("jobs")
    @classmethod
    def validate_jobs(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("jobs must not contain duplicate manifest paths")
        for value in values:
            path = Path(value)
            if not value or path.is_absolute() or ".." in path.parts or "\x00" in value:
                raise ValueError("job manifest paths must be relative and must not contain '..'")
        return values


class ResourcePolicy(StrictModel):
    """Organization-level resource and cost policy.

    The defaults are deliberately fail-closed: no paid compute, no unknown-cost
    providers, and checkpointing required for long-running jobs.
    """

    maximum_cost_usd: Decimal = Decimal("0")
    automatic_paid_fallback: bool = False
    require_checkpointing_for_long_jobs: bool = True
    allow_unknown_provider_cost: bool = False
    long_job_threshold_minutes: int = Field(default=60, ge=1, le=1440)
    maximum_execution_minutes: int = Field(default=720, ge=1, le=10080)
    maximum_worker_concurrency: int = Field(default=4, ge=1, le=64)
    maximum_memory_gb: int = Field(default=2048, ge=1, le=8192)
    maximum_retries: int = Field(default=3, ge=0, le=20)
    artifact_limit_bytes: int = Field(default=500 * 1024 * 1024, ge=1)
    checkpoint_retention: int = Field(default=3, ge=1, le=100)
    allowed_providers: list[str] = Field(default_factory=list)
    allow_network: bool = True

    @field_validator("maximum_cost_usd")
    @classmethod
    def validate_cost(cls, value: Decimal) -> Decimal:
        if value < Decimal("0"):
            raise ValueError("maximum_cost_usd must be non-negative")
        return value


class AttemptRecord(StrictModel):
    """One execution attempt for a job."""

    attempt: int = Field(ge=1)
    state: str
    started_at: str = ""
    finished_at: str = ""
    exit_code: int | None = None
    message: str = ""
    failure_kind: str | None = None


class JobTicket(StrictModel):
    """A claimed unit of scheduler work."""

    run_id: str
    job_id: str
    provider: str
    state: str
    attempt: int
    max_retries: int
    lease_owner: str | None = None
    lease_expires_at: str | None = None
    idempotency_key: str | None = None
