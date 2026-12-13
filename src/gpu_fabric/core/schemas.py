"""Additional validated schemas that do not belong to a single provider."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WorkloadProfile(StrEnum):
    INFERENCE = "inference"
    FINE_TUNING = "fine-tuning"
    TRAINING = "training"
    EVALUATION = "evaluation"
    BATCH = "batch"


class TrainingProfile(BaseModel):
    """Validated PyTorch workload profile used by the GPU runtime helpers."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    profile: WorkloadProfile = WorkloadProfile.TRAINING
    mixed_precision: bool = True
    deterministic: bool = False
    batch_size: int = Field(default=8, ge=1, le=1_000_000)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=10_000)
    shard_index: int = Field(default=0, ge=0)
    shard_count: int = Field(default=1, ge=1)
    checkpoint_every_steps: int = Field(default=0, ge=0)
    metrics_path: str = "metrics.jsonl"

    @field_validator("shard_index")
    @classmethod
    def validate_shard_index(cls, value: int) -> int:
        if value < 0:
            raise ValueError("shard_index must be non-negative")
        return value

    def model_post_init(self, __context: object) -> None:  # noqa: D401 - pydantic hook
        if self.shard_index >= self.shard_count:
            raise ValueError("shard_index must be less than shard_count")
        if self.recommended_memory_gb() <= 0:  # pragma: no cover - defensive
            raise ValueError("invalid batch configuration")

    def recommended_memory_gb(self) -> float:
        """Rough working-set estimate used only for pre-flight warnings."""
        per_sample = 0.05 if self.profile is WorkloadProfile.INFERENCE else 0.2
        return self.batch_size * per_sample * self.gradient_accumulation_steps


class BuildTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    triple: str = Field(min_length=3, max_length=128)
    tested: bool = False
    note: str = ""

    @field_validator("triple")
    @classmethod
    def validate_triple(cls, value: str) -> str:
        allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")
        if not set(value.lower()) <= allowed:
            raise ValueError(f"Invalid target triple: {value!r}")
        return value
