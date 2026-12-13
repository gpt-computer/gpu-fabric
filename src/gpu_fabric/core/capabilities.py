"""Provider capability declarations.

Capabilities are *claims* about what an adapter can do. They must remain
truthful: an adapter must never advertise SSH, scheduled execution, checkpoint
support, or artifact collection that it does not actually implement.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ExecutionMode(StrEnum):
    LOCAL = "local"
    SUBMIT = "submit"
    MANUAL = "manual"
    NONE = "none"


class CostModel(StrEnum):
    FREE = "free"
    FREE_TIER = "free_tier"
    PAID = "paid"
    UNKNOWN = "unknown"


class Capabilities(BaseModel):
    """A truthful description of an adapter's supported operations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    execution_mode: ExecutionMode
    supports_cpu: bool = False
    supports_gpu: bool = False
    supports_ssh: bool = False
    supports_scheduled_execution: bool = False
    supports_remote_execution: bool = False
    supports_status_tracking: bool = False
    supports_cancellation: bool = False
    supports_artifact_collection: bool = False
    supports_checkpoints: bool = False
    supports_custom_docker: bool = False
    cost_model: CostModel = CostModel.UNKNOWN
    max_timeout_minutes: int | None = Field(default=None, ge=1)
    notes: str = ""

    def requires_payment(self) -> bool:
        return self.cost_model is CostModel.PAID


class ProviderHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    healthy: bool
    detail: str = ""
    checked_at: str = ""
    authenticated: bool | None = None
    quota_remaining: int | None = None
