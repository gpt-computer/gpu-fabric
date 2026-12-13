"""Failure classification and lifecycle events."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FailureKind(StrEnum):
    """How a failure should be handled by the scheduler."""

    TRANSIENT = "transient"
    QUOTA = "quota"
    AUTHENTICATION = "authentication"
    INVALID_JOB = "invalid_job"
    PERMANENT = "permanent"
    UNKNOWN = "unknown"

    @property
    def retryable(self) -> bool:
        return self in {FailureKind.TRANSIENT, FailureKind.UNKNOWN}


class EventType(StrEnum):
    CREATED = "created"
    VALIDATED = "validated"
    QUEUED = "queued"
    CLAIMED = "claimed"
    SUBMITTED = "submitted"
    RUNNING = "running"
    CHECKPOINT = "checkpoint"
    RETRY_SCHEDULED = "retry_scheduled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    LEASE_RENEWED = "lease_renewed"
    LEASE_EXPIRED = "lease_expired"


def utc_now() -> datetime:
    return datetime.now(UTC)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


class Event(BaseModel):
    """A single persisted lifecycle event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: EventType
    message: str = ""
    timestamp: str = Field(default_factory=utc_now_iso)
    data: dict[str, Any] = Field(default_factory=dict)


class Classification(BaseModel):
    """Result of classifying an error into a scheduler decision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: FailureKind
    retryable: bool
    reason: str

    @classmethod
    def from_error(cls, error: BaseException) -> Classification:
        from gpu_fabric.exceptions import (
            AuthenticationError,
            InvalidJobError,
            PermanentProviderError,
            ProviderUnavailable,
            QuotaExceeded,
            TransientProviderError,
        )

        if isinstance(error, AuthenticationError):
            return cls(kind=FailureKind.AUTHENTICATION, retryable=False, reason=str(error))
        if isinstance(error, QuotaExceeded):
            return cls(kind=FailureKind.QUOTA, retryable=False, reason=str(error))
        if isinstance(error, InvalidJobError):
            return cls(kind=FailureKind.INVALID_JOB, retryable=False, reason=str(error))
        if isinstance(error, ProviderUnavailable):
            return cls(kind=FailureKind.TRANSIENT, retryable=True, reason=str(error))
        if isinstance(error, TransientProviderError):
            return cls(kind=FailureKind.TRANSIENT, retryable=True, reason=str(error))
        if isinstance(error, PermanentProviderError):
            return cls(kind=FailureKind.PERMANENT, retryable=False, reason=str(error))
        retryable = bool(getattr(error, "retryable", False))
        kind = FailureKind.TRANSIENT if retryable else FailureKind.UNKNOWN
        return cls(kind=kind, retryable=retryable, reason=str(error))


def failure_kind_for(error: BaseException) -> FailureKind:
    return Classification.from_error(error).kind
