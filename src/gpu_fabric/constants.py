"""Shared constants for gpu-fabric.

Keeping these in one module avoids scattered magic strings and makes the
lifecycle/storage contracts explicit and testable.
"""

from __future__ import annotations

from enum import StrEnum

APP_NAME = "gpu-fabric"
DEFAULT_STATE_DIRNAME = ".gpu-fabric"
REGISTRY_FILENAME = "registry.sqlite3"
CHECKPOINT_DIRNAME = "checkpoints"
ARTIFACT_DIRNAME = "artifacts"
STAGING_DIRNAME = "staging"
RUNS_DIRNAME = "runs"
LOGS_DIRNAME = "logs"

SCHEMA_VERSION = "1.0"

#: Exit codes exposed by the CLI. Typer/Click uses 2 for usage errors natively.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3
EXIT_TIMEOUT = 124


class JobState(StrEnum):
    """Explicit job lifecycle.

    Transitions are validated in :mod:`gpu_fabric.core.lifecycle`.
    """

    CREATED = "created"
    VALIDATED = "validated"
    QUEUED = "queued"
    SUBMITTING = "submitting"
    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    RETRY_PENDING = "retry_pending"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


TERMINAL_STATES: frozenset[JobState] = frozenset(
    {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}
)

#: Allowed transitions for the lifecycle state machine.
VALID_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.CREATED: frozenset({JobState.VALIDATED, JobState.CANCELLED, JobState.FAILED}),
    JobState.VALIDATED: frozenset({JobState.QUEUED, JobState.CANCELLED, JobState.FAILED}),
    JobState.QUEUED: frozenset(
        {JobState.SUBMITTING, JobState.CANCELLED, JobState.INTERRUPTED, JobState.FAILED}
    ),
    JobState.SUBMITTING: frozenset(
        {
            JobState.RUNNING,
            JobState.QUEUED,
            JobState.FAILED,
            JobState.RETRY_PENDING,
            JobState.CANCELLED,
            JobState.INTERRUPTED,
        }
    ),
    JobState.RUNNING: frozenset(
        {
            JobState.CHECKPOINTING,
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.RETRY_PENDING,
            JobState.CANCELLED,
            JobState.INTERRUPTED,
        }
    ),
    JobState.CHECKPOINTING: frozenset(
        {JobState.RUNNING, JobState.FAILED, JobState.INTERRUPTED, JobState.CANCELLED}
    ),
    JobState.RETRY_PENDING: frozenset(
        {JobState.QUEUED, JobState.CANCELLED, JobState.FAILED, JobState.INTERRUPTED}
    ),
    JobState.INTERRUPTED: frozenset(
        {JobState.QUEUED, JobState.RETRY_PENDING, JobState.FAILED, JobState.CANCELLED}
    ),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset({JobState.RETRY_PENDING}),
    JobState.CANCELLED: frozenset(),
}

#: Default resource policy. This is intentionally fail-closed for paid compute.
DEFAULT_MAXIMUM_COST_USD = "0"
DEFAULT_ARTIFACT_LIMIT_BYTES = 500 * 1024 * 1024
DEFAULT_CHECKPOINT_RETENTION = 3
DEFAULT_LEASE_SECONDS = 300
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_WORKERS = 4
