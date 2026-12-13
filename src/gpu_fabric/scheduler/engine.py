"""Durable, lease-based scheduler engine."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from gpu_fabric.constants import DEFAULT_LEASE_SECONDS, JobState
from gpu_fabric.core.capabilities import Capabilities
from gpu_fabric.core.events import Classification
from gpu_fabric.exceptions import LeaseError, SchedulerError
from gpu_fabric.models import JobSpec, JobTicket, ResourcePolicy
from gpu_fabric.registry.base import JobRegistry
from gpu_fabric.scheduler.policies import enforce_job_policy
from gpu_fabric.scheduler.retry import RetryPolicy


@dataclass(frozen=True)
class SchedulerStats:
    total: int
    by_status: dict[str, int]
    by_provider: dict[str, int]


class Scheduler:
    """Coordinates durable jobs.

    The scheduler never talks to a provider directly; callers execute the
    claimed work and report success/failure back. This keeps provider-specific
    logic out of the core and makes the scheduler easy to test.
    """

    def __init__(
        self,
        registry: JobRegistry,
        capabilities: Mapping[str, Capabilities],
        *,
        policy: ResourcePolicy | None = None,
        owner: str | None = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be >= 1")
        self.registry = registry
        self.capabilities = dict(capabilities)
        self.policy = policy or ResourcePolicy()
        self.owner = owner or f"scheduler-{uuid.uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self.retry_policy = retry_policy or RetryPolicy(max_attempts=self.policy.maximum_retries)

    # -- creation --------------------------------------------------------------
    def create_job(
        self,
        job: JobSpec,
        provider: str,
        *,
        idempotency_key: str | None = None,
    ) -> str:
        caps = self.capabilities.get(provider)
        if caps is None:
            raise SchedulerError(f"Unknown provider: {provider}")
        if job.resources.accelerator == "nvidia" and not caps.supports_gpu:
            raise SchedulerError(f"Provider {provider} does not support NVIDIA GPUs")
        if job.resources.accelerator == "none" and not caps.supports_cpu:
            raise SchedulerError(f"Provider {provider} does not support CPU workloads")
        enforce_job_policy(job, self.policy, caps)
        run_id = f"{job.id}-{uuid.uuid4().hex[:8]}"
        return self.registry.create(
            run_id,
            job.id,
            provider,
            job.model_dump(mode="json"),
            status=JobState.QUEUED.value,
            idempotency_key=idempotency_key,
            priority=job.priority,
            max_retries=job.execution.retries,
        )

    # -- claiming --------------------------------------------------------------
    def claim(self, limit: int = 1) -> list[JobTicket]:
        return self.registry.claim(self.owner, limit=limit, lease_seconds=self.lease_seconds)

    def job_for(self, ticket: JobTicket) -> JobSpec:
        record = self.registry.get(ticket.run_id)
        if record is None:
            raise SchedulerError(f"Unknown run: {ticket.run_id}")
        return JobSpec.model_validate(record["manifest"])

    def renew(self, ticket: JobTicket) -> bool:
        return self.registry.renew_lease(ticket.run_id, self.owner, self.lease_seconds)

    # -- lifecycle -------------------------------------------------------------
    def mark_running(self, ticket: JobTicket, *, output_dir: str | None = None) -> None:
        self.registry.update(
            ticket.run_id,
            status=JobState.RUNNING.value,
            output_dir=output_dir,
        )
        self.registry.record_attempt(
            ticket.run_id,
            ticket.attempt,
            state=JobState.RUNNING.value,
            started_at=_now(),
        )
        self.registry.add_event(ticket.run_id, "running", "execution started")

    def mark_checkpointing(self, ticket: JobTicket, message: str = "") -> None:
        self.registry.update(ticket.run_id, status=JobState.CHECKPOINTING.value, message=message)
        self.registry.add_event(ticket.run_id, "checkpoint", message)

    def mark_succeeded(self, ticket: JobTicket, *, message: str = "", exit_code: int = 0) -> None:
        self.registry.record_attempt(
            ticket.run_id,
            ticket.attempt,
            state=JobState.SUCCEEDED.value,
            finished_at=_now(),
            exit_code=exit_code,
            message=message,
        )
        self.registry.release_lease(
            ticket.run_id, self.owner, status=JobState.SUCCEEDED.value, message=message
        )
        self.registry.add_event(ticket.run_id, "succeeded", message, {"exit_code": exit_code})

    def mark_failed(
        self,
        ticket: JobTicket,
        error: BaseException | str,
        *,
        exit_code: int | None = None,
    ) -> str:
        if isinstance(error, BaseException):
            classification = Classification.from_error(error)
        else:
            from gpu_fabric.core.events import FailureKind

            classification = Classification(
                kind=FailureKind.UNKNOWN, retryable=False, reason=str(error)
            )
        self.registry.record_attempt(
            ticket.run_id,
            ticket.attempt,
            state=JobState.FAILED.value,
            finished_at=_now(),
            exit_code=exit_code,
            message=classification.reason,
            failure_kind=classification.kind.value,
        )
        self.registry.update(ticket.run_id, failure_kind=classification.kind.value)
        if self.retry_policy.should_retry(ticket.attempt, retryable=classification.retryable):
            delay = self.retry_policy.delay_for_attempt(ticket.attempt, jitter=0.0)
            message = (
                f"attempt {ticket.attempt} failed ({classification.kind.value}); "
                f"retry in {delay:.0f}s"
            )
            self.registry.release_lease(
                ticket.run_id, self.owner, status=JobState.RETRY_PENDING.value, message=message
            )
            self.registry.add_event(
                ticket.run_id,
                "retry_scheduled",
                message,
                {
                    "attempt": ticket.attempt,
                    "delay_seconds": delay,
                    "failure_kind": classification.kind.value,
                },
            )
            return JobState.RETRY_PENDING.value
        self.registry.release_lease(
            ticket.run_id, self.owner, status=JobState.FAILED.value, message=classification.reason
        )
        self.registry.add_event(
            ticket.run_id,
            "failed",
            classification.reason,
            {"failure_kind": classification.kind.value, "exit_code": exit_code},
        )
        return JobState.FAILED.value

    def mark_interrupted(self, ticket: JobTicket, message: str = "interrupted") -> None:
        self.registry.release_lease(
            ticket.run_id, self.owner, status=JobState.INTERRUPTED.value, message=message
        )
        self.registry.add_event(ticket.run_id, "interrupted", message)

    def cancel(self, run_id: str, *, reason: str = "cancelled by user") -> bool:
        record = self.registry.get(run_id)
        if record is None:
            return False
        status = record["status"]
        if status in {JobState.SUCCEEDED.value, JobState.FAILED.value, JobState.CANCELLED.value}:
            return False
        self.registry.update(
            run_id, status=JobState.CANCELLED.value, message=reason, clear_lease=True
        )
        self.registry.add_event(run_id, "cancelled", reason)
        return True

    def recover_expired(self) -> list[str]:
        expired = self.registry.expire_leases()
        return expired

    def stats(self) -> SchedulerStats:
        raw = self.registry.stats()
        return SchedulerStats(
            total=int(raw.get("total", 0)),
            by_status=dict(raw.get("by_status", {})),
            by_provider=dict(raw.get("by_provider", {})),
        )


def _now() -> str:
    from gpu_fabric.registry import utc_now

    return utc_now()


__all__ = ["Scheduler", "SchedulerStats", "LeaseError"]
