"""Queue helpers layered over the durable registry."""

from __future__ import annotations

from dataclasses import dataclass

from gpu_fabric.models import JobSpec, JobTicket
from gpu_fabric.registry.base import JobRegistry


@dataclass(frozen=True)
class QueueDepth:
    queued: int
    running: int
    retry_pending: int


class JobQueue:
    """A thin, testable view over registry-backed queue operations."""

    QUEUED_STATES = {"created", "validated", "queued", "retry_pending", "interrupted", "planned"}

    def __init__(self, registry: JobRegistry) -> None:
        self.registry = registry

    def enqueue(self, job: JobSpec, provider: str, *, idempotency_key: str | None = None) -> str:
        run_id = f"{job.id}-{idempotency_key}" if idempotency_key else job.id
        return self.registry.create(
            run_id,
            job.id,
            provider,
            job.model_dump(mode="json"),
            status="queued",
            idempotency_key=idempotency_key,
            priority=job.priority,
            max_retries=job.execution.retries,
        )

    def dequeue(self, owner: str, limit: int = 1) -> list[JobTicket]:
        return self.registry.claim(owner, limit=limit)

    def depth(self) -> QueueDepth:
        stats = self.registry.stats().get("by_status", {})
        return QueueDepth(
            queued=sum(stats.get(state, 0) for state in self.QUEUED_STATES),
            running=stats.get("running", 0) + stats.get("submitting", 0),
            retry_pending=stats.get("retry_pending", 0),
        )
