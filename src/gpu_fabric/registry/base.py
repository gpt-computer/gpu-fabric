"""Storage interface for the job registry.

The scheduler depends on this protocol rather than SQLite directly, so future
backends can be added without touching scheduling logic.
"""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any, Protocol

from gpu_fabric.models import JobTicket


class JobRegistry(Protocol):
    def create(
        self,
        run_id: str,
        job_id: str,
        provider: str,
        manifest: dict[str, Any],
        status: str = ...,
        message: str = ...,
        *,
        idempotency_key: str | None = ...,
        priority: int = ...,
        max_retries: int = ...,
        attempt: int = ...,
        output_dir: str | None = ...,
        manifest_path: str | None = ...,
    ) -> str: ...

    def update(
        self,
        run_id: str,
        *,
        status: str | None = ...,
        external_id: str | None = ...,
        message: str | None = ...,
        lease_owner: str | None = ...,
        lease_expires_at: str | None = ...,
        output_dir: str | None = ...,
        failure_kind: str | None = ...,
        manifest_path: str | None = ...,
        clear_lease: bool = ...,
    ) -> None: ...

    def get(self, run_id: str) -> dict[str, Any] | None: ...

    def list(self, limit: int = ...) -> builtins.list[dict[str, Any]]: ...

    def claim(
        self, owner: str, limit: int = ..., lease_seconds: int = ..., *, now: Any = ...
    ) -> builtins.list[JobTicket]: ...

    def renew_lease(self, run_id: str, owner: str, lease_seconds: int = ...) -> bool: ...

    def release_lease(
        self,
        run_id: str,
        owner: str,
        *,
        status: str | None = ...,
        message: str | None = ...,
    ) -> bool: ...

    def expire_leases(self, *, now: Any = ...) -> builtins.list[str]: ...

    def add_event(
        self,
        run_id: str,
        event_type: str,
        message: str = ...,
        data: dict[str, Any] | None = ...,
    ) -> None: ...

    def list_events(self, run_id: str, limit: int = ...) -> builtins.list[dict[str, Any]]: ...

    def record_attempt(self, run_id: str, attempt: int, **fields: Any) -> None: ...

    def list_attempts(self, run_id: str) -> builtins.list[dict[str, Any]]: ...

    def find_by_idempotency(self, key: str) -> dict[str, Any] | None: ...

    def stats(self) -> dict[str, Any]: ...

    def backup(self, destination: Path) -> Path: ...
