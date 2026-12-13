"""SQLite-backed durable job registry."""

from __future__ import annotations

import builtins
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from gpu_fabric.constants import DEFAULT_LEASE_SECONDS, JobState
from gpu_fabric.exceptions import RegistryError
from gpu_fabric.models import JobTicket
from gpu_fabric.registry.migrations import connect, migrate

# Legacy statuses kept for backwards compatibility with the original scaffold
# and existing on-disk databases. The scheduler uses :class:`JobState` values.
LEGACY_STATUSES = {
    "planned",
    "submitted",
    "running",
    "completed",
    "failed",
    "interrupted",
    "cancelled",
}
ALLOWED_STATUSES = {state.value for state in JobState} | LEGACY_STATUSES


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _plus_seconds(seconds: int, *, now: datetime | None = None) -> str:
    base = now or datetime.now(UTC)
    return (base + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def _validate_status(status: str) -> None:
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid run status: {status}")


class RunRegistry:
    """Persistent run/job registry with leases, attempts, events, and idempotency."""

    def __init__(self, database: Path | str):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        connection = connect(str(self.database))
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            migrate(connection)
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        return connect(str(self.database))

    # -- creation and mutation -------------------------------------------------
    def create(
        self,
        run_id: str,
        job_id: str,
        provider: str,
        manifest: dict[str, Any],
        status: str = "planned",
        message: str = "",
        *,
        idempotency_key: str | None = None,
        priority: int = 0,
        max_retries: int = 0,
        attempt: int = 0,
        output_dir: str | None = None,
        manifest_path: str | None = None,
    ) -> str:
        _validate_status(status)
        if idempotency_key:
            existing = self.find_by_idempotency(idempotency_key)
            if existing is not None:
                return str(existing["run_id"])
        now = utc_now()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT INTO runs(run_id,job_id,provider,status,message,manifest_json,"
                "priority,attempt,max_retries,idempotency_key,output_dir,manifest_path,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    job_id,
                    provider,
                    status,
                    message,
                    json.dumps(manifest, sort_keys=True),
                    priority,
                    attempt,
                    max_retries,
                    idempotency_key,
                    output_dir,
                    manifest_path,
                    now,
                    now,
                ),
            )
            self._insert_event(connection, run_id, "created", message, {})
            connection.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            connection.execute("ROLLBACK")
            if idempotency_key:
                existing = self.find_by_idempotency(idempotency_key)
                if existing is not None:
                    return str(existing["run_id"])
            raise RegistryError(f"Could not create run {run_id}: {exc}") from exc
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        return run_id

    def update(
        self,
        run_id: str,
        *,
        status: str | None = None,
        external_id: str | None = None,
        message: str | None = None,
        lease_owner: str | None = None,
        lease_expires_at: str | None = None,
        output_dir: str | None = None,
        failure_kind: str | None = None,
        manifest_path: str | None = None,
        clear_lease: bool = False,
    ) -> None:
        if status is not None:
            _validate_status(status)
        fields: builtins.list[str] = []
        values: builtins.list[Any] = []
        assignments = {
            "status": status,
            "external_id": external_id,
            "message": message,
            "lease_owner": lease_owner,
            "lease_expires_at": lease_expires_at,
            "output_dir": output_dir,
            "failure_kind": failure_kind,
            "manifest_path": manifest_path,
        }
        for key, value in assignments.items():
            if value is not None:
                fields.append(f"{key}=?")
                values.append(value)
        if clear_lease:
            fields.extend(["lease_owner=NULL", "lease_expires_at=NULL"])
        if not fields:
            return
        fields.append("updated_at=?")
        values.extend([utc_now(), run_id])
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                f"UPDATE runs SET {', '.join(fields)} WHERE run_id=?", values
            )
            if cursor.rowcount == 0:
                connection.execute("ROLLBACK")
                raise KeyError(f"Unknown run ID: {run_id}")
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    # -- reads -----------------------------------------------------------------
    def get(self, run_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        result = dict(row)
        result["manifest"] = json.loads(result.pop("manifest_json"))
        return result

    def list(self, limit: int = 50) -> builtins.list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        finally:
            connection.close()
        output = []
        for row in rows:
            item = dict(row)
            item.pop("manifest_json", None)
            output.append(item)
        return output

    def find_by_idempotency(self, key: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM runs WHERE idempotency_key=?", (key,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        result = dict(row)
        result["manifest"] = json.loads(result.pop("manifest_json"))
        return result

    # -- leases and claiming ---------------------------------------------------
    def claim(
        self,
        owner: str,
        limit: int = 1,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        *,
        now: datetime | None = None,
    ) -> builtins.list[JobTicket]:
        if limit < 1:
            return []
        current = now or datetime.now(UTC)
        now_iso = current.isoformat(timespec="seconds")
        expires = _plus_seconds(lease_seconds, now=current)
        claimable = (
            "'created'",
            "'validated'",
            "'queued'",
            "'retry_pending'",
            "'interrupted'",
            "'planned'",
        )
        connection = self._connect()
        tickets: builtins.list[JobTicket] = []
        try:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT run_id,job_id,provider,status,attempt,max_retries,idempotency_key "
                f"FROM runs WHERE status IN ({','.join(claimable)}) "
                "AND (lease_owner IS NULL OR lease_expires_at IS NULL OR lease_expires_at < ?) "
                "ORDER BY priority DESC, created_at ASC LIMIT ?",
                (now_iso, limit),
            ).fetchall()
            for row in rows:
                attempt = int(row["attempt"]) + 1
                cursor = connection.execute(
                    "UPDATE runs SET status=?, attempt=?, lease_owner=?, lease_expires_at=?, "
                    "updated_at=? WHERE run_id=? AND (lease_owner IS NULL OR "
                    "lease_expires_at IS NULL OR lease_expires_at < ?)",
                    (
                        JobState.SUBMITTING.value,
                        attempt,
                        owner,
                        expires,
                        now_iso,
                        row["run_id"],
                        now_iso,
                    ),
                )
                if cursor.rowcount == 1:
                    tickets.append(
                        JobTicket(
                            run_id=row["run_id"],
                            job_id=row["job_id"],
                            provider=row["provider"],
                            state=JobState.SUBMITTING.value,
                            attempt=attempt,
                            max_retries=int(row["max_retries"]),
                            lease_owner=owner,
                            lease_expires_at=expires,
                            idempotency_key=row["idempotency_key"],
                        )
                    )
                    self._insert_event(
                        connection,
                        row["run_id"],
                        "claimed",
                        f"claimed by {owner} attempt {attempt}",
                        {"owner": owner},
                    )
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        return tickets

    def renew_lease(
        self, run_id: str, owner: str, lease_seconds: int = DEFAULT_LEASE_SECONDS
    ) -> bool:
        expires = _plus_seconds(lease_seconds)
        connection = self._connect()
        try:
            cursor = connection.execute(
                "UPDATE runs SET lease_expires_at=?, updated_at=? WHERE run_id=? AND lease_owner=?",
                (expires, utc_now(), run_id, owner),
            )
            return cursor.rowcount == 1
        finally:
            connection.close()

    def release_lease(
        self,
        run_id: str,
        owner: str,
        *,
        status: str | None = None,
        message: str | None = None,
    ) -> bool:
        if status is not None:
            _validate_status(status)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            fields = ["lease_owner=NULL", "lease_expires_at=NULL", "updated_at=?"]
            values: builtins.list[Any] = [utc_now()]
            if status is not None:
                fields.append("status=?")
                values.append(status)
            if message is not None:
                fields.append("message=?")
                values.append(message)
            values.extend([run_id, owner])
            cursor = connection.execute(
                f"UPDATE runs SET {', '.join(fields)} WHERE run_id=? AND lease_owner=?",
                values,
            )
            connection.execute("COMMIT")
            return cursor.rowcount == 1
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def expire_leases(self, *, now: datetime | None = None) -> builtins.list[str]:
        current = now or datetime.now(UTC)
        now_iso = current.isoformat(timespec="seconds")
        connection = self._connect()
        expired: builtins.list[str] = []
        try:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                "SELECT run_id FROM runs WHERE lease_owner IS NOT NULL "
                "AND lease_expires_at IS NOT NULL AND lease_expires_at < ?",
                (now_iso,),
            ).fetchall()
            for row in rows:
                connection.execute(
                    "UPDATE runs SET status=?, lease_owner=NULL, lease_expires_at=NULL, "
                    "updated_at=? WHERE run_id=?",
                    (JobState.INTERRUPTED.value, now_iso, row["run_id"]),
                )
                self._insert_event(
                    connection,
                    row["run_id"],
                    "lease_expired",
                    "lease expired; job marked interrupted",
                    {},
                )
                expired.append(str(row["run_id"]))
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        return expired

    # -- events and attempts ---------------------------------------------------
    def _insert_event(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        event_type: str,
        message: str,
        data: dict[str, Any],
    ) -> None:
        connection.execute(
            "INSERT INTO events(run_id,event_type,message,data_json,created_at) VALUES(?,?,?,?,?)",
            (run_id, event_type, message, json.dumps(data, sort_keys=True), utc_now()),
        )

    def add_event(
        self,
        run_id: str,
        event_type: str,
        message: str = "",
        data: dict[str, Any] | None = None,
    ) -> None:
        connection = self._connect()
        try:
            self._insert_event(connection, run_id, event_type, message, data or {})
        finally:
            connection.close()

    def list_events(self, run_id: str, limit: int = 100) -> builtins.list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM events WHERE run_id=? ORDER BY event_id ASC LIMIT ?",
                (run_id, limit),
            ).fetchall()
        finally:
            connection.close()
        output = []
        for row in rows:
            item = dict(row)
            item["data"] = json.loads(item.pop("data_json") or "{}")
            output.append(item)
        return output

    def record_attempt(self, run_id: str, attempt: int, **fields: Any) -> None:
        allowed = {"state", "started_at", "finished_at", "exit_code", "message", "failure_kind"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unsupported attempt fields: {sorted(unknown)}")
        state = fields.get("state", "running")
        connection = self._connect()
        try:
            connection.execute(
                "INSERT INTO attempts(run_id,attempt,state,started_at,finished_at,exit_code,"
                "message,failure_kind) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id,attempt) DO UPDATE SET "
                "state=excluded.state, started_at=excluded.started_at, "
                "finished_at=excluded.finished_at, exit_code=excluded.exit_code, "
                "message=excluded.message, failure_kind=excluded.failure_kind",
                (
                    run_id,
                    attempt,
                    state,
                    fields.get("started_at", ""),
                    fields.get("finished_at", ""),
                    fields.get("exit_code"),
                    fields.get("message", ""),
                    fields.get("failure_kind"),
                ),
            )
        finally:
            connection.close()

    def list_attempts(self, run_id: str) -> builtins.list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM attempts WHERE run_id=? ORDER BY attempt ASC", (run_id,)
            ).fetchall()
        finally:
            connection.close()
        return [dict(row) for row in rows]

    # -- operations ------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        connection = self._connect()
        try:
            status_rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM runs GROUP BY status"
            ).fetchall()
            provider_rows = connection.execute(
                "SELECT provider, COUNT(*) AS count FROM runs GROUP BY provider"
            ).fetchall()
            total = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        finally:
            connection.close()
        return {
            "total": total,
            "by_status": {row["status"]: row["count"] for row in status_rows},
            "by_provider": {row["provider"]: row["count"] for row in provider_rows},
        }

    def backup(self, destination: Path) -> Path:
        destination = destination.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = sqlite3.connect(str(self.database))
        target = sqlite3.connect(str(destination))
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        return destination
