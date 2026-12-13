"""SQLite schema creation and forward-only migrations."""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 2

_RUN_COLUMNS: dict[str, str] = {
    "priority": "INTEGER NOT NULL DEFAULT 0",
    "attempt": "INTEGER NOT NULL DEFAULT 0",
    "max_retries": "INTEGER NOT NULL DEFAULT 0",
    "idempotency_key": "TEXT",
    "lease_owner": "TEXT",
    "lease_expires_at": "TEXT",
    "output_dir": "TEXT",
    "failure_kind": "TEXT",
    "manifest_path": "TEXT",
}


def connect(database: str) -> sqlite3.Connection:
    connection = sqlite3.connect(database, timeout=30, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def _table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}


def _create_runs(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            status TEXT NOT NULL,
            external_id TEXT,
            message TEXT NOT NULL DEFAULT '',
            manifest_json TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 0,
            attempt INTEGER NOT NULL DEFAULT 0,
            max_retries INTEGER NOT NULL DEFAULT 0,
            idempotency_key TEXT,
            lease_owner TEXT,
            lease_expires_at TEXT,
            output_dir TEXT,
            failure_kind TEXT,
            manifest_path TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def _create_auxiliary(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            message TEXT NOT NULL DEFAULT '',
            data_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS attempts (
            run_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            state TEXT NOT NULL,
            started_at TEXT NOT NULL DEFAULT '',
            finished_at TEXT NOT NULL DEFAULT '',
            exit_code INTEGER,
            message TEXT NOT NULL DEFAULT '',
            failure_kind TEXT,
            PRIMARY KEY(run_id, attempt),
            FOREIGN KEY(run_id) REFERENCES runs(run_id) ON DELETE CASCADE
        )
        """
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_runs_job_id ON runs(job_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_runs_lease ON runs(lease_expires_at)")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_idempotency "
        "ON runs(idempotency_key) WHERE idempotency_key IS NOT NULL"
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, event_id)")


def migrate(connection: sqlite3.Connection) -> int:
    """Create or upgrade the registry schema. Returns the resulting version."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        has_runs = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runs'"
        ).fetchone()
        if not has_runs:
            _create_runs(connection)
        else:
            existing = _table_columns(connection, "runs")
            for column, definition in _RUN_COLUMNS.items():
                if column not in existing:
                    connection.execute(f"ALTER TABLE runs ADD COLUMN {column} {definition}")
        _create_auxiliary(connection)
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    return SCHEMA_VERSION
