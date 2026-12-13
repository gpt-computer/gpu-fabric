"""File-based worker heartbeat used by long-running local workers."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path


class Heartbeat:
    """Write a JSON heartbeat file at a fixed interval.

    The heartbeat is intentionally filesystem based so ephemeral workers can
    expose liveness without an external service.
    """

    def __init__(self, path: Path, *, interval_seconds: float = 15.0) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.path = path
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._metadata: dict[str, object] = {}

    def _write(self) -> None:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "pid": __import__("os").getpid(),
            **self._metadata,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        temporary.replace(self.path)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._write()

    def start(self, **metadata: object) -> Heartbeat:
        self._metadata = metadata
        self._write()
        self._thread = threading.Thread(target=self._run, name="gpu-fabric-heartbeat", daemon=True)
        self._thread.start()
        return self

    def beat(self) -> None:
        self._write()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> Heartbeat:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def read_heartbeat(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def heartbeat_age_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    return max(0.0, time.time() - path.stat().st_mtime)


def make_beater(path: Path, interval_seconds: float = 15.0) -> Callable[[], None]:
    beater = Heartbeat(path, interval_seconds=interval_seconds).start()
    return beater.beat
