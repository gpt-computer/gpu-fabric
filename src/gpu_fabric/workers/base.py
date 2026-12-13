"""Common worker execution contract."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from gpu_fabric.workers.executor import ExecutionResult


class Worker(Protocol):
    name: str

    def prepare(self, working_dir: Path) -> None: ...
    def execute(
        self, command: list[str], *, working_dir: Path, timeout_seconds: int
    ) -> ExecutionResult: ...
    def cleanup(self) -> None: ...
