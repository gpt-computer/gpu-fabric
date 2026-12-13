"""Process execution with timeouts, process-group termination, and logging."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecutionResult:
    command: tuple[str, ...]
    exit_code: int
    duration_seconds: float
    timed_out: bool
    log_path: Path | None = None

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def execute(
    command: list[str],
    *,
    working_dir: Path,
    env: Mapping[str, str] | None = None,
    timeout_seconds: int = 3600,
    log_path: Path | None = None,
    tick: Callable[[], None] | None = None,
    tick_interval: float = 5.0,
) -> ExecutionResult:
    """Execute a command with a hard timeout and optional heartbeat callback."""
    if not command:
        raise ValueError("command must not be empty")
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be >= 1")
    merged_env = {**os.environ, **env} if env else None
    log_handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
    popen_kwargs: dict[str, object] = {
        "cwd": working_dir,
        "env": merged_env,
    }
    if log_handle is not None:
        popen_kwargs.update({"stdout": log_handle, "stderr": subprocess.STDOUT, "text": True})
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    started = time.monotonic()
    process = subprocess.Popen(command, **popen_kwargs)  # type: ignore[call-overload]
    timed_out = False
    last_tick = started
    try:
        while process.poll() is None:
            now = time.monotonic()
            if now - started > timeout_seconds:
                timed_out = True
                _terminate(process)
                break
            if tick is not None and now - last_tick >= tick_interval:
                tick()
                last_tick = now
            time.sleep(0.1)
        exit_code = 124 if timed_out else int(process.wait())
    finally:
        if log_handle is not None:
            log_handle.close()
    return ExecutionResult(
        command=tuple(command),
        exit_code=exit_code,
        duration_seconds=time.monotonic() - started,
        timed_out=timed_out,
        log_path=log_path,
    )


def _terminate(process: subprocess.Popen) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:  # pragma: no cover - non-POSIX
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:  # pragma: no cover
                process.kill()
            process.wait()
    except ProcessLookupError:
        pass
