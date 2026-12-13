"""Safe subprocess execution.

All gpu-fabric subprocess calls go through :func:`run_command`, which never uses
a shell, applies timeouts, captures output, and redacts credentials before
returning it to callers or logs.
"""

from __future__ import annotations

import os
import signal
import subprocess as _subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from gpu_fabric.exceptions import GpuFabricError
from gpu_fabric.security.secrets import redact_text
from gpu_fabric.security.validation import validate_command


class CommandError(GpuFabricError):
    """A command failed to start or exited non-zero."""

    def __init__(self, message: str, *, returncode: int | None = None, output: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.output = redact_text(output)


class CommandTimeout(CommandError):
    def __init__(self, message: str, *, returncode: int | None = None, output: str = "") -> None:
        super().__init__(message, returncode=returncode, output=output)
        self.retryable = True


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    duration_seconds: float = 0.0
    timed_out: bool = False
    environment: Mapping[str, str] = field(default_factory=dict)

    @property
    def combined_output(self) -> str:
        return redact_text((self.stdout or "") + (self.stderr or ""))

    def check(self) -> CommandResult:
        if self.timed_out:
            raise CommandTimeout(
                f"Command timed out: {' '.join(self.args)}",
                returncode=self.returncode,
                output=self.combined_output,
            )
        if self.returncode != 0:
            raise CommandError(
                f"Command failed ({self.returncode}): {' '.join(self.args)}",
                returncode=self.returncode,
                output=self.combined_output,
            )
        return self


def which(program: str) -> str | None:
    from shutil import which as _which

    return _which(program)


def run_command(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = 120.0,
    check: bool = False,
    stdin: int | None = _subprocess.DEVNULL,
) -> CommandResult:
    """Run a command without a shell and return a structured result."""
    command = validate_command(list(args))
    import time

    started = time.monotonic()
    environment = {**os.environ, **env} if env else None
    try:
        completed = _subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            stdin=stdin,
        )
        result = CommandResult(
            args=tuple(command),
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            duration_seconds=time.monotonic() - started,
            environment=env or {},
        )
    except _subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        result = CommandResult(
            args=tuple(command),
            returncode=-signal.SIGKILL,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=time.monotonic() - started,
            timed_out=True,
            environment=env or {},
        )
    except FileNotFoundError as exc:
        raise CommandError(f"Executable not found: {command[0]}") from exc
    except OSError as exc:
        raise CommandError(f"Could not start {command[0]}: {exc}") from exc
    if check:
        result.check()
    return result
