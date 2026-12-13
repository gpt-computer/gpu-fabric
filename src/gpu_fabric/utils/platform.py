"""Platform, architecture, and toolchain detection."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlatformInfo:
    system: str
    machine: str
    python_version: str
    os_release: str
    cpu_count: int | None
    is_linux: bool
    is_macos: bool
    is_windows: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "system": self.system,
            "machine": self.machine,
            "python_version": self.python_version,
            "os_release": self.os_release,
            "cpu_count": self.cpu_count,
            "is_linux": self.is_linux,
            "is_macos": self.is_macos,
            "is_windows": self.is_windows,
        }


def detect_platform() -> PlatformInfo:
    system = platform.system()
    return PlatformInfo(
        system=system,
        machine=platform.machine(),
        python_version=sys.version.split()[0],
        os_release=platform.release(),
        cpu_count=os.cpu_count(),
        is_linux=system == "Linux",
        is_macos=system == "Darwin",
        is_windows=system == "Windows",
    )


def tool_version(executable: str, *args: str, timeout: float = 10.0) -> str | None:
    path = shutil.which(executable)
    if path is None:
        return None
    from gpu_fabric.utils.subprocess import CommandError, run_command

    try:
        result = run_command([path, *args], timeout=timeout)
    except CommandError:
        return None
    text = result.combined_output.strip().splitlines()
    return text[0].strip() if text else ""


def total_memory_gb() -> float | None:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round(page_size * pages / (1024**3), 2)
    except (AttributeError, OSError, ValueError):
        return None


def home_directory() -> Path:
    return Path.home().expanduser()
