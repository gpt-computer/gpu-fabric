"""CPU capability helpers."""

from __future__ import annotations

import os
from typing import Any

from gpu_fabric.hardware import detect_hardware


def cpu_summary(*, hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    detected = hardware if hardware is not None else detect_hardware(include_torch=False)
    return {
        "model": detected.get("cpu_model"),
        "logical_count": detected.get("cpu_count") or os.cpu_count(),
        "memory_gb": detected.get("memory_gb"),
        "machine": detected.get("machine"),
        "os": detected.get("os"),
    }


def cpu_satisfies(
    job_cores: int, job_memory_gb: int, *, hardware: dict[str, Any] | None = None
) -> bool:
    summary = cpu_summary(hardware=hardware)
    if summary["logical_count"] is not None and summary["logical_count"] < job_cores:
        return False
    if summary["memory_gb"] is not None and summary["memory_gb"] < job_memory_gb:
        return False
    return True
