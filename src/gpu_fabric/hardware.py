"""GPU, CPU, memory, disk, and runtime capability detection."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

from gpu_fabric.utils.filesystem import free_disk_bytes


def _memory_gb() -> float | None:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return round(page_size * pages / (1024**3), 2)
    except (AttributeError, OSError, ValueError):
        return None


def _nvidia_smi() -> dict[str, Any]:
    data: dict[str, Any] = {
        "gpu_name": None,
        "gpu_memory_mb": None,
        "gpu_vendor": None,
        "gpu_architecture": None,
        "driver_version": None,
        "cuda_driver_version": None,
    }
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return data
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        first = [part.strip() for part in completed.stdout.strip().splitlines()[0].split(",")]
        if len(first) >= 1:
            data["gpu_name"] = first[0] or None
        if len(first) >= 2:
            data["gpu_memory_mb"] = int(first[1])
        if len(first) >= 3:
            data["gpu_architecture"] = first[2] or None
        if len(first) >= 4:
            data["driver_version"] = first[3] or None
        if data["gpu_name"]:
            data["gpu_vendor"] = _vendor_from_name(str(data["gpu_name"]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return data


def _vendor_from_name(name: str) -> str:
    lowered = name.lower()
    if any(
        token in lowered
        for token in ("nvidia", "tesla", "geforce", "quadro", "a100", "h100", "t4", "v100", "l4")
    ):
        return "nvidia"
    if any(token in lowered for token in ("amd", "radeon", "instinct")):
        return "amd"
    if any(token in lowered for token in ("apple", "m1", "m2", "m3", "m4")):
        return "apple"
    if any(token in lowered for token in ("intel", "arc")):
        return "intel"
    return "unknown"


def _torch_info(include: bool) -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_available": False,
        "torch_version": None,
        "cuda_runtime_version": None,
        "cuda_available": False,
        "accelerators": [],
    }
    if not include:
        return info
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return info
    info["torch_available"] = True
    info["torch_version"] = getattr(torch, "__version__", None)
    info["cuda_runtime_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            devices = []
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                devices.append(
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "vram_bytes": int(properties.total_memory),
                    }
                )
            info["accelerators"] = devices
    except (RuntimeError, AssertionError, OSError):
        info["cuda_available"] = False
    return info


def detect_hardware(*, include_torch: bool = True) -> dict[str, Any]:
    """Return a JSON-serialisable hardware/runtime snapshot.

    Keys retain backwards compatibility with the original scaffold
    (``cuda_available``, ``gpu_name``, ``gpu_memory_mb``, ``cpu_count``,
    ``memory_gb``) while adding richer capability fields.
    """
    nvidia = _nvidia_smi()
    torch_info = _torch_info(include_torch)
    disk_root = os.path.abspath(os.sep)
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "os": platform.system(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "cpu_model": _cpu_model(),
        "memory_gb": _memory_gb(),
        "disk": {
            "root": disk_root,
            "free_bytes": free_disk_bytes(__import__("pathlib").Path(disk_root)),
        },
        "nvidia_smi": shutil.which("nvidia-smi"),
        "cuda_available": bool(nvidia["gpu_name"]) or torch_info["cuda_available"],
        "gpu_name": nvidia["gpu_name"],
        "gpu_memory_mb": nvidia["gpu_memory_mb"],
        "gpu_vendor": nvidia["gpu_vendor"],
        "gpu_architecture": nvidia["gpu_architecture"],
        "driver_version": nvidia["driver_version"],
        "cuda_runtime_version": torch_info["cuda_runtime_version"],
        "torch_available": torch_info["torch_available"],
        "torch_version": torch_info["torch_version"],
        "accelerators": torch_info["accelerators"],
    }
    if torch_info["cuda_available"] and torch_info["accelerators"]:
        first = torch_info["accelerators"][0]
        result["gpu_name"] = first["name"]
        result["gpu_memory_mb"] = int(first["vram_bytes"] / (1024**2))
        if not result["gpu_vendor"]:
            result["gpu_vendor"] = _vendor_from_name(first["name"])
    result["gpu_count"] = (
        len(torch_info["accelerators"])
        if torch_info["cuda_available"]
        else (1 if nvidia["gpu_name"] else 0)
    )
    return result


def _cpu_model() -> str | None:
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        return platform.processor() or None
    except OSError:  # pragma: no cover - best effort
        return None


def pretty_hardware(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, default=str)
