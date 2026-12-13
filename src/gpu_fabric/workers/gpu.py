"""GPU capability helpers and requirement validation."""

from __future__ import annotations

from typing import Any

from gpu_fabric.hardware import detect_hardware
from gpu_fabric.models import JobSpec


def gpu_summary(*, include_torch: bool = True) -> dict[str, Any]:
    hardware = detect_hardware(include_torch=include_torch)
    return {
        "available": hardware.get("cuda_available", False),
        "vendor": hardware.get("gpu_vendor"),
        "name": hardware.get("gpu_name"),
        "memory_mb": hardware.get("gpu_memory_mb"),
        "architecture": hardware.get("gpu_architecture"),
        "driver_version": hardware.get("driver_version"),
        "cuda_runtime_version": hardware.get("cuda_runtime_version"),
        "torch_version": hardware.get("torch_version"),
        "devices": hardware.get("accelerators", []),
    }


def validate_gpu_requirements(job: JobSpec, *, hardware: dict[str, Any] | None = None) -> list[str]:
    """Return human-readable compatibility errors (empty list means compatible)."""
    errors: list[str] = []
    if job.resources.accelerator != "nvidia":
        return errors
    detected = hardware if hardware is not None else detect_hardware()
    if not detected.get("cuda_available"):
        errors.append("Job requires an NVIDIA CUDA GPU but none was detected")
        return errors
    minimum = job.resources.minimum_vram_gb
    if minimum:
        vram_mb = detected.get("gpu_memory_mb") or 0
        if vram_mb < minimum * 1024:
            errors.append(f"Detected GPU VRAM {vram_mb}MB is below the required {minimum}GiB")
    return errors


def mixed_precision_supported(hardware: dict[str, Any] | None = None) -> bool:
    detected = hardware if hardware is not None else detect_hardware()
    if not detected.get("cuda_available"):
        return False
    architecture = str(detected.get("gpu_architecture") or "")
    try:
        major = int(architecture.split(".")[0])
    except (ValueError, IndexError):
        return True  # Unknown architecture: let torch decide at runtime.
    return major >= 7
