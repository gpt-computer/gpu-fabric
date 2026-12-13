from __future__ import annotations

import subprocess

import pytest

from gpu_fabric import hardware


def test_vendor_detection() -> None:
    assert hardware._vendor_from_name("NVIDIA Tesla T4") == "nvidia"
    assert hardware._vendor_from_name("AMD Radeon") == "amd"
    assert hardware._vendor_from_name("Intel Arc A770") == "intel"
    assert hardware._vendor_from_name("Apple M3 Max") == "apple"
    assert hardware._vendor_from_name("Mystery GPU") == "unknown"


def test_nvidia_smi_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    assert hardware._nvidia_smi()["gpu_name"] is None

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 0, stdout="Tesla T4, 15360, 7.5, 535.104\n", stderr=""
        ),
    )
    data = hardware._nvidia_smi()
    assert data["gpu_name"] == "Tesla T4"
    assert data["gpu_memory_mb"] == 15360
    assert data["gpu_architecture"] == "7.5"
    assert data["gpu_vendor"] == "nvidia"
    assert data["driver_version"] == "535.104"

    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, stdout="", stderr="failure"),
    )
    assert hardware._nvidia_smi()["gpu_name"] is None

    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout="\n", stderr=""),
    )
    assert hardware._nvidia_smi()["gpu_name"] is None

    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args, 0, stdout="GPU, bad\n", stderr=""
        ),
    )
    assert hardware._nvidia_smi()["gpu_name"] == "GPU"


def test_detect_hardware_and_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hardware._torch_info(False)["cuda_available"] is False
    monkeypatch.setattr(
        hardware,
        "_nvidia_smi",
        lambda: {
            "gpu_name": "NVIDIA A100",
            "gpu_memory_mb": 40960,
            "gpu_vendor": "nvidia",
            "gpu_architecture": "8.0",
            "driver_version": "1",
            "cuda_driver_version": None,
        },
    )
    monkeypatch.setattr(
        hardware,
        "_torch_info",
        lambda include: {
            "torch_available": True,
            "torch_version": "2.5",
            "cuda_runtime_version": "12.4",
            "cuda_available": True,
            "accelerators": [{"index": 0, "name": "NVIDIA A100", "vram_bytes": 42949672960}],
        },
    )
    data = hardware.detect_hardware(include_torch=False)
    assert data["cuda_available"]
    assert data["gpu_count"] == 1
    assert data["gpu_memory_mb"] == 40960
    assert data["gpu_vendor"] == "nvidia"
    assert "python" in data

    monkeypatch.setattr(
        hardware,
        "_torch_info",
        lambda include: {
            "torch_available": True,
            "torch_version": "2.5",
            "cuda_runtime_version": "12.4",
            "cuda_available": True,
            "accelerators": [{"index": 0, "name": "Mystery", "vram_bytes": 1073741824}],
        },
    )
    monkeypatch.setattr(
        hardware,
        "_nvidia_smi",
        lambda: {
            "gpu_name": None,
            "gpu_memory_mb": None,
            "gpu_vendor": None,
            "gpu_architecture": None,
            "driver_version": None,
            "cuda_driver_version": None,
        },
    )
    data = hardware.detect_hardware()
    assert data["gpu_name"] == "Mystery"
    assert data["gpu_memory_mb"] == 1024
    assert data["gpu_vendor"] == "unknown"

    assert hardware._memory_gb() is None or hardware._memory_gb() > 0
    assert hardware._cpu_model() is None or isinstance(hardware._cpu_model(), str)
    assert hardware.pretty_hardware({"a": 1}).strip().startswith("{")
