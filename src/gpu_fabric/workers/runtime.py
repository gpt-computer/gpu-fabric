"""Runtime capability snapshot combining hardware, platform, and toolchains."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from gpu_fabric.hardware import detect_hardware
from gpu_fabric.utils.platform import detect_platform, tool_version, total_memory_gb


@dataclass(frozen=True)
class RuntimeSnapshot:
    hardware: dict[str, Any]
    platform: dict[str, Any]
    toolchains: dict[str, str | None]
    memory_gb: float | None
    accelerators: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def cuda_available(self) -> bool:
        return bool(self.hardware.get("cuda_available"))

    def gpu_memory_gb(self) -> float:
        return float(self.hardware.get("gpu_memory_mb") or 0) / 1024


_TOOLCHAIN_PROBES: dict[str, tuple[str, ...]] = {
    "git": ("--version",),
    "python": ("--version",),
    "pip": ("--version",),
    "cargo": ("--version",),
    "rustc": ("--version",),
    "cmake": ("--version",),
    "ninja": ("--version",),
    "clang": ("--version",),
    "gcc": ("--version",),
    "ccache": ("--version",),
    "sccache": ("--version",),
    "docker": ("--version",),
}


def detect_runtime(
    *, include_torch: bool = True, include_toolchains: bool = True
) -> RuntimeSnapshot:
    hardware = detect_hardware(include_torch=include_torch)
    toolchains = {
        name: tool_version(name, *args) if include_toolchains else None
        for name, args in _TOOLCHAIN_PROBES.items()
    }
    return RuntimeSnapshot(
        hardware=hardware,
        platform=detect_platform().as_dict(),
        toolchains=toolchains,
        memory_gb=total_memory_gb(),
        accelerators=list(hardware.get("accelerators", [])),
    )
