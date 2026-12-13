"""Memory-aware LLVM source-build orchestration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from gpu_fabric.utils.platform import total_memory_gb
from gpu_fabric.utils.subprocess import CommandResult, run_command, which

_runner_type = Callable[..., CommandResult]

LLVM_REPOSITORY = "https://github.com/llvm/llvm-project.git"

LLVM_PROFILES: dict[str, dict[str, object]] = {
    "minimal": {
        "projects": ("clang",),
        "targets": ("X86",),
        "build_type": "Release",
        "description": "Small clang + X86 build for constrained workers.",
    },
    "clang-lld": {
        "projects": ("clang", "lld"),
        "targets": ("X86", "AArch64"),
        "build_type": "Release",
        "description": "Clang and LLD for the two most common Linux targets.",
    },
    "full": {
        "projects": ("clang", "lld", "compiler-rt", "libcxx", "libcxxabi"),
        "targets": ("X86", "AArch64", "ARM", "WebAssembly"),
        "build_type": "Release",
        "description": "Broad build; only on workers with ample RAM and disk.",
    },
}


@dataclass(frozen=True)
class LLVMConfig:
    source_directory: Path
    build_directory: Path
    version: str = "19.1.7"
    revision: str | None = None
    profile: str = "minimal"
    projects: Sequence[str] = field(default_factory=lambda: ("clang",))
    targets: Sequence[str] = field(default_factory=lambda: ("X86",))
    build_type: str = "Release"
    parallel_jobs: int | None = None
    use_ccache: bool = False
    timeout_seconds: int = 24 * 3600


def default_parallel_jobs(
    *, memory_gb: float | None = None, cpu_count: int | None = None, memory_per_job_gb: float = 3.0
) -> int:
    """Pick a conservative job count to avoid memory exhaustion."""
    import os

    memory = memory_gb if memory_gb is not None else (total_memory_gb() or 8.0)
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    memory_bound = max(1, int(memory // memory_per_job_gb))
    return max(1, min(cpus, memory_bound, 64))


class LLVMBuilder:
    def __init__(self, config: LLVMConfig, *, runner: _runner_type = run_command) -> None:
        self.config = config
        self._run = runner

    # -- source acquisition ----------------------------------------------------
    def clone_source(self, destination: Path | None = None) -> CommandResult:
        destination = destination or self.config.source_directory
        if self.config.revision:
            args = [
                "git",
                "clone",
                "--filter=blob:none",
                LLVM_REPOSITORY,
                str(destination),
            ]
            self._run(args, timeout=self.config.timeout_seconds)
            self._run(
                ["git", "-C", str(destination), "checkout", self.config.revision], timeout=600
            )
            return self._run(["git", "-C", str(destination), "rev-parse", "HEAD"], timeout=60)
        branch = f"llvmorg-{self.config.version}"
        return self._run(
            ["git", "clone", "--depth", "1", "--branch", branch, LLVM_REPOSITORY, str(destination)],
            timeout=self.config.timeout_seconds,
        )

    # -- configuration ---------------------------------------------------------
    def parallel_jobs(self) -> int:
        return self.config.parallel_jobs or default_parallel_jobs()

    def configure_args(self) -> list[str]:
        args = [
            "cmake",
            "-S",
            str(self.config.source_directory),
            "-B",
            str(self.config.build_directory),
            "-G",
            "Ninja",
            f"-DCMAKE_BUILD_TYPE={self.config.build_type}",
            f"-DLLVM_ENABLE_PROJECTS={';'.join(self.config.projects)}",
            f"-DLLVM_TARGETS_TO_BUILD={';'.join(self.config.targets)}",
            "-DLLVM_ENABLE_ASSERTIONS=" + ("ON" if self.config.build_type == "Debug" else "OFF"),
            "-DLLVM_PARALLEL_LINK_JOBS=1",
        ]
        if self.config.use_ccache and which("ccache"):
            args.append("-DLLVM_CCACHE_BUILD=ON")
        return args

    def configure(self) -> CommandResult:
        self.config.build_directory.mkdir(parents=True, exist_ok=True)
        return self._run(self.configure_args(), timeout=self.config.timeout_seconds)

    def build_args(self) -> list[str]:
        return [
            "cmake",
            "--build",
            str(self.config.build_directory),
            "--parallel",
            str(self.parallel_jobs()),
        ]

    def build(self) -> CommandResult:
        return self._run(self.build_args(), timeout=self.config.timeout_seconds)

    def test(self) -> CommandResult:
        return self._run(
            ["ninja", "-C", str(self.config.build_directory), "check-llvm", "check-clang"],
            timeout=self.config.timeout_seconds,
        )

    def package(self) -> CommandResult:
        return self._run(
            ["cmake", "--build", str(self.config.build_directory), "--target", "package"],
            timeout=self.config.timeout_seconds,
        )

    def prescription(self) -> dict[str, object]:
        return {
            "version": self.config.version,
            "revision": self.config.revision,
            "profile": self.config.profile,
            "projects": list(self.config.projects),
            "targets": list(self.config.targets),
            "build_type": self.config.build_type,
            "parallel_jobs": self.parallel_jobs(),
            "configure": self.configure_args(),
            "build": self.build_args(),
            "cmake": which("cmake"),
            "ninja": which("ninja"),
        }


def profile_config(name: str, source_directory: Path, build_directory: Path) -> LLVMConfig:
    if name not in LLVM_PROFILES:
        raise ValueError(f"Unknown LLVM profile {name!r}; choose from {sorted(LLVM_PROFILES)}")
    profile = LLVM_PROFILES[name]
    return LLVMConfig(
        source_directory=source_directory,
        build_directory=build_directory,
        profile=name,
        projects=tuple(profile["projects"]),  # type: ignore[arg-type]
        targets=tuple(profile["targets"]),  # type: ignore[arg-type]
        build_type=str(profile["build_type"]),
    )
