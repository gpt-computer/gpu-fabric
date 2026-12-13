"""CMake/Ninja build orchestration for C/C++ projects."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from gpu_fabric.utils.subprocess import CommandResult, run_command, which

_runner_type = Callable[..., CommandResult]


@dataclass(frozen=True)
class CMakeConfig:
    source_directory: Path
    build_directory: Path
    build_type: str = "Release"
    generator: str = "Ninja"
    compiler: str | None = None
    cxx_compiler: str | None = None
    use_ccache: bool = False
    sanitizers: Sequence[str] = field(default_factory=tuple)
    options: dict[str, str] = field(default_factory=dict)
    timeout_seconds: int = 3600


class CMakeBuilder:
    def __init__(self, config: CMakeConfig, *, runner: _runner_type = run_command) -> None:
        self.config = config
        self._run = runner

    def configure_args(self) -> list[str]:
        args = [
            "cmake",
            "-S",
            str(self.config.source_directory),
            "-B",
            str(self.config.build_directory),
            "-G",
            self.config.generator,
            f"-DCMAKE_BUILD_TYPE={self.config.build_type}",
        ]
        if self.config.compiler:
            args.append(f"-DCMAKE_C_COMPILER={self.config.compiler}")
        if self.config.cxx_compiler:
            args.append(f"-DCMAKE_CXX_COMPILER={self.config.cxx_compiler}")
        if self.config.use_ccache and which("ccache"):
            args.append(f"-DCMAKE_C_COMPILER_LAUNCHER={which('ccache')}")
            args.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={which('ccache')}")
        if self.config.sanitizers:
            sanitizer = ",".join(self.config.sanitizers)
            args.append(f"-DCMAKE_C_FLAGS=-fsanitize={sanitizer}")
            args.append(f"-DCMAKE_CXX_FLAGS=-fsanitize={sanitizer}")
        for key, value in self.config.options.items():
            args.append(f"-D{key}={value}")
        return args

    def configure(self) -> CommandResult:
        return self._run(
            self.configure_args(),
            timeout=self.config.timeout_seconds,
        )

    def build_args(self, *, target: str | None = None, parallel: int | None = None) -> list[str]:
        args = [
            "cmake",
            "--build",
            str(self.config.build_directory),
            "--config",
            self.config.build_type,
        ]
        if parallel:
            args.extend(["--parallel", str(parallel)])
        if target:
            args.extend(["--target", target])
        return args

    def build(self, *, target: str | None = None, parallel: int | None = None) -> CommandResult:
        return self._run(
            self.build_args(target=target, parallel=parallel), timeout=self.config.timeout_seconds
        )

    def test(self) -> CommandResult:
        return self._run(
            [
                "ctest",
                "--test-dir",
                str(self.config.build_directory),
                "-C",
                self.config.build_type,
                "--output-on-failure",
                "--parallel",
                "2",
            ],
            timeout=self.config.timeout_seconds,
        )

    def diagnostics(self) -> dict[str, object]:
        return {
            "source_directory": str(self.config.source_directory),
            "build_directory": str(self.config.build_directory),
            "build_type": self.config.build_type,
            "generator": self.config.generator,
            "cmake": which("cmake"),
            "ninja": which("ninja"),
            "ccache": bool(which("ccache")),
            "clang": which("clang"),
            "gcc": which("gcc"),
        }
