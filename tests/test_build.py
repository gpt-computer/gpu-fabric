from __future__ import annotations

from pathlib import Path

import pytest

from gpu_fabric.build import (
    LLVM_PROFILES,
    CMakeBuilder,
    CMakeConfig,
    LLVMBuilder,
    LLVMConfig,
    RustBuildConfig,
    RustBuilder,
    available_targets,
    default_parallel_jobs,
    profile_config,
)
from gpu_fabric.utils.subprocess import CommandResult


def _result(args: list[str] | tuple[str, ...], code: int = 0) -> CommandResult:
    return CommandResult(args=tuple(args), returncode=code, stdout="ok")


class Runner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, args: list[str], **kwargs: object) -> CommandResult:
        self.calls.append((list(args), kwargs))
        return _result(args)


def test_rust_builder_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    config = RustBuildConfig(
        working_directory=tmp_path,
        toolchain="nightly",
        release=False,
        features=("feat-a", "feat-b"),
        all_features=True,
        target="x86_64-unknown-linux-gnu",
        use_sccache=True,
    )
    builder = RustBuilder(config, runner=runner)
    assert builder.cargo_args("build") == [
        "cargo",
        "build",
        "--locked",
        "--all-features",
        "--features",
        "feat-a",
        "--features",
        "feat-b",
        "--target",
        "x86_64-unknown-linux-gnu",
    ]
    assert "--release" not in builder.cargo_args("test")
    release_builder = RustBuilder(
        RustBuildConfig(working_directory=tmp_path, release=True), runner=runner
    )
    assert "--release" in release_builder.cargo_args("test")
    assert "--release" not in release_builder.cargo_args("fmt")
    assert builder.cargo_args("check", "--message-format", "json")[-2:] == [
        "--message-format",
        "json",
    ]

    monkeypatch.setattr("gpu_fabric.build.rust.which", lambda name: f"/usr/bin/{name}")
    assert builder.environment() == {"RUSTC_WRAPPER": "/usr/bin/sccache"}
    assert builder.ensure_toolchain() is not None
    assert builder.build("--verbose").returncode == 0
    assert builder.test().returncode == 0
    assert builder.check().returncode == 0
    assert builder.clippy().returncode == 0
    assert builder.fmt_check().returncode == 0
    diagnostics = builder.diagnostics()
    assert diagnostics["toolchain"] == "nightly"
    assert diagnostics["sccache"] is True
    assert available_targets()["x86_64-unknown-linux-gnu"] is False

    no_sccache = RustBuildConfig(working_directory=tmp_path, use_sccache=False)
    assert RustBuilder(no_sccache, runner=runner).environment() == {}
    monkeypatch.setattr("gpu_fabric.build.rust.which", lambda name: None)
    assert RustBuilder(no_sccache, runner=runner).ensure_toolchain() is None


def test_cmake_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    config = CMakeConfig(
        source_directory=tmp_path / "src",
        build_directory=tmp_path / "build",
        build_type="Debug",
        compiler="/usr/bin/clang",
        cxx_compiler="/usr/bin/clang++",
        use_ccache=True,
        sanitizers=("address", "undefined"),
        options={"BUILD_TESTS": "ON"},
    )
    monkeypatch.setattr("gpu_fabric.build.cmake.which", lambda name: f"/usr/bin/{name}")
    builder = CMakeBuilder(config, runner=runner)
    args = builder.configure_args()
    assert "-DCMAKE_BUILD_TYPE=Debug" in args
    assert "-DCMAKE_C_COMPILER=/usr/bin/clang" in args
    assert "-DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache" in args
    assert "-DCMAKE_C_FLAGS=-fsanitize=address,undefined" in args
    assert "-DBUILD_TESTS=ON" in args
    assert builder.configure().returncode == 0
    assert builder.build(target="install", parallel=2).returncode == 0
    assert builder.test().returncode == 0
    assert builder.build_args() == [
        "cmake",
        "--build",
        str(tmp_path / "build"),
        "--config",
        "Debug",
    ]
    assert builder.diagnostics()["ccache"] is True

    plain = CMakeBuilder(
        CMakeConfig(source_directory=tmp_path, build_directory=tmp_path / "b"), runner=runner
    )
    assert plain.configure_args()[-1] == "-DCMAKE_BUILD_TYPE=Release"
    monkeypatch.setattr("gpu_fabric.build.cmake.which", lambda name: None)
    assert builder.diagnostics()["ccache"] is False


def test_llvm_builder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = Runner()
    config = LLVMConfig(
        source_directory=tmp_path / "llvm",
        build_directory=tmp_path / "build",
        version="19.1.7",
        profile="minimal",
        projects=("clang", "lld"),
        targets=("X86", "AArch64"),
        build_type="Debug",
        parallel_jobs=4,
        use_ccache=True,
    )
    monkeypatch.setattr("gpu_fabric.build.llvm.which", lambda name: f"/usr/bin/{name}")
    builder = LLVMBuilder(config, runner=runner)
    assert builder.parallel_jobs() == 4
    args = builder.configure_args()
    assert "-DLLVM_ENABLE_PROJECTS=clang;lld" in args
    assert "-DLLVM_ENABLE_ASSERTIONS=ON" in args
    assert "-DLLVM_CCACHE_BUILD=ON" in args
    assert builder.configure().returncode == 0
    assert builder.build().returncode == 0
    assert builder.test().returncode == 0
    assert builder.package().returncode == 0
    prescription = builder.prescription()
    assert prescription["parallel_jobs"] == 4
    assert prescription["cmake"] == "/usr/bin/cmake"
    assert builder.clone_source().returncode == 0
    assert Path(runner.calls[-1][0][1]).exists() is False
    assert "llvmorg-19.1.7" in runner.calls[-1][0]

    revision = LLVMBuilder(
        LLVMConfig(
            source_directory=tmp_path / "rev",
            build_directory=tmp_path / "rev-build",
            revision="abc123",
        ),
        runner=runner,
    )
    assert revision.clone_source(tmp_path / "clone").returncode == 0
    assert runner.calls[-1][0][-1] == "HEAD"
    with pytest.raises(ValueError):
        profile_config("missing", tmp_path, tmp_path)


def test_llvm_profiles_and_parallel() -> None:
    assert set(LLVM_PROFILES) == {"minimal", "clang-lld", "full"}
    config = profile_config("clang-lld", Path("src"), Path("build"))
    assert config.profile == "clang-lld"
    assert "clang" in config.projects
    assert default_parallel_jobs(memory_gb=16, cpu_count=8, memory_per_job_gb=4) == 4
    assert default_parallel_jobs(memory_gb=1, cpu_count=64) == 1
    assert default_parallel_jobs(memory_gb=1024, cpu_count=128) == 64
