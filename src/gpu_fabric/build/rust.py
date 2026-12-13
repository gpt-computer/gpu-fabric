"""Rust/Cargo build orchestration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from gpu_fabric.utils.subprocess import CommandResult, run_command, which

_runner_type = Callable[..., CommandResult]

RUST_TARGETS: dict[str, bool] = {
    # Only targets actually exercised on a compatible machine are marked tested.
    "x86_64-unknown-linux-gnu": False,
    "aarch64-unknown-linux-gnu": False,
    "x86_64-pc-windows-msvc": False,
    "x86_64-apple-darwin": False,
    "aarch64-apple-darwin": False,
}


@dataclass(frozen=True)
class RustBuildConfig:
    working_directory: Path
    toolchain: str = "stable"
    release: bool = True
    features: Sequence[str] = field(default_factory=tuple)
    all_features: bool = False
    target: str | None = None
    use_sccache: bool = False
    locked: bool = True
    timeout_seconds: int = 3600


class RustBuilder:
    def __init__(self, config: RustBuildConfig, *, runner: _runner_type = run_command) -> None:
        self.config = config
        self._run = runner

    # -- command construction --------------------------------------------------
    def cargo_args(self, subcommand: str, *extra: str) -> list[str]:
        args = ["cargo", subcommand]
        if self.config.locked:
            args.append("--locked")
        if self.config.release and subcommand in {"build", "test", "clippy"}:
            args.append("--release")
        if self.config.all_features:
            args.append("--all-features")
        for feature in self.config.features:
            args.extend(["--features", feature])
        if self.config.target:
            args.extend(["--target", self.config.target])
        args.extend(extra)
        return args

    def environment(self) -> dict[str, str]:
        if self.config.use_sccache and which("sccache"):
            return {"RUSTC_WRAPPER": which("sccache") or "sccache"}
        return {}

    def _execute(self, args: list[str]) -> CommandResult:
        return self._run(
            args,
            cwd=self.config.working_directory,
            env=self.environment(),
            timeout=self.config.timeout_seconds,
        )

    # -- operations ------------------------------------------------------------
    def ensure_toolchain(self) -> CommandResult | None:
        if not which("rustup"):
            return None
        if self.config.toolchain in {"stable", "beta", "nightly"}:
            toolchain = self.config.toolchain
        else:
            toolchain = self.config.toolchain
        return self._run(
            ["rustup", "toolchain", "install", toolchain],
            timeout=1800,
        )

    def build(self, *extra: str) -> CommandResult:
        return self._execute(self.cargo_args("build", *extra))

    def test(self, *extra: str) -> CommandResult:
        return self._execute(self.cargo_args("test", *extra))

    def check(self, *extra: str) -> CommandResult:
        return self._execute(self.cargo_args("check", *extra))

    def clippy(self) -> CommandResult:
        return self._execute(self.cargo_args("clippy", "--all-targets", "--", "-D", "warnings"))

    def fmt_check(self) -> CommandResult:
        return self._run(
            ["cargo", "fmt", "--all", "--", "--check"],
            cwd=self.config.working_directory,
            timeout=self.config.timeout_seconds,
        )

    def diagnostics(self) -> dict[str, object]:
        return {
            "toolchain": self.config.toolchain,
            "working_directory": str(self.config.working_directory),
            "target": self.config.target,
            "release": self.config.release,
            "sccache": bool(which("sccache")),
            "cargo": which("cargo"),
            "rustc": which("rustc"),
        }


def available_targets() -> dict[str, bool]:
    return dict(RUST_TARGETS)
