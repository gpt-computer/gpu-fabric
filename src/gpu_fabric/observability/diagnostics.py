"""Environment diagnostics used by ``gpu-fabric doctor``."""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path
from typing import Any

from gpu_fabric.config import Settings
from gpu_fabric.observability.health import check_providers
from gpu_fabric.workers.runtime import detect_runtime

_OPTIONAL_DEPENDENCIES = {
    "kaggle": "Kaggle CLI",
    "huggingface_hub": "Hugging Face Hub",
    "torch": "PyTorch",
    "nbformat": "Notebook validation",
}


def _dependency_status() -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in _OPTIONAL_DEPENDENCIES}


def _storage_status(state_dir: Path) -> dict[str, Any]:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        probe = state_dir / ".gpu-fabric-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return {"path": str(state_dir), "writable": True}
    except OSError as exc:
        return {"path": str(state_dir), "writable": False, "error": str(exc)}


def _registry_status(database: Path) -> dict[str, Any]:
    status: dict[str, Any] = {"path": str(database), "exists": database.exists()}
    try:
        from gpu_fabric.registry import SCHEMA_VERSION, RunRegistry

        registry = RunRegistry(database)
        status.update({"schema_version": SCHEMA_VERSION, "stats": registry.stats()})
        status["ok"] = True
    except Exception as exc:
        status.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return status


def _network_status() -> dict[str, Any]:
    try:
        with socket.create_connection(("pypi.org", 443), timeout=3):
            return {"reachable": True, "host": "pypi.org:443"}
    except OSError as exc:
        return {"reachable": False, "host": "pypi.org:443", "error": str(exc)}


def run_doctor(
    settings: Settings,
    *,
    include_network: bool = False,
    include_toolchains: bool = True,
) -> dict[str, Any]:
    state_dir = settings.resolved_state_dir()
    database = settings.resolved_database()
    runtime = detect_runtime(include_torch=True, include_toolchains=include_toolchains)
    provider_health = [health.model_dump() for health in check_providers()]
    report: dict[str, Any] = {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "implementation": sys.implementation.name,
        },
        "dependencies": {
            name: {"present": present, "description": _OPTIONAL_DEPENDENCIES[name]}
            for name, present in _dependency_status().items()
        },
        "configuration": {
            "state_dir": str(state_dir),
            "database": str(database),
            "log_level": settings.log_level,
            "json_logs": settings.json_logs,
            "policy": settings.policy.model_dump(mode="json"),
        },
        "storage": _storage_status(state_dir),
        "registry": _registry_status(database),
        "providers": provider_health,
        "hardware": runtime.hardware,
        "toolchains": runtime.toolchains,
        "platform": runtime.platform,
    }
    if include_network:
        report["network"] = _network_status()
    problems: list[str] = []
    if not report["storage"].get("writable"):
        problems.append("state directory is not writable")
    if not report["registry"].get("ok"):
        problems.append("registry is not usable")
    report["problems"] = problems
    report["healthy"] = not problems
    return report
