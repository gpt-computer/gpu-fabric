"""Configuration and manifest loading with strict validation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gpu_fabric.constants import DEFAULT_STATE_DIRNAME
from gpu_fabric.exceptions import ManifestError
from gpu_fabric.models import JobSpec, ResourcePolicy

__all__ = [
    "ManifestError",
    "Settings",
    "load_job",
    "load_yaml",
    "load_policy",
    "load_providers",
    "load_settings",
    "manifest_json",
]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    state_dir: Path = Field(default=Path(DEFAULT_STATE_DIRNAME))
    log_level: str = "INFO"
    json_logs: bool = False
    database: Path | None = None
    policy: ResourcePolicy = Field(default_factory=ResourcePolicy)
    providers: dict[str, Any] = Field(default_factory=dict)

    def resolved_state_dir(self) -> Path:
        return self.state_dir.expanduser().resolve()

    def resolved_database(self) -> Path:
        if self.database is not None:
            return self.database.expanduser().resolve()
        return self.resolved_state_dir() / "registry.sqlite3"


def _read_yaml(path: Path) -> dict[str, Any]:
    path = path.expanduser()
    if not path.is_file():
        raise ManifestError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ManifestError(f"Invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ManifestError(f"Expected a YAML mapping in {path}")
    return raw


def load_job(path: Path) -> JobSpec:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ManifestError(f"Manifest not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ManifestError("Manifest root must be a YAML mapping")
        return JobSpec.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ManifestError(str(exc)) from exc


def load_yaml(path: Path) -> dict[str, Any]:
    return _read_yaml(path)


def load_policy(path: Path | None = None) -> ResourcePolicy:
    """Load a resource policy from YAML.

    Accepts either a bare policy mapping or a ``policy:`` wrapped mapping, so the
    shipped ``config/policy.yaml`` and a flat custom file both work.
    """
    if path is None:
        return ResourcePolicy()
    data = _read_yaml(path)
    if "policy" in data:
        data = data["policy"]
    try:
        return ResourcePolicy.model_validate(data)
    except ValidationError as exc:
        raise ManifestError(f"Invalid policy {path}: {exc}") from exc


def load_providers(path: Path | None = None) -> dict[str, Any]:
    if path is None:
        return {}
    data = _read_yaml(path)
    providers = data.get("providers", data)
    if not isinstance(providers, dict):
        raise ManifestError("providers configuration must be a mapping")
    return providers


def load_settings(
    path: Path | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from YAML and ``GPU_FABRIC_*`` environment variables."""
    env = os.environ if environment is None else environment
    data: dict[str, Any] = {}
    if path is not None:
        data = _read_yaml(path)
    state_dir = env.get("GPU_FABRIC_STATE_DIR")
    if state_dir:
        data["state_dir"] = state_dir
    if env.get("GPU_FABRIC_LOG_LEVEL"):
        data["log_level"] = env["GPU_FABRIC_LOG_LEVEL"]
    if env.get("GPU_FABRIC_JSON_LOGS"):
        data["json_logs"] = env["GPU_FABRIC_JSON_LOGS"].lower() in {"1", "true", "yes", "on"}
    if env.get("GPU_FABRIC_DATABASE"):
        data["database"] = env["GPU_FABRIC_DATABASE"]
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise ManifestError(f"Invalid settings: {exc}") from exc


def manifest_json(job: JobSpec) -> str:
    return json.dumps(job.model_dump(mode="json"), indent=2, sort_keys=True)
