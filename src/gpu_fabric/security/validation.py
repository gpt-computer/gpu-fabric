"""Input validation helpers shared by the CLI, providers, and scheduler."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import yaml

from gpu_fabric.exceptions import ValidationError

_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,127}")
_SAFE_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{1,49}")
_SAFE_TARGET = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_ALLOWED_URL_SCHEMES = {"https"}


def validate_identifier(value: str, *, field: str = "identifier") -> str:
    if not isinstance(value, str) or not _SAFE_IDENTIFIER.fullmatch(value):
        raise ValidationError(
            f"{field} must be 2-128 characters of letters, digits, '.', '_' or '-'"
        )
    return value


def validate_slug(value: str, *, field: str = "slug") -> str:
    if not isinstance(value, str) or not _SAFE_SLUG.fullmatch(value):
        raise ValidationError(f"{field} must be 2-50 lowercase letters, digits, or hyphens")
    return value


def validate_command(command: list[str]) -> list[str]:
    if not isinstance(command, list) or not command:
        raise ValidationError("command must be a non-empty argument array")
    for part in command:
        if not isinstance(part, str) or not part or "\x00" in part:
            raise ValidationError("command arguments must be non-empty strings without NUL")
    return command


def validate_relative_path(value: str, *, field: str = "path") -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValidationError(f"{field} must be a non-empty path")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts:
        raise ValidationError(f"{field} must be relative and must not contain '..'")
    return value


def resolve_within(base: Path, relative: str) -> Path:
    """Resolve ``relative`` under ``base`` and reject escapes."""
    base = base.expanduser().resolve()
    candidate = (base / relative).resolve()
    if candidate != base and base not in candidate.parents:
        raise ValidationError(f"Path escapes allowed root: {relative}")
    return candidate


def validate_url(value: str, *, allowed_schemes: set[str] | None = None) -> str:
    schemes = allowed_schemes or _ALLOWED_URL_SCHEMES
    parsed = urlparse(value)
    if parsed.scheme not in schemes or not parsed.netloc:
        raise ValidationError(f"URL must use one of {sorted(schemes)}: {value!r}")
    return value


def validate_target(value: str, *, field: str = "target") -> str:
    if not _SAFE_TARGET.fullmatch(value):
        raise ValidationError(f"{field} contains unsupported characters: {value!r}")
    return value


def load_yaml_mapping(text: str, *, source: str = "<string>") -> dict:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValidationError(f"Invalid YAML in {source}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValidationError(f"Expected a YAML mapping in {source}")
    return data
