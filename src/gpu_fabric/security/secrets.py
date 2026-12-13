"""Credential discovery, permission checks, and redaction."""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path

from gpu_fabric.exceptions import SecurityError

_SECRET_KEY_RE = re.compile(
    r"(?i)(token|secret|password|passwd|api[_-]?key|access[_-]?key|private[_-]?key|authorization)"
)
# Common credential shapes. Values are replaced; keys are preserved for context.
_VALUE_PATTERNS = [
    re.compile(r"(?i)(hf_[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)(gh[pousr]_[A-Za-z0-9]{20,})"),
    re.compile(r"(?i)(AKIA[0-9A-Z]{16})"),
    re.compile(r"(?i)(kaggle[_-]?key\s*[=:]\s*)([A-Za-z0-9]+)"),
    re.compile(r"(?i)(bearer\s+)([A-Za-z0-9._~+/=-]{8,})"),
]
_REDACTED = "***REDACTED***"


def redact_text(text: str) -> str:
    """Redact likely secret values from a text blob.

    This is defence in depth, not a guarantee. Never log raw secret values even
    after redaction; avoid passing credentials into log calls in the first place.
    """
    if not text:
        return text
    result = text
    for pattern in _VALUE_PATTERNS:
        if pattern.groups >= 2:
            result = pattern.sub(lambda match: match.group(1) + _REDACTED, result)
        else:
            result = pattern.sub(_REDACTED, result)
    return result


def redact_mapping(data: object) -> object:
    """Recursively redact values whose key looks secret."""
    if isinstance(data, dict):
        output: dict[object, object] = {}
        for key, value in data.items():
            if isinstance(key, str) and _SECRET_KEY_RE.search(key):
                output[key] = _REDACTED
            else:
                output[key] = redact_mapping(value)
        return output
    if isinstance(data, list):
        return [redact_mapping(item) for item in data]
    if isinstance(data, tuple):
        return tuple(redact_mapping(item) for item in data)
    if isinstance(data, str):
        return redact_text(data)
    return data


def mask_secret(value: str, *, visible: int = 4) -> str:
    """Return a short masked representation safe for display."""
    if not value:
        return ""
    if len(value) <= visible:
        return "*" * len(value)
    return value[:visible] + "*" * (len(value) - visible)


def get_secret(name: str, *, environment: dict[str, str] | None = None) -> str | None:
    """Read a secret from the environment without ever logging its value."""
    env = os.environ if environment is None else environment
    value = env.get(name)
    return value.strip() if value and value.strip() else None


def ensure_private_file(path: Path, *, required: bool = False) -> bool:
    """Verify a credential file is not group/world readable.

    Returns ``True`` when the check passed or the file does not exist and was not
    required. Raises :class:`SecurityError` for an unsafe permission set.
    """
    path = path.expanduser()
    if not path.exists():
        if required:
            raise SecurityError(f"Required credential file not found: {path}")
        return False
    mode = path.stat().st_mode
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SecurityError(
            f"Credential file {path} is accessible by group/others; run: chmod 600 {path}"
        )
    return True


def check_environment_permissions(environment: dict[str, str] | None = None) -> list[str]:
    """Return names (never values) of secret env vars that appear to be set."""
    env = os.environ if environment is None else environment
    return sorted(name for name in env if _SECRET_KEY_RE.search(name) and env.get(name))
