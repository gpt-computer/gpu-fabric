"""Security primitives: secrets, validation, archives, and policy."""

from gpu_fabric.exceptions import SecurityError, UnsafeArchiveError
from gpu_fabric.security.archive import (
    DEFAULT_IGNORES,
    SECRET_NAMES,
    SECRET_SUFFIXES,
    bundle_source,
    is_ignored,
    safe_extract_zip,
    sha256_file,
)
from gpu_fabric.security.policies import enforce_policy
from gpu_fabric.security.secrets import (
    check_environment_permissions,
    ensure_private_file,
    get_secret,
    mask_secret,
    redact_mapping,
    redact_text,
)
from gpu_fabric.security.validation import (
    load_yaml_mapping,
    resolve_within,
    validate_command,
    validate_identifier,
    validate_relative_path,
    validate_slug,
    validate_target,
    validate_url,
)

__all__ = [
    "SecurityError",
    "UnsafeArchiveError",
    "DEFAULT_IGNORES",
    "SECRET_NAMES",
    "SECRET_SUFFIXES",
    "bundle_source",
    "is_ignored",
    "safe_extract_zip",
    "sha256_file",
    "enforce_policy",
    "check_environment_permissions",
    "ensure_private_file",
    "get_secret",
    "mask_secret",
    "redact_mapping",
    "redact_text",
    "load_yaml_mapping",
    "resolve_within",
    "validate_command",
    "validate_identifier",
    "validate_relative_path",
    "validate_slug",
    "validate_target",
    "validate_url",
]
