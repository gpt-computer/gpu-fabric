"""Exception hierarchy for gpu-fabric.

All public errors derive from :class:`GpuFabricError` so the CLI and callers can
distinguish expected operational failures from programming errors. Provider
failures carry a :class:`~gpu_fabric.core.events.FailureKind` so the scheduler can
decide between retry and permanent failure.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from gpu_fabric.core.events import FailureKind


class GpuFabricError(Exception):
    """Base class for all gpu-fabric errors."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class ConfigurationError(GpuFabricError):
    """Raised for invalid configuration or settings."""


class ManifestError(ConfigurationError):
    """Raised when a job/jobset manifest cannot be loaded or validated."""


class ValidationError(GpuFabricError):
    """Raised when an input fails semantic validation."""


class SchedulerError(GpuFabricError):
    """Raised for scheduler-level failures."""


class LeaseError(SchedulerError):
    """Raised when a job lease is missing, expired, or held by another owner."""


class RegistryError(GpuFabricError):
    """Raised for persistent registry failures."""


class CheckpointError(GpuFabricError):
    """Raised for checkpoint creation, verification, or restore failures."""


class ArtifactError(GpuFabricError):
    """Raised for artifact collection or integrity failures."""


class SecurityError(GpuFabricError):
    """Raised when a security invariant is violated."""


class PolicyViolation(GpuFabricError):
    """Raised when a job violates the active resource/cost policy."""


class UnsafeArchiveError(SecurityError):
    """Raised when an archive contains traversal, symlinks, or oversized data."""


class UnsupportedOperation(GpuFabricError, NotImplementedError):
    """Raised when a provider does not support the requested operation.

    Subclasses :class:`NotImplementedError` for backwards compatibility with the
    original scaffold contract.
    """


class ProviderError(GpuFabricError):
    """Base class for provider failures."""

    kind: FailureKind

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message, retryable=retryable)


class ProviderUnavailable(ProviderError):
    """The provider is temporarily unavailable; retry is appropriate."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class ProviderCommandError(ProviderError):
    """A provider CLI command failed unexpectedly."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class AuthenticationError(ProviderError):
    """Credentials are missing or rejected. Retrying will not help."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class QuotaExceeded(ProviderError):
    """The provider quota is exhausted. Retry after the quota resets."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class InvalidJobError(ProviderError):
    """The provider rejected the job as invalid. Retrying will not help."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class PermanentProviderError(ProviderError):
    """A provider failure that must not be retried."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


class TransientProviderError(ProviderError):
    """A provider failure that may succeed on retry."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)
