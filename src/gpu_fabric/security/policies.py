"""Resource-policy enforcement."""

from __future__ import annotations

from decimal import Decimal

from gpu_fabric.exceptions import PolicyViolation
from gpu_fabric.models import JobSpec, ResourcePolicy


def _provider_cost_known(provider: str) -> bool:
    # Providers whose zero-cost behaviour is documented and enforced by the
    # adapters. Unknown providers must be rejected unless explicitly allowed.
    return provider in {"local", "colab", "kaggle", "github-actions"}


def enforce_policy(
    job: JobSpec,
    policy: ResourcePolicy,
    *,
    provider: str | None = None,
    provider_cost: str = "unknown",
) -> None:
    """Raise :class:`PolicyViolation` if a job violates the resource policy.

    ``provider_cost`` is one of ``free``, ``free_tier``, ``paid``, ``unknown``.
    """
    if job.policy.maximum_cost_usd > policy.maximum_cost_usd:
        raise PolicyViolation(
            f"Job cost ceiling {job.policy.maximum_cost_usd} exceeds policy "
            f"{policy.maximum_cost_usd}"
        )
    if job.execution.timeout_minutes > policy.maximum_execution_minutes:
        raise PolicyViolation(
            f"Job timeout {job.execution.timeout_minutes}m exceeds policy maximum "
            f"{policy.maximum_execution_minutes}m"
        )
    if job.execution.retries > policy.maximum_retries:
        raise PolicyViolation(
            f"Job retries {job.execution.retries} exceeds policy maximum {policy.maximum_retries}"
        )
    if job.resources.memory_gb > policy.maximum_memory_gb:
        raise PolicyViolation(
            f"Job requests {job.resources.memory_gb}GB RAM; policy maximum is "
            f"{policy.maximum_memory_gb}GB"
        )
    if (
        policy.require_checkpointing_for_long_jobs
        and job.execution.timeout_minutes >= policy.long_job_threshold_minutes
        and job.execution.checkpoint_interval_minutes <= 0
        and job.artifact_store.backend == "local"
    ):
        raise PolicyViolation(
            "Long-running jobs must configure a positive checkpoint interval or a remote "
            "artifact store"
        )
    if policy.allowed_providers and provider and provider not in policy.allowed_providers:
        raise PolicyViolation(f"Provider {provider!r} is not in the configured allowlist")
    if provider_cost == "paid" and not policy.automatic_paid_fallback:
        raise PolicyViolation("Paid providers are disabled by policy")
    if (
        provider_cost == "unknown"
        and not policy.allow_unknown_provider_cost
        and provider is not None
        and not _provider_cost_known(provider)
    ):
        raise PolicyViolation(
            f"Provider {provider!r} has unknown cost and is not allowed by policy"
        )
    if policy.maximum_cost_usd == Decimal("0") and provider_cost == "paid":
        raise PolicyViolation("Zero-cost policy rejects paid providers")
