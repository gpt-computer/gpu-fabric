"""Scheduling policies and provider filtering."""

from __future__ import annotations

from gpu_fabric.core.capabilities import Capabilities
from gpu_fabric.exceptions import PolicyViolation
from gpu_fabric.models import JobSpec, ResourcePolicy
from gpu_fabric.security.policies import enforce_policy


def select_providers(
    job: JobSpec,
    policy: ResourcePolicy,
    capabilities: dict[str, Capabilities],
    *,
    requested: list[str] | None = None,
) -> list[str]:
    """Return providers that satisfy policy and declared resource requirements.

    This is a static filter; live availability is the scheduler/probe's job.
    """
    candidates = requested or list(capabilities)
    selected: list[str] = []
    for name in candidates:
        caps = capabilities.get(name)
        if caps is None:
            continue
        if job.resources.accelerator == "nvidia" and not caps.supports_gpu:
            continue
        if job.resources.accelerator == "none" and not caps.supports_cpu:
            continue
        if caps.requires_payment() and not policy.automatic_paid_fallback:
            continue
        if policy.allowed_providers and name not in policy.allowed_providers:
            continue
        selected.append(name)
    return selected


def enforce_job_policy(
    job: JobSpec,
    policy: ResourcePolicy,
    capabilities: Capabilities,
) -> None:
    enforce_policy(
        job,
        policy,
        provider=capabilities.name,
        provider_cost=capabilities.cost_model.value,
    )


__all__ = ["select_providers", "enforce_job_policy", "PolicyViolation"]
