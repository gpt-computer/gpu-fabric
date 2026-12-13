"""Health checking and aggregated health reports."""

from __future__ import annotations

from dataclasses import dataclass, field

from gpu_fabric.core.capabilities import ProviderHealth
from gpu_fabric.providers.base import BaseProvider


@dataclass(frozen=True)
class HealthReport:
    healthy: bool
    checks: list[dict[str, object]] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {"healthy": self.healthy, "checks": self.checks}


def check_providers(
    providers: dict[str, BaseProvider] | None = None,
) -> list[ProviderHealth]:
    from gpu_fabric.providers.registry import all_providers

    selected = providers or all_providers()
    results: list[ProviderHealth] = []
    for provider in selected.values():
        try:
            results.append(provider.health_check())
        except Exception as exc:  # health probes are best-effort
            results.append(
                ProviderHealth(
                    name=provider.info.name,
                    healthy=False,
                    detail=f"health probe raised {type(exc).__name__}: {exc}",
                )
            )
    return results


def build_health_report(providers: dict[str, BaseProvider] | None = None) -> HealthReport:
    checks: list[dict[str, object]] = []
    for health in check_providers(providers):
        checks.append(health.model_dump())
    return HealthReport(healthy=all(bool(item.get("healthy")) for item in checks), checks=checks)
