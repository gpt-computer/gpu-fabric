"""Provider/resource placement (capability-based planning)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from gpu_fabric.core.capabilities import Capabilities
from gpu_fabric.hardware import detect_hardware
from gpu_fabric.models import JobSpec


@dataclass(frozen=True)
class ProviderPlan:
    provider: str
    decision: str
    reason: str
    execution: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


#: Built-in capability claims used by the planner. These mirror the adapter
#: declarations and must stay truthful.
PROVIDERS: dict[str, dict[str, object]] = {
    "local": {"execution": "local", "cpu": True, "gpu": True},
    "kaggle": {"execution": "submit", "cpu": True, "gpu": True},
    "colab": {"execution": "manual", "cpu": True, "gpu": True},
    "github-actions": {"execution": "submit", "cpu": True, "gpu": False},
    "huggingface": {"execution": "manual", "cpu": False, "gpu": True},
    "lightning": {"execution": "manual", "cpu": True, "gpu": True},
    "paperspace": {"execution": "manual", "cpu": True, "gpu": True},
}


def plan_job(job: JobSpec, requested_provider: str | None = None) -> list[ProviderPlan]:
    """Plan providers by declared capability.

    This performs **no** live capacity or quota checks and never reserves compute.
    """
    selected = [requested_provider] if requested_provider else list(PROVIDERS)
    plans: list[ProviderPlan] = []
    for name in selected:
        if name not in PROVIDERS:
            plans.append(ProviderPlan(name, "unsupported", "Unknown provider adapter", "none"))
            continue
        meta = PROVIDERS[name]
        execution = str(meta["execution"])
        if job.resources.accelerator == "nvidia" and not meta["gpu"]:
            plans.append(ProviderPlan(name, "incompatible", "Job requires NVIDIA GPU", execution))
            continue
        if name == "local":
            plans.append(_plan_local(job, execution))
        elif name in {"kaggle", "github-actions"}:
            qualifier = "GPU" if job.resources.accelerator == "nvidia" else "CPU"
            extra = (
                " Requested VRAM cannot be guaranteed by this planner."
                if job.resources.minimum_vram_gb
                else ""
            )
            plans.append(
                ProviderPlan(
                    name,
                    "conditional",
                    f"{qualifier} submission supported; account quota and live capacity "
                    f"must be checked.{extra}",
                    execution,
                )
            )
        elif name == "huggingface":
            plans.append(
                ProviderPlan(
                    name,
                    "manual",
                    "ZeroGPU is inference-oriented and requires a Space; not a general "
                    "training server.",
                    execution,
                )
            )
        else:
            qualifier = "GPU" if job.resources.accelerator == "nvidia" else "CPU"
            plans.append(
                ProviderPlan(
                    name,
                    "manual",
                    f"{qualifier} execution requires an interactive or provider-managed "
                    "session; manual handoff.",
                    execution,
                )
            )
    return plans


def _plan_local(job: JobSpec, execution: str) -> ProviderPlan:
    hw = detect_hardware()
    if job.resources.accelerator == "nvidia" and not hw.get("cuda_available"):
        return ProviderPlan(
            "local",
            "incompatible",
            "No NVIDIA/CUDA GPU detected on this machine",
            execution,
        )
    if job.resources.minimum_vram_gb and (hw.get("gpu_memory_mb") or 0) < (
        job.resources.minimum_vram_gb * 1024
    ):
        return ProviderPlan(
            "local",
            "incompatible",
            "Detected GPU VRAM is below the requested minimum",
            execution,
        )
    if hw.get("cpu_count") is not None and hw["cpu_count"] < job.resources.cpu_cores:
        return ProviderPlan(
            "local",
            "incompatible",
            "Detected CPU core count is below the requested minimum",
            execution,
        )
    if hw.get("memory_gb") is not None and hw["memory_gb"] < job.resources.memory_gb:
        return ProviderPlan(
            "local",
            "incompatible",
            "Detected system memory is below the requested minimum",
            execution,
        )
    return ProviderPlan(
        "local",
        "eligible",
        "Uses local hardware; execution requires --confirm-local",
        execution,
    )


def resource_matches(capabilities: Capabilities, job: JobSpec) -> bool:
    """Return whether declared capabilities can host the job's hardware needs."""
    if job.resources.accelerator == "nvidia":
        return capabilities.supports_gpu
    return capabilities.supports_cpu
