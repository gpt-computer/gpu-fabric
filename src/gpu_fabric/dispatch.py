from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from gpu_fabric.exceptions import PolicyViolation
from gpu_fabric.jobset import load_jobset_jobs
from gpu_fabric.models import JobSetSpec, JobSpec, ResourcePolicy
from gpu_fabric.providers import get_provider
from gpu_fabric.registry import RunRegistry
from gpu_fabric.security.policies import enforce_policy


@dataclass(frozen=True)
class DispatchResult:
    run_id: str
    job_id: str
    provider: str
    status: str
    message: str


def dispatch_jobset(
    jobset: JobSetSpec,
    jobset_path: Path,
    state_dir: Path,
    registry: RunRegistry,
    provider: str,
    *,
    confirm_local: bool = False,
    max_parallel: int | None = None,
    policy: ResourcePolicy | None = None,
) -> list[DispatchResult]:
    """Fan out independent jobs to one explicitly selected provider.

    This is bounded submit-time fan-out, not a persistent queue, live capacity
    reservation, or cross-provider failover system.
    """
    provider = provider.lower().strip()
    if provider not in {"kaggle", "colab", "local", "github-actions"}:
        raise ValueError("provider must be one of: kaggle, colab, local, github-actions")
    if provider == "local" and not confirm_local:
        raise ValueError("Local jobset dispatch requires --confirm-local")
    jobs = load_jobset_jobs(jobset, jobset_path)
    workers = jobset.max_parallel_submissions if max_parallel is None else max_parallel
    if workers < 1 or workers > 64:
        raise ValueError("max_parallel must be between 1 and 64")
    state_dir.mkdir(parents=True, exist_ok=True)
    adapter = get_provider(provider)
    capabilities = adapter.capabilities()

    def submit_one(item: tuple[Path, JobSpec]) -> DispatchResult:
        manifest_path, job = item
        run_id = f"{job.id}-{uuid.uuid4().hex[:8]}"
        if policy is not None:
            try:
                enforce_policy(
                    job,
                    policy,
                    provider=provider,
                    provider_cost=capabilities.cost_model.value,
                )
            except PolicyViolation as exc:
                registry.create(
                    run_id,
                    job.id,
                    provider,
                    job.model_dump(mode="json"),
                    status="failed",
                    message=str(exc),
                    manifest_path=str(manifest_path),
                )
                return DispatchResult(run_id, job.id, provider, "failed", str(exc))
        registry.create(
            run_id,
            job.id,
            provider,
            job.model_dump(mode="json"),
            status="planned",
            manifest_path=str(manifest_path),
        )
        try:
            if provider in {"kaggle", "github-actions"}:
                result = adapter.submit_job(job, manifest_path, state_dir, run_id=run_id)
                registry.update(
                    run_id,
                    status="submitted",
                    external_id=result.external_id,
                    message=result.message,
                )
                return DispatchResult(run_id, job.id, provider, "submitted", result.message)
            if provider == "colab":
                notebook, bundle = adapter.export(  # type: ignore[attr-defined]
                    job, manifest_path, state_dir / "colab" / run_id
                )
                message = f"Manual Colab export: notebook={notebook}; bundle={bundle}"
                registry.update(
                    run_id, status="submitted", external_id=str(notebook), message=message
                )
                return DispatchResult(run_id, job.id, provider, "submitted", message)

            output_dir = state_dir / "runs" / run_id / "outputs"
            log_path = state_dir / "runs" / run_id / "logs" / "job.log"
            registry.update(run_id, status="running", external_id=str(output_dir))
            code = adapter.run_local(  # type: ignore[attr-defined]
                job, manifest_path, output_dir, log_path=log_path
            )
            status = "completed" if code == 0 else "failed"
            message = f"Local process exit code: {code}"
            registry.update(run_id, status=status, message=message, output_dir=str(output_dir))
            return DispatchResult(run_id, job.id, provider, status, message)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            registry.update(run_id, status="failed", message=message)
            return DispatchResult(run_id, job.id, provider, "failed", message)

    results: dict[str, DispatchResult] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gpu-fabric-dispatch") as pool:
        futures = {pool.submit(submit_one, item): item[1].id for item in jobs}
        for future in as_completed(futures):
            job_id = futures[future]
            results[job_id] = future.result()
    return [results[job.id] for _, job in jobs]
