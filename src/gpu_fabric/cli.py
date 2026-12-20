from __future__ import annotations

import json
import shlex
import subprocess
import uuid
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from gpu_fabric import __version__
from gpu_fabric.artifacts import ArtifactManager, build_artifact_manifest
from gpu_fabric.build import (
    LLVM_PROFILES,
    CMakeBuilder,
    CMakeConfig,
    LLVMBuilder,
    LLVMConfig,
    RustBuildConfig,
    RustBuilder,
    available_targets,
)
from gpu_fabric.checkpoint import CheckpointManager
from gpu_fabric.config import (
    ManifestError,
    Settings,
    load_job,
    load_policy,
    load_providers,
    load_settings,
)
from gpu_fabric.constants import EXIT_ERROR, JobState
from gpu_fabric.core.capabilities import ProviderHealth
from gpu_fabric.dispatch import dispatch_jobset
from gpu_fabric.exceptions import GpuFabricError, UnsupportedOperation
from gpu_fabric.hardware import detect_hardware
from gpu_fabric.jobset import load_jobset, load_jobset_jobs
from gpu_fabric.models import JobSetSpec, JobSpec, ResourcePolicy
from gpu_fabric.notebooks import export_colab_bundle
from gpu_fabric.observability import Metrics, check_providers, run_doctor
from gpu_fabric.providers import (
    all_providers,
    configure_providers,
    get_provider,
    provider_capabilities,
)
from gpu_fabric.providers.base import BaseProvider
from gpu_fabric.registry import RunRegistry
from gpu_fabric.scheduler import Scheduler, plan_job
from gpu_fabric.security import enforce_policy
from gpu_fabric.workers.gpu import gpu_summary

app = typer.Typer(
    no_args_is_help=True, help="Zero-cash, provider-aware GPU and build workload orchestration."
)
job_app = typer.Typer(no_args_is_help=True, help="Validate, plan, submit, and inspect jobs.")
jobset_app = typer.Typer(no_args_is_help=True, help="Plan and fan out independent jobs.")
providers_app = typer.Typer(no_args_is_help=True, help="Inspect provider execution modes.")
artifact_app = typer.Typer(no_args_is_help=True, help="Collect and verify workload artifacts.")
checkpoint_app = typer.Typer(no_args_is_help=True, help="Manage job checkpoints.")
build_app = typer.Typer(no_args_is_help=True, help="Run Rust, C/C++, and LLVM builds.")
resources_app = typer.Typer(no_args_is_help=True, help="Report available resources.")
app.add_typer(job_app, name="job")
app.add_typer(jobset_app, name="jobset")
app.add_typer(providers_app, name="providers")
app.add_typer(artifact_app, name="artifact")
app.add_typer(checkpoint_app, name="checkpoint")
app.add_typer(build_app, name="build")
app.add_typer(resources_app, name="resources")
console = Console()
metrics = Metrics()


# ---------------------------------------------------------------------------
# context helpers


@app.callback()
def main(
    ctx: typer.Context,
    state_dir: Path = typer.Option(
        Path(".gpu-fabric"), "--state-dir", envvar="GPU_FABRIC_STATE_DIR"
    ),
    json_output: bool = typer.Option(False, "--json", "-j", help="Machine-readable JSON output."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress informational output."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose diagnostics."),
    log_json: bool = typer.Option(False, "--log-json", help="Emit structured JSON logs."),
    config_file: Path | None = typer.Option(None, "--config", help="Optional settings YAML."),
) -> None:
    """Manage local state and provider-aware workload execution."""
    from gpu_fabric.logging import configure_logging

    ctx.ensure_object(dict)
    ctx.obj.update(
        {
            "state_dir": state_dir.expanduser().resolve(),
            "json": json_output,
            "quiet": quiet,
            "verbose": verbose,
            "config_file": config_file,
        }
    )
    configure_logging(
        "DEBUG" if verbose else "WARNING" if quiet else "INFO",
        json_logs=log_json,
    )
    _provider_config(ctx)


def _state(ctx: typer.Context) -> Path:
    return Path(ctx.obj["state_dir"])


def _registry(ctx: typer.Context) -> RunRegistry:
    return RunRegistry(_state(ctx) / "registry.sqlite3")


def _is_json(ctx: typer.Context) -> bool:
    return bool(ctx.obj.get("json"))


def _emit(ctx: typer.Context, payload: Any, *, human: str | None = None) -> None:
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2, default=str))
    elif human is not None and not ctx.obj.get("quiet"):
        console.print(human)


def _load(path: Path) -> JobSpec:
    try:
        return load_job(path)
    except ManifestError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _load_set(path: Path) -> JobSetSpec:
    try:
        return load_jobset(path)
    except ManifestError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _settings(ctx: typer.Context) -> Settings:
    config_file = ctx.obj.get("config_file")
    settings = load_settings(config_file) if config_file else Settings()
    return settings.model_copy(update={"state_dir": _state(ctx)})


def _policy(ctx: typer.Context) -> ResourcePolicy:
    config_file = ctx.obj.get("config_file")
    if config_file is not None:
        return load_policy(config_file)
    default = Path("config/policy.yaml")
    return load_policy(default) if default.is_file() else ResourcePolicy()


def _provider_config(ctx: typer.Context) -> dict[str, Any]:
    """Load the providers config and restrict enabled providers.

    Follows the same pattern as ``_policy()``: an explicit ``--config`` file
    takes precedence, otherwise ``config/providers.yaml`` is used when present.
    Returns the raw providers mapping (empty when the file is absent or
    unreadable). Safe to call multiple times; when the file is absent all
    providers remain enabled (backward compatible).
    """
    config_file = ctx.obj.get("config_file")
    path = config_file or Path("config/providers.yaml")
    if not path.is_file():
        return {}
    try:
        providers = load_providers(path)
    except ManifestError:
        return {}
    enabled = {
        name
        for name, cfg in providers.items()
        if isinstance(cfg, dict) and cfg.get("enabled", True)
    }
    configure_providers(enabled)
    return providers


def _provider(name: str) -> BaseProvider:
    try:
        return get_provider(name)
    except GpuFabricError as exc:
        raise typer.BadParameter(str(exc)) from exc


def _checkpoint_manager(ctx: typer.Context) -> CheckpointManager:
    return CheckpointManager(
        _state(ctx) / "checkpoints", retention=_policy(ctx).checkpoint_retention
    )


def _artifact_manager(ctx: typer.Context) -> ArtifactManager:
    return ArtifactManager(_state(ctx) / "artifacts", max_bytes=_policy(ctx).artifact_limit_bytes)


def _error(message: str, *, code: int = EXIT_ERROR) -> typer.Exit:
    console.print(f"[bold red]Error:[/bold red] {message}", highlight=False)
    return typer.Exit(code=code)


# ---------------------------------------------------------------------------
# top-level commands


@app.command()
def version() -> None:
    """Print version."""
    typer.echo(f"gpu-fabric {__version__}")


@app.command()
def init(ctx: typer.Context) -> None:
    """Create local state directories and a starter configuration."""
    state = _state(ctx)
    for name in ("staging", "runs", "artifacts", "colab", "checkpoints", "logs"):
        (state / name).mkdir(parents=True, exist_ok=True)
    marker = state / "README.txt"
    if not marker.exists():
        marker.write_text(
            "Local gpu-fabric state. Contains staging bundles, outputs, checkpoints, "
            "logs, artifacts and SQLite run metadata.\n",
            encoding="utf-8",
        )
    # Touch the registry so schema problems surface early.
    _registry(ctx)
    _emit(
        ctx,
        {"state_dir": str(state), "initialized": True},
        human=f"Initialized [bold green]{state}[/bold green]",
    )


@app.command()
def doctor(
    ctx: typer.Context,
    network: bool = typer.Option(False, "--network", help="Probe network connectivity."),
) -> None:
    """Inspect Python, dependencies, storage, registry, providers, hardware and toolchains."""
    report = run_doctor(_settings(ctx), include_network=network)
    if _is_json(ctx):
        typer.echo(json.dumps(report, indent=2, default=str))
    else:
        table = Table("Check", "Result")
        table.add_row("Python", report["python"]["version"])
        table.add_row(
            "State dir", "writable" if report["storage"].get("writable") else "NOT WRITABLE"
        )
        table.add_row("Registry", "ok" if report["registry"].get("ok") else "ERROR")
        table.add_row("CUDA available", str(report["hardware"].get("cuda_available")))
        table.add_row("GPU", str(report["hardware"].get("gpu_name")))
        table.add_row("Torch", str(report["hardware"].get("torch_version")))
        if not ctx.obj.get("quiet"):
            console.print(table)
            for name, info in report["dependencies"].items():
                console.print(f"  {name}: {'present' if info['present'] else 'missing'}")
            for problem in report["problems"]:
                console.print(f"[red]problem:[/red] {problem}")
    if not report["healthy"]:
        raise typer.Exit(code=EXIT_ERROR)


@app.command()
def hardware(
    action: str | None = typer.Argument(None, help="'detect' (default) or 'benchmark'."),
) -> None:
    """Detect local CPU/GPU and CUDA availability, or run a small benchmark."""
    action = (action or "detect").lower()
    if action == "bench":
        action = "benchmark"
    if action == "detect":
        console.print_json(json.dumps(detect_hardware(), indent=2, default=str))
    elif action == "benchmark":
        console.print_json(json.dumps(_benchmark(), indent=2, default=str))
    else:
        raise typer.BadParameter("action must be 'detect' or 'benchmark'")


def _benchmark() -> dict[str, Any]:
    import time

    result: dict[str, Any] = {"cpu": {}, "gpu": None}
    started = time.perf_counter()
    total = sum(index * index for index in range(2_000_000))
    result["cpu"] = {
        "operation": "sum(i*i) over 2,000,000 integers",
        "result": total,
        "seconds": round(time.perf_counter() - started, 4),
    }
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            device = torch.device("cuda")
            left = torch.randn(2048, 2048, device=device)
            right = torch.randn(2048, 2048, device=device)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            _ = left @ right
            torch.cuda.synchronize()
            result["gpu"] = {
                "device": torch.cuda.get_device_name(0),
                "operation": "2048x2048 matmul",
                "seconds": round(time.perf_counter() - begin, 4),
            }
    except ImportError:
        result["gpu"] = {"available": False, "reason": "torch not installed"}
    except RuntimeError as exc:  # pragma: no cover - hardware dependent
        result["gpu"] = {"available": False, "reason": str(exc)}
    return result


@app.command("check-policy")
def check_policy(ctx: typer.Context) -> None:
    """Show the enforced default cost policy."""
    policy = _policy(ctx)
    payload = policy.model_dump(mode="json")
    _emit(
        ctx,
        payload,
        human=(
            f"Maximum job spend: [bold green]${policy.maximum_cost_usd}[/bold green]\n"
            f"Automatic paid fallback: {'enabled' if policy.automatic_paid_fallback else '[bold red]disabled[/bold red]'}\n"
            f"Unknown-cost providers allowed: {policy.allow_unknown_provider_cost}"
        ),
    )


# ---------------------------------------------------------------------------
# providers


@providers_app.command("list")
def providers_list(ctx: typer.Context) -> None:
    """List supported execution adapters and their modes."""
    providers_cfg = _provider_config(ctx)
    rows = []
    for name, provider in all_providers().items():
        caps = provider.capabilities()
        rows.append(
            {
                "provider": name,
                "execution": caps.execution_mode.value,
                "cpu": caps.supports_cpu,
                "gpu": caps.supports_gpu,
                "ssh": caps.supports_ssh,
                "cost": caps.cost_model.value,
                "notes": caps.notes,
                "enabled": True,
            }
        )
    # Providers explicitly disabled in config are withheld from the registry;
    # list them too so their disabled status remains visible.
    for name in sorted(providers_cfg):
        conf = providers_cfg.get(name)
        if not isinstance(conf, dict) or conf.get("enabled", True):
            continue
        rows.append(
            {
                "provider": name,
                "execution": str(conf.get("execution", conf.get("mode", "unknown"))),
                "cpu": bool(conf.get("supports_cpu", False)),
                "gpu": bool(conf.get("supports_gpu", False)),
                "ssh": False,
                "cost": "unknown",
                "notes": str(conf.get("note", "")),
                "enabled": False,
            }
        )
    rows.sort(key=lambda row: row["provider"])
    if _is_json(ctx):
        typer.echo(json.dumps(rows, indent=2))
        return
    table = Table("Provider", "Mode", "CPU", "GPU", "SSH", "Cost", "Enabled", "Notes")
    for row in rows:
        table.add_row(
            str(row["provider"]),
            str(row["execution"]),
            _yes(row["cpu"]),
            _yes(row["gpu"]),
            _yes(row["ssh"]),
            str(row["cost"]),
            _yes(row["enabled"]),
            str(row["notes"]),
        )
    console.print(table)


@providers_app.command("inspect")
def providers_inspect(ctx: typer.Context, name: str) -> None:
    """Show capability claims for one provider."""
    provider = _provider(name)
    caps = provider.capabilities()
    health = _safe_health(provider)
    payload = {"capabilities": caps.model_dump(mode="json"), "health": health.model_dump()}
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2))
        return
    table = Table("Capability", "Value")
    for key, value in caps.model_dump(mode="json").items():
        table.add_row(key, str(value))
    console.print(table)
    console.print(f"Health: {'healthy' if health.healthy else 'unhealthy'} — {health.detail}")


@providers_app.command("health")
def providers_health(
    ctx: typer.Context, require_all: bool = typer.Option(False, "--require-all")
) -> None:
    """Probe provider authentication/CLI availability."""
    health = check_providers()
    if _is_json(ctx):
        typer.echo(json.dumps([item.model_dump() for item in health], indent=2))
    else:
        table = Table("Provider", "Healthy", "Authenticated", "Detail")
        for item in health:
            table.add_row(item.name, _yes(item.healthy), str(item.authenticated), item.detail)
        console.print(table)
    if require_all and not all(item.healthy for item in health):
        raise typer.Exit(code=EXIT_ERROR)


def _safe_health(provider: BaseProvider) -> ProviderHealth:
    try:
        return provider.health_check()
    except Exception as exc:  # health is best-effort
        return ProviderHealth(name=provider.info.name, healthy=False, detail=str(exc))


def _yes(value: object) -> str:
    return "yes" if value else "no"


# ---------------------------------------------------------------------------
# jobs


@job_app.command("create")
def job_create(
    ctx: typer.Context,
    job_id: str = typer.Option(..., "--id", help="Job identifier."),
    command: str = typer.Option(..., "--command", help="Command line (shell-like quoting)."),
    name: str | None = typer.Option(None, "--name"),
    kind: str = typer.Option("gpu-training", "--kind"),
    source_dir: str = typer.Option(".", "--source-dir"),
    accelerator: str = typer.Option("none", "--accelerator"),
    cpu_cores: int = typer.Option(2, "--cpu-cores"),
    memory_gb: int = typer.Option(4, "--memory-gb"),
    minimum_vram_gb: int | None = typer.Option(None, "--minimum-vram-gb"),
    timeout_minutes: int = typer.Option(180, "--timeout-minutes"),
    checkpoint_interval_minutes: int = typer.Option(10, "--checkpoint-interval-minutes"),
    retries: int = typer.Option(1, "--retries"),
    output: Path = typer.Option(Path("job.yaml"), "--output"),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    """Create a validated starter job manifest."""
    if output.exists() and not force:
        raise typer.BadParameter(f"{output} exists; pass --force to overwrite")
    raw = {
        "schema_version": "1.0",
        "id": job_id,
        "name": name or job_id,
        "kind": kind,
        "source_dir": source_dir,
        "command": shlex.split(command),
        "resources": {
            "accelerator": accelerator,
            "cpu_cores": cpu_cores,
            "memory_gb": memory_gb,
            **({"minimum_vram_gb": minimum_vram_gb} if minimum_vram_gb else {}),
        },
        "execution": {
            "timeout_minutes": timeout_minutes,
            "checkpoint_interval_minutes": checkpoint_interval_minutes,
            "retries": retries,
        },
        "policy": {"maximum_cost_usd": 0},
    }
    try:
        job = JobSpec.model_validate(raw)
    except Exception as exc:
        raise typer.BadParameter(f"Could not build a valid manifest: {exc}") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(job.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    _emit(
        ctx,
        {"path": str(output), "job": job.model_dump(mode="json")},
        human=f"Wrote [bold]{output}[/bold]",
    )


@job_app.command("validate")
def job_validate(ctx: typer.Context, manifest: Path) -> None:
    """Validate a YAML job manifest."""
    job = _load(manifest)
    payload = {
        "valid": True,
        "id": job.id,
        "kind": job.kind,
        "command": job.command,
        "maximum_cost_usd": str(job.policy.maximum_cost_usd),
    }
    _emit(
        ctx,
        payload,
        human=(
            f"[bold green]Valid[/bold green]: {job.id} ({job.kind})\n"
            f"Command: {job.command}\nCost ceiling: ${job.policy.maximum_cost_usd}"
        ),
    )


@job_app.command("plan")
def job_plan(
    ctx: typer.Context, manifest: Path, provider: str | None = typer.Option(None, "--provider")
) -> None:
    """Plan providers by capability; no remote availability is implied."""
    job = _load(manifest)
    plans = plan_job(job, provider)
    if _is_json(ctx):
        typer.echo(json.dumps([item.as_dict() for item in plans], indent=2))
        return
    table = Table("Provider", "Decision", "Execution", "Reason")
    for item in plans:
        table.add_row(item.provider, item.decision, item.execution, item.reason)
    console.print(table)
    console.print(
        "[dim]Plan checks declared capabilities only; it does not reserve or verify live provider capacity.[/dim]"
    )


@job_app.command("export-colab")
def job_export_colab(
    ctx: typer.Context,
    manifest: Path,
    output_dir: Path | None = typer.Option(None, "--output-dir"),
) -> None:
    """Export an interactive Colab notebook and matching source bundle."""
    job = _load(manifest)
    destination = (output_dir or _state(ctx) / "colab").resolve()
    notebook, bundle = ColabAdapterExport(job, manifest, destination)
    _emit(
        ctx,
        {"notebook": str(notebook), "bundle": str(bundle)},
        human=(
            f"Notebook: [bold]{notebook}[/bold]\nSource bundle: [bold]{bundle}[/bold]\n"
            "Open the notebook in Colab, select a runtime, upload the matching bundle, "
            "then execute interactively."
        ),
    )


def ColabAdapterExport(job: JobSpec, manifest: Path, destination: Path) -> tuple[Path, Path]:
    source = Path(job.source_dir)
    if not source.is_absolute():
        source = manifest.resolve().parent / source
    return export_colab_bundle(job, source, destination)


@job_app.command("run")
def job_run(
    ctx: typer.Context,
    manifest: Path,
    provider: str = typer.Option(..., "--provider", case_sensitive=False),
    confirm_local: bool = typer.Option(
        False, "--confirm-local", help="Acknowledge execution of manifest command on this machine."
    ),
    idempotency_key: str | None = typer.Option(None, "--idempotency-key"),
) -> None:
    """Submit to Kaggle or execute locally with explicit acknowledgement."""
    job = _load(manifest)
    run_id = _execute_job(
        ctx,
        job,
        manifest.resolve(),
        provider,
        confirm_local=confirm_local,
        idempotency_key=idempotency_key,
    )
    if _is_json(ctx):
        typer.echo(json.dumps(_registry(ctx).get(run_id), indent=2, default=str))


def _execute_job(
    ctx: typer.Context,
    job: JobSpec,
    manifest_path: Path,
    provider_name: str,
    *,
    confirm_local: bool,
    idempotency_key: str | None,
) -> str:
    provider_name = provider_name.lower().strip()
    provider = _provider(provider_name)
    caps = provider.capabilities()
    if provider_name == "colab":
        raise _error(
            "Colab is interactive-only. Use `gpu-fabric job export-colab` instead.", code=2
        )
    if provider_name not in {"kaggle", "local", "github-actions"}:
        raise _error(
            f"{provider_name} is a manual handoff provider. Use `gpu-fabric providers inspect {provider_name}` "
            f"and the exported bundle.",
            code=2,
        )
    if job.resources.accelerator == "nvidia" and not caps.supports_gpu:
        raise _error(f"{provider_name} does not support NVIDIA GPU workloads.")
    policy = _policy(ctx)
    try:
        enforce_policy(job, policy, provider=provider_name, provider_cost=caps.cost_model.value)
    except GpuFabricError as exc:
        raise _error(str(exc)) from exc
    if provider_name == "local" and not confirm_local:
        raise _error(
            "Local execution requires --confirm-local after reviewing the manifest command", code=2
        )
    registry = _registry(ctx)
    state = _state(ctx)
    run_id = f"{job.id}-{uuid.uuid4().hex[:8]}"
    run_id = registry.create(
        run_id,
        job.id,
        provider_name,
        job.model_dump(mode="json"),
        status=JobState.QUEUED.value,
        idempotency_key=idempotency_key,
        priority=job.priority,
        max_retries=job.execution.retries,
        manifest_path=str(manifest_path),
    )
    try:
        if provider_name == "kaggle":
            submission = provider.submit_job(job, manifest_path, state, run_id=run_id)
            registry.update(
                run_id,
                status="submitted",
                external_id=submission.external_id,
                message=submission.message,
            )
            registry.add_event(run_id, "submitted", submission.message)
            if not _is_json(ctx) and not ctx.obj.get("quiet"):
                console.print(
                    f"[bold green]Submitted[/bold green] {run_id} -> {submission.external_id}"
                )
                if submission.message:
                    console.print(submission.message)
        elif provider_name == "github-actions":
            submission = provider.submit_job(job, manifest_path, state, run_id=run_id)
            registry.update(
                run_id,
                status="submitted",
                external_id=submission.external_id,
                message=submission.message,
            )
            registry.add_event(run_id, "submitted", submission.message)
        else:
            output_dir = state / "runs" / run_id / "outputs"
            log_path = state / "runs" / run_id / "logs" / "job.log"
            registry.update(run_id, status=JobState.RUNNING.value, external_id=str(output_dir))
            registry.record_attempt(run_id, 1, state=JobState.RUNNING.value)
            code = provider.run_local(job, manifest_path, output_dir, log_path=log_path)  # type: ignore[attr-defined]
            status = JobState.SUCCEEDED.value if code == 0 else JobState.FAILED.value
            registry.update(
                run_id,
                status=status,
                message=f"Local process exit code: {code}",
                output_dir=str(output_dir),
            )
            registry.record_attempt(
                run_id, 1, state=status, exit_code=code, message=f"exit code {code}"
            )
            registry.add_event(run_id, status, f"exit code {code}")
            if output_dir.is_dir():
                manifest_data = build_artifact_manifest(output_dir)
                manifest_data.write(output_dir / "artifact-manifest.json")
            if not _is_json(ctx) and not ctx.obj.get("quiet"):
                console.print(f"Local run {run_id}: {status} (exit={code})")
            if code:
                raise typer.Exit(code=code)
    except typer.Exit:
        raise
    except (GpuFabricError, OSError, ValueError, subprocess.SubprocessError) as exc:
        registry.update(run_id, status=JobState.FAILED.value, message=str(exc))
        registry.add_event(run_id, "failed", str(exc))
        raise _error(str(exc)) from exc
    return run_id


@job_app.command("status")
def job_status(
    ctx: typer.Context,
    run_id: str,
    refresh: bool = typer.Option(False, "--refresh"),
) -> None:
    """Show local run state and optionally refresh provider status."""
    registry = _registry(ctx)
    record = registry.get(run_id)
    if record is None:
        raise typer.BadParameter(f"Unknown run ID: {run_id}")
    if refresh and record.get("external_id"):
        try:
            provider = get_provider(record["provider"])
            status = provider.get_job_status(record["external_id"])
            if status.state and status.state not in {"manual", "local", "unknown"}:
                registry.update(run_id, status=status.state, message=status.message)
                record = registry.get(run_id) or record
        except UnsupportedOperation:
            if not ctx.obj.get("quiet"):
                console.print("[yellow]Provider does not support status refresh[/yellow]")
        except GpuFabricError as exc:
            if not ctx.obj.get("quiet"):
                console.print(f"[yellow]Status refresh failed: {exc}[/yellow]")
    if _is_json(ctx):
        typer.echo(json.dumps(record, indent=2, default=str))
    else:
        table = Table("Field", "Value")
        for key in (
            "run_id",
            "job_id",
            "provider",
            "status",
            "external_id",
            "message",
            "attempt",
            "updated_at",
        ):
            table.add_row(key, str(record.get(key)))
        console.print(table)
        attempts = registry.list_attempts(run_id)
        if attempts and not ctx.obj.get("quiet"):
            console.print("Attempts:")
            for attempt in attempts:
                console.print(
                    f"  {attempt['attempt']}: {attempt['state']} {attempt.get('message', '')}"
                )


@job_app.command("list")
def job_list(ctx: typer.Context, limit: int = typer.Option(50, min=1, max=500)) -> None:
    """List locally registered runs."""
    records = _registry(ctx).list(limit)
    if _is_json(ctx):
        typer.echo(json.dumps(records, indent=2, default=str))
        return
    table = Table("Run ID", "Job", "Provider", "Status", "Updated")
    for item in records:
        table.add_row(
            item["run_id"], item["job_id"], item["provider"], item["status"], item["updated_at"]
        )
    console.print(table)


@job_app.command("cancel")
def job_cancel(ctx: typer.Context, run_id: str) -> None:
    """Cancel a queued or active job locally."""
    registry = _registry(ctx)
    scheduler = Scheduler(registry, provider_capabilities(), policy=_policy(ctx))
    cancelled = scheduler.cancel(run_id)
    if not cancelled:
        raise _error(f"Run {run_id} cannot be cancelled (unknown or terminal)")
    _emit(ctx, {"run_id": run_id, "status": "cancelled"}, human=f"Cancelled {run_id}")


@job_app.command("retry")
def job_retry(
    ctx: typer.Context,
    run_id: str,
    manifest: Path | None = typer.Option(None, "--manifest", help="Reuse this manifest."),
    provider: str | None = typer.Option(None, "--provider"),
    confirm_local: bool = typer.Option(False, "--confirm-local"),
) -> None:
    """Retry a failed or interrupted job as a new run."""
    record = _registry(ctx).get(run_id)
    if record is None:
        raise _error(f"Unknown run ID: {run_id}")
    if manifest is not None:
        job = _load(manifest)
        manifest_path = manifest.resolve()
    else:
        job = JobSpec.model_validate(record["manifest"])
        stored = record.get("manifest_path")
        if stored:
            manifest_path = Path(stored)
        else:
            raise _error("No stored manifest path; pass --manifest to retry this job")
    new_run = _execute_job(
        ctx,
        job,
        manifest_path,
        provider or record["provider"],
        confirm_local=confirm_local,
        idempotency_key=None,
    )
    _emit(ctx, {"run_id": new_run, "retried_from": run_id}, human=f"Retried as {new_run}")


@job_app.command("logs")
def job_logs(
    ctx: typer.Context,
    run_id: str,
    tail: int = typer.Option(200, "--tail", min=1, max=10000),
) -> None:
    """Show captured local logs for a run."""
    candidates = [
        _state(ctx) / "runs" / run_id / "logs" / "job.log",
        _state(ctx) / "runs" / run_id / "outputs" / "attempts.txt",
    ]
    log_path = next((path for path in candidates if path.is_file()), None)
    if log_path is None:
        raise _error(f"No logs found for {run_id}")
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
    if _is_json(ctx):
        typer.echo(
            json.dumps({"run_id": run_id, "log_path": str(log_path), "lines": lines}, indent=2)
        )
    else:
        for line in lines:
            typer.echo(line)


@job_app.command("export-github-actions")
def job_export_github_actions(
    ctx: typer.Context,
    manifest: Path,
    output_dir: Path | None = typer.Option(None, "--output-dir"),
) -> None:
    """Render a GitHub Actions workflow for a CPU-compatible job."""
    job = _load(manifest)
    provider = _provider("github-actions")
    destination = (output_dir or _state(ctx) / "github-actions" / job.id).resolve()
    workflow = provider.prepare_job(job, manifest.resolve(), destination)  # type: ignore[attr-defined]
    _emit(ctx, {"workflow": str(workflow)}, human=f"Workflow: [bold]{workflow}[/bold]")


# ---------------------------------------------------------------------------
# jobsets


@jobset_app.command("validate")
def jobset_validate(ctx: typer.Context, manifest: Path) -> None:
    """Validate every job and path in a jobset."""
    jobset = _load_set(manifest)
    try:
        jobs = load_jobset_jobs(jobset, manifest)
    except ManifestError as exc:
        raise typer.BadParameter(str(exc)) from exc
    payload = {"valid": True, "id": jobset.id, "jobs": [job.id for _path, job in jobs]}
    _emit(ctx, payload, human=f"[bold green]Valid[/bold green]: {jobset.id} ({len(jobs)} jobs)")


@jobset_app.command("plan")
def jobset_plan(ctx: typer.Context, manifest: Path) -> None:
    """Validate every job in a jobset and show provider plans."""
    jobset = _load_set(manifest)
    try:
        jobs = load_jobset_jobs(jobset, manifest)
    except ManifestError as exc:
        raise typer.BadParameter(str(exc)) from exc
    rows = []
    for _job_path, job in jobs:
        for item in plan_job(job):
            rows.append({"job_id": job.id, "kind": job.kind, **item.as_dict()})
    if _is_json(ctx):
        typer.echo(json.dumps(rows, indent=2))
        return
    console.print(
        f"[bold]{jobset.name}[/bold] ({len(jobs)} jobs; max parallel={jobset.max_parallel_submissions})"
    )
    table = Table("Job", "Kind", "Provider", "Decision", "Reason")
    for row in rows:
        table.add_row(row["job_id"], row["kind"], row["provider"], row["decision"], row["reason"])
    console.print(table)
    console.print(
        "[dim]Planning does not reserve provider capacity or guarantee free compute.[/dim]"
    )


@jobset_app.command("dispatch")
def jobset_dispatch(
    ctx: typer.Context,
    manifest: Path,
    provider: str = typer.Option(..., "--provider", case_sensitive=False),
    confirm_local: bool = typer.Option(
        False, "--confirm-local", help="Acknowledge local command execution."
    ),
    max_parallel: int | None = typer.Option(None, "--max-parallel", min=1, max=64),
) -> None:
    """Fan out independent jobs to one explicitly selected provider."""
    jobset = _load_set(manifest)
    try:
        results = dispatch_jobset(
            jobset,
            manifest.resolve(),
            _state(ctx),
            _registry(ctx),
            provider,
            confirm_local=confirm_local,
            max_parallel=max_parallel,
            policy=_policy(ctx),
        )
    except (ManifestError, GpuFabricError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    payload = [item.__dict__ for item in results]
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2, default=str))
    else:
        table = Table("Job", "Run ID", "Provider", "Status", "Message")
        for item in results:
            table.add_row(item.job_id, item.run_id, item.provider, item.status, item.message)
        console.print(table)
    if any(item.status == "failed" for item in results):
        raise typer.Exit(code=EXIT_ERROR)


@jobset_app.command("status")
def jobset_status(ctx: typer.Context, manifest: Path) -> None:
    """Show the latest registry state for each job in a jobset."""
    jobset = _load_set(manifest)
    try:
        jobs = load_jobset_jobs(jobset, manifest)
    except ManifestError as exc:
        raise typer.BadParameter(str(exc)) from exc
    records = _registry(ctx).list(500)
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        latest.setdefault(record["job_id"], record)
    payload = [{"job_id": job.id, "run": latest.get(job.id)} for _path, job in jobs]
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2, default=str))
        return
    table = Table("Job", "Latest Run", "Status", "Updated")
    for row in payload:
        maybe_run = row["run"]
        run: dict[str, Any] = maybe_run if isinstance(maybe_run, dict) else {}
        table.add_row(
            str(row["job_id"]),
            str(run.get("run_id", "-")),
            str(run.get("status", "-")),
            str(run.get("updated_at", "-")),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# checkpoints


@checkpoint_app.command("list")
def checkpoint_list(ctx: typer.Context, job_id: str | None = typer.Argument(None)) -> None:
    """List checkpoint generations for a job (or all jobs)."""
    manager = _checkpoint_manager(ctx)
    job_ids = (
        [job_id]
        if job_id
        else sorted(path.name for path in manager.root.iterdir() if path.is_dir())
    )
    payload = []
    for identifier in job_ids:
        for manifest in manager.list(identifier):
            payload.append(manifest.model_dump(mode="json"))
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2))
        return
    table = Table("Job", "Generation", "Attempt", "Files", "Bytes", "Timestamp")
    for item in payload:
        table.add_row(
            item["job_id"],
            str(item["generation"]),
            item["attempt_id"],
            str(len(item["files"])),
            str(item["total_bytes"]),
            item["timestamp"],
        )
    console.print(table)


@checkpoint_app.command("verify")
def checkpoint_verify(
    ctx: typer.Context,
    job_id: str,
    generation: int | None = typer.Option(None, "--generation"),
) -> None:
    """Verify checkpoint checksums and file sizes."""
    manager = _checkpoint_manager(ctx)
    try:
        errors = manager.verify(job_id, generation)
    except GpuFabricError as exc:
        raise _error(str(exc)) from exc
    payload = {"job_id": job_id, "verified": not errors, "errors": errors}
    _emit(ctx, payload, human="Verified" if not errors else f"FAILED: {errors}")
    if errors:
        raise typer.Exit(code=EXIT_ERROR)


@checkpoint_app.command("restore")
def checkpoint_restore(
    ctx: typer.Context,
    job_id: str,
    destination: Path,
    generation: int | None = typer.Option(None, "--generation"),
) -> None:
    """Restore the latest verified checkpoint (or a specific generation)."""
    manager = _checkpoint_manager(ctx)
    try:
        restored = manager.restore(job_id, destination, generation=generation)
    except GpuFabricError as exc:
        raise _error(str(exc)) from exc
    _emit(
        ctx,
        {"job_id": job_id, "restored_to": str(restored)},
        human=f"Restored to [bold]{restored}[/bold]",
    )


# ---------------------------------------------------------------------------
# artifacts


@artifact_app.command("list")
def artifact_list(ctx: typer.Context, run_id: str) -> None:
    """List files recorded for a run's artifacts."""
    manager = _artifact_manager(ctx)
    files = manager.list(run_id)
    if _is_json(ctx):
        typer.echo(json.dumps(files, indent=2))
        return
    table = Table("Path", "Size", "SHA256")
    for item in files:
        table.add_row(str(item["path"]), str(item["size"]), str(item["sha256"])[:16] + "...")
    console.print(table)


@artifact_app.command("pull")
def artifact_pull(
    ctx: typer.Context,
    run_id: str,
    output_dir: Path | None = typer.Option(None, "--output-dir"),
) -> None:
    """Download output files from a completed provider run."""
    registry = _registry(ctx)
    record = registry.get(run_id)
    if record is None:
        raise _error(f"Unknown run ID: {run_id}")
    external_id = record.get("external_id")
    if not external_id:
        raise _error("Run has no provider output handle")
    provider = get_provider(record["provider"])
    destination_root = (output_dir or _state(ctx) / "artifacts").resolve()
    destination = destination_root / run_id
    try:
        manifest = _artifact_manager(ctx).pull(provider, external_id, run_id)
    except GpuFabricError as exc:
        raise _error(str(exc)) from exc
    _emit(
        ctx,
        {"run_id": run_id, "destination": str(destination), "files": len(manifest.files)},
        human=f"Artifacts downloaded to [bold]{destination}[/bold] ({len(manifest.files)} files)",
    )


@artifact_app.command("verify")
def artifact_verify(ctx: typer.Context, run_id: str) -> None:
    """Verify artifact checksums recorded at collection time."""
    manager = _artifact_manager(ctx)
    try:
        errors = manager.verify(run_id)
    except GpuFabricError as exc:
        raise _error(str(exc)) from exc
    _emit(
        ctx,
        {"run_id": run_id, "verified": not errors, "errors": errors},
        human="Verified" if not errors else f"FAILED: {errors}",
    )
    if errors:
        raise typer.Exit(code=EXIT_ERROR)


# ---------------------------------------------------------------------------
# builds


@build_app.command("rust")
def build_rust(
    ctx: typer.Context,
    directory: Path = typer.Option(Path("."), "--directory", "-C"),
    toolchain: str = typer.Option("stable", "--toolchain"),
    command: str = typer.Option("build", "--command", help="build|check|test|clippy|fmt"),
    release: bool = typer.Option(True, "--release/--debug"),
    feature: list[str] = typer.Option([], "--feature"),
    target: str | None = typer.Option(None, "--target"),
    sccache: bool = typer.Option(False, "--sccache"),
    timeout_minutes: int = typer.Option(60, "--timeout-minutes", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Build, test, lint, or format a Rust project."""
    config = RustBuildConfig(
        working_directory=directory.expanduser().resolve(),
        toolchain=toolchain,
        release=release,
        features=tuple(feature),
        target=target,
        use_sccache=sccache,
        timeout_seconds=timeout_minutes * 60,
    )
    builder = RustBuilder(config)
    command = command.lower()
    if command not in {"build", "check", "test", "clippy", "fmt"}:
        raise typer.BadParameter("command must be build, check, test, clippy, or fmt")
    if dry_run:
        args = (
            builder.cargo_args(command)
            if command != "fmt"
            else ["cargo", "fmt", "--all", "--", "--check"]
        )
        _emit(
            ctx,
            {"dry_run": True, "command": args, "targets": available_targets()},
            human=" ".join(args),
        )
        return
    if command == "build":
        result = builder.build()
    elif command == "check":
        result = builder.check()
    elif command == "test":
        result = builder.test()
    elif command == "clippy":
        result = builder.clippy()
    else:
        result = builder.fmt_check()
    payload = {
        "command": list(result.args),
        "returncode": result.returncode,
        "duration_seconds": result.duration_seconds,
        "timed_out": result.timed_out,
        "output": result.combined_output[-4000:],
    }
    _emit(ctx, payload, human=result.combined_output or f"exit {result.returncode}")
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


@build_app.command("cpp")
def build_cpp(
    ctx: typer.Context,
    source: Path = typer.Option(Path("."), "--source", "-S"),
    build_dir: Path = typer.Option(Path("build"), "--build-dir", "-B"),
    build_type: str = typer.Option("Release", "--build-type"),
    target: str | None = typer.Option(None, "--target"),
    compiler: str | None = typer.Option(None, "--compiler"),
    sanitizer: list[str] = typer.Option([], "--sanitizer"),
    ccache: bool = typer.Option(False, "--ccache"),
    run_tests: bool = typer.Option(False, "--test"),
    parallel: int = typer.Option(2, "--parallel", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
    timeout_minutes: int = typer.Option(60, "--timeout-minutes", min=1),
) -> None:
    """Configure and build a C/C++ project with CMake and Ninja."""
    config = CMakeConfig(
        source_directory=source.expanduser().resolve(),
        build_directory=build_dir.expanduser().resolve(),
        build_type=build_type,
        compiler=compiler,
        use_ccache=ccache,
        sanitizers=tuple(sanitizer),
        timeout_seconds=timeout_minutes * 60,
    )
    builder = CMakeBuilder(config)
    if dry_run:
        _emit(
            ctx,
            {
                "dry_run": True,
                "configure": builder.configure_args(),
                "build": builder.build_args(target=target, parallel=parallel),
            },
            human="\n".join(
                [
                    " ".join(builder.configure_args()),
                    " ".join(builder.build_args(target=target, parallel=parallel)),
                ]
            ),
        )
        return
    configure = builder.configure()
    if configure.returncode != 0:
        _emit(
            ctx,
            {"configure": configure.combined_output, "returncode": configure.returncode},
            human=configure.combined_output,
        )
        raise typer.Exit(code=configure.returncode)
    result = builder.build(target=target, parallel=parallel)
    payload: dict[str, Any] = {
        "returncode": result.returncode,
        "output": result.combined_output[-4000:],
    }
    if run_tests and result.returncode == 0:
        test_result = builder.test()
        payload["tests"] = test_result.returncode
        result = test_result
    _emit(ctx, payload, human=result.combined_output or f"exit {result.returncode}")
    if result.returncode != 0:
        raise typer.Exit(code=result.returncode)


@build_app.command("llvm")
def build_llvm(
    ctx: typer.Context,
    source: Path = typer.Option(Path("llvm-project"), "--source", "-S"),
    build_dir: Path = typer.Option(Path("build-llvm"), "--build-dir", "-B"),
    profile: str = typer.Option("minimal", "--profile", help=f"One of {sorted(LLVM_PROFILES)}"),
    version: str = typer.Option("19.1.7", "--version"),
    revision: str | None = typer.Option(None, "--revision"),
    jobs: int | None = typer.Option(None, "--jobs", min=1),
    clone: bool = typer.Option(False, "--clone"),
    configure: bool = typer.Option(False, "--configure"),
    build: bool = typer.Option(False, "--build"),
    run_tests: bool = typer.Option(False, "--test"),
    package: bool = typer.Option(False, "--package"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    timeout_minutes: int = typer.Option(1440, "--timeout-minutes", min=1),
) -> None:
    """Configure, build, test, or package LLVM with resource-aware defaults."""
    if profile not in LLVM_PROFILES:
        raise typer.BadParameter(f"profile must be one of {sorted(LLVM_PROFILES)}")
    selected = LLVM_PROFILES[profile]
    config = LLVMConfig(
        source_directory=source.expanduser().resolve(),
        build_directory=build_dir.expanduser().resolve(),
        version=version,
        revision=revision,
        profile=profile,
        projects=tuple(selected["projects"]),  # type: ignore[arg-type]
        targets=tuple(selected["targets"]),  # type: ignore[arg-type]
        build_type=str(selected["build_type"]),
        parallel_jobs=jobs,
        timeout_seconds=timeout_minutes * 60,
    )
    builder = LLVMBuilder(config)
    if dry_run or not (clone or configure or build or run_tests or package):
        _emit(ctx, builder.prescription(), human=json.dumps(builder.prescription(), indent=2))
        return
    if clone:
        result = builder.clone_source()
        if result.returncode != 0:
            _emit(ctx, {"clone": result.combined_output}, human=result.combined_output)
            raise typer.Exit(code=result.returncode)
    if configure:
        result = builder.configure()
        if result.returncode != 0:
            _emit(ctx, {"configure": result.combined_output}, human=result.combined_output)
            raise typer.Exit(code=result.returncode)
    if build:
        result = builder.build()
        if result.returncode != 0:
            _emit(ctx, {"build": result.combined_output}, human=result.combined_output)
            raise typer.Exit(code=result.returncode)
    if run_tests:
        result = builder.test()
        if result.returncode != 0:
            _emit(ctx, {"test": result.combined_output}, human=result.combined_output)
            raise typer.Exit(code=result.returncode)
    if package:
        result = builder.package()
        if result.returncode != 0:
            _emit(ctx, {"package": result.combined_output}, human=result.combined_output)
            raise typer.Exit(code=result.returncode)
    _emit(
        ctx,
        {"status": "ok", "build_directory": str(config.build_directory)},
        human="LLVM build steps completed",
    )


# ---------------------------------------------------------------------------
# resources


@resources_app.command("report")
def resources_report(ctx: typer.Context) -> None:
    """Report CPU/GPU, disk, registry, and provider resource state."""
    hardware = detect_hardware()
    registry_stats = _registry(ctx).stats()
    system = _settings(ctx)
    from gpu_fabric.utils.filesystem import free_disk_bytes

    payload = {
        "hardware": hardware,
        "gpu": gpu_summary(),
        "registry": registry_stats,
        "storage": {
            "state_dir": str(_state(ctx)),
            "free_bytes": free_disk_bytes(_state(ctx)),
        },
        "policy": system.policy.model_dump(mode="json"),
    }
    if _is_json(ctx):
        typer.echo(json.dumps(payload, indent=2, default=str))
        return
    table = Table("Resource", "Value")
    table.add_row("CPU cores", str(hardware.get("cpu_count")))
    table.add_row("Memory (GB)", str(hardware.get("memory_gb")))
    table.add_row("GPU", str(hardware.get("gpu_name")))
    table.add_row("GPU VRAM (MB)", str(hardware.get("gpu_memory_mb")))
    table.add_row("CUDA available", str(hardware.get("cuda_available")))
    table.add_row("Free disk (bytes)", str(payload["storage"]["free_bytes"]))
    table.add_row("Runs", str(registry_stats["total"]))
    console.print(table)


def run() -> None:
    app()


__all__ = [
    "app",
    "run",
    "main",
    "job_app",
    "jobset_app",
    "providers_app",
    "artifact_app",
    "checkpoint_app",
    "build_app",
    "resources_app",
]
