from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode
from gpu_fabric.exceptions import SchedulerError, UnsupportedOperation
from gpu_fabric.models import JobSpec
from gpu_fabric.observability import Metrics, build_health_report, check_providers, run_doctor
from gpu_fabric.providers import (
    GitHubActionsAdapter,
    HuggingFaceAdapter,
    LocalAdapter,
    all_providers,
    get_provider,
    provider_capabilities,
)
from gpu_fabric.providers.base import BaseProvider, ProviderInfo
from gpu_fabric.providers.colab import ColabManualAdapter
from gpu_fabric.providers.lightning import LightningAdapter
from gpu_fabric.providers.paperspace import PaperspaceAdapter
from gpu_fabric.utils.subprocess import CommandResult
from gpu_fabric.workers import (
    ExecutionResult,
    Heartbeat,
    cpu_satisfies,
    cpu_summary,
    detect_runtime,
    execute,
    gpu_summary,
    heartbeat_age_seconds,
    mixed_precision_supported,
    read_heartbeat,
    validate_gpu_requirements,
)
from gpu_fabric.workers.heartbeat import make_beater


def _job(tmp_path: Path, *, accelerator: str = "nvidia", timeout: int = 5) -> JobSpec:
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    return JobSpec.model_validate(
        {
            "schema_version": "1.0",
            "id": "provider-job",
            "name": "Provider job",
            "kind": "gpu-training",
            "source_dir": str(source),
            "command": [sys.executable, "-c", "print('hello')"],
            "resources": {"accelerator": accelerator, "cpu_cores": 1, "memory_gb": 1},
            "execution": {"timeout_minutes": timeout},
        }
    )


def test_base_provider_defaults(tmp_path: Path) -> None:
    class Minimal(BaseProvider):
        info = ProviderInfo("minimal", "none", False, False, "none")
        execution_mode = ExecutionMode.NONE
        cost_model = CostModel.UNKNOWN

    provider = Minimal()
    assert provider.capabilities().name == "minimal"
    assert provider.health_check().healthy is False
    assert provider.validate_job(_job(tmp_path)) == [
        "minimal does not support NVIDIA GPU workloads"
    ]
    with pytest.raises(UnsupportedOperation):
        provider.prepare_job(_job(tmp_path), tmp_path / "job.yaml", tmp_path)
    with pytest.raises(UnsupportedOperation):
        provider.submit_job(_job(tmp_path), tmp_path / "job.yaml", tmp_path)
    with pytest.raises(UnsupportedOperation):
        provider.get_job_status("x")
    with pytest.raises(UnsupportedOperation):
        provider.cancel_job("x")
    with pytest.raises(UnsupportedOperation):
        provider.collect_artifacts("x", tmp_path)
    assert provider.cleanup("x") is None


def test_local_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = LocalAdapter()
    job = _job(tmp_path)
    assert provider.capabilities().supports_gpu
    assert provider.health_check().healthy
    assert provider.validate_job(job) == []
    with pytest.raises(UnsupportedOperation):
        provider.submit(job, tmp_path / "job.yaml", tmp_path)

    manifest = tmp_path / "job.yaml"
    manifest.write_text("{}")
    output = tmp_path / "out"
    log = tmp_path / "logs" / "run.log"
    assert provider.run_local(job, manifest, output, log_path=log) == 0
    assert (output / "environment.json").is_file()
    assert log.is_file()

    failing = job.model_copy(update={"command": [sys.executable, "-c", "raise SystemExit(7)"]})
    assert provider.run_local(failing, manifest, tmp_path / "out2") == 7
    missing = job.model_copy(update={"command": [str(tmp_path / "missing")]})
    with pytest.raises(FileNotFoundError):
        provider.run_local(missing, manifest, tmp_path / "out3")
    with pytest.raises(ValueError):
        provider.run_local(
            job.model_copy(update={"source_dir": str(tmp_path / "nope")}), manifest, output
        )

    assert provider.get_job_status("x").terminal
    assert "synchronous" in provider.status("x")
    source = tmp_path / "collect"
    source.mkdir()
    assert provider.collect(str(source), tmp_path / "dest") == source
    with pytest.raises(UnsupportedOperation):
        provider.collect(str(tmp_path / "missing"), tmp_path / "dest")
    assert provider.collect_artifacts(str(source), tmp_path / "dest") == source
    assert provider.cancel_job("x") is False


def test_github_actions_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GitHubActionsAdapter()
    job = _job(tmp_path)
    assert provider.capabilities().supports_cpu
    assert "no GPU" in " ".join(provider.validate_job(job))

    monkeypatch.delenv("GPU_FABRIC_GITHUB_REPO", raising=False)
    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: None)
    health = provider.health_check()
    assert health.healthy is False
    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: "/usr/bin/gh")
    assert provider.health_check().healthy is False
    monkeypatch.setenv("GPU_FABRIC_GITHUB_REPO", "owner/repo")
    assert provider.health_check().healthy is True

    workflow = provider.render_workflow(job)
    assert "runs-on: ubuntu-latest" in workflow
    manifest = tmp_path / "job.yaml"
    manifest.write_text("{}")
    staging = tmp_path / "staging"
    assert provider.prepare_job(job, manifest, staging).is_file()
    assert (staging / "job.json").is_file()
    assert (staging / "source-link.txt").is_file()
    with pytest.raises(UnsupportedOperation):
        provider.submit(job, manifest, tmp_path)
    with pytest.raises(UnsupportedOperation):
        provider.submit_job(job, manifest, tmp_path)

    monkeypatch.setenv("GPU_FABRIC_GITHUB_WORKFLOW", "build.yml")
    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: None)
    with pytest.raises(UnsupportedOperation):
        provider.submit_job(job, manifest, tmp_path)
    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(
        "gpu_fabric.providers.github_actions.run_command",
        lambda *args, **kwargs: CommandResult(args=("gh",), returncode=0, stdout="queued"),
    )
    submission = provider.submit_job(job, manifest, tmp_path, run_id="run")
    assert submission.external_id == "owner/repo:build.yml"
    assert submission.staging_dir and submission.staging_dir.is_dir()

    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: None)
    with pytest.raises(UnsupportedOperation):
        provider.get_job_status("owner/repo:build.yml")
    monkeypatch.setattr("gpu_fabric.providers.github_actions.which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(
        "gpu_fabric.providers.github_actions.run_command",
        lambda *args, **kwargs: CommandResult(args=("gh",), returncode=0, stdout="[]"),
    )
    assert provider.get_job_status("owner/repo:build.yml").state == "unknown"
    monkeypatch.setattr(
        "gpu_fabric.providers.github_actions.run_command",
        lambda *args, **kwargs: CommandResult(
            args=("gh",),
            returncode=0,
            stdout='[{"status":"completed","conclusion":"success"}]',
        ),
    )
    status = provider.get_job_status("owner/repo:build.yml")
    assert status.terminal and status.succeeded is True
    with pytest.raises(UnsupportedOperation):
        provider.cancel_job("x")
    with pytest.raises(UnsupportedOperation):
        provider.collect_artifacts("x", tmp_path)


def test_huggingface_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = HuggingFaceAdapter()
    job = _job(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert provider.health_check().healthy is False
    monkeypatch.setenv("HF_TOKEN", "token")
    assert provider.health_check().healthy is True
    warnings = provider.validate_job(job)
    assert any("training" in warning for warning in warnings)
    snippet = provider.render_space_snippet(job)
    assert "@spaces.GPU" in snippet
    manifest = tmp_path / "job.yaml"
    manifest.write_text("{}")
    staging = tmp_path / "hf"
    provider.prepare_job(job, manifest, staging)
    assert (staging / "source").is_dir()
    assert (staging / "zero_gpu_snippet.py").is_file()
    assert (staging / "README.md").is_file()
    with pytest.raises(UnsupportedOperation):
        provider.submit(job, manifest, tmp_path)
    with pytest.raises(UnsupportedOperation):
        provider.submit_job(job, manifest, tmp_path)
    assert provider.get_job_status("x").state == "manual"
    with pytest.raises(UnsupportedOperation):
        provider.cancel_job("x")


def test_manual_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _job(tmp_path)
    manifest = tmp_path / "job.yaml"
    manifest.write_text("{}")

    colab = ColabManualAdapter()
    assert colab.health_check().healthy
    assert any("manual notebook" in warning for warning in colab.validate_job(job))
    with pytest.raises(UnsupportedOperation):
        colab.submit(job, manifest, tmp_path)
    with pytest.raises(UnsupportedOperation):
        colab.submit_job(job, manifest, tmp_path)
    assert colab.get_job_status("x").state == "manual"
    assert "manual" in colab.status("x")
    with pytest.raises(UnsupportedOperation):
        colab.cancel_job("x")
    with pytest.raises(UnsupportedOperation):
        colab.collect("x", tmp_path)
    notebook = colab.prepare_job(job, manifest, tmp_path / "colab")
    assert notebook.suffix == ".ipynb"

    for cls in (LightningAdapter, PaperspaceAdapter):
        provider = cls()
        assert provider.capabilities().execution_mode is ExecutionMode.MANUAL
        assert provider.health_check().healthy
        assert provider.validate_job(job)
        staging = tmp_path / cls.__name__
        assert provider.prepare_job(job, manifest, staging).is_dir()
        assert (staging / "HANDOFF.md").is_file()
        with pytest.raises(UnsupportedOperation):
            provider.submit(job, manifest, tmp_path)
        with pytest.raises(UnsupportedOperation):
            provider.submit_job(job, manifest, tmp_path)
        assert provider.get_job_status("x").state == "manual"
        with pytest.raises(UnsupportedOperation):
            provider.cancel_job("x")


def test_provider_registry() -> None:
    providers = all_providers()
    assert set(providers) == {
        "local",
        "kaggle",
        "colab",
        "huggingface",
        "github-actions",
        "lightning",
        "paperspace",
    }
    assert get_provider("local").info.name == "local"
    with pytest.raises(SchedulerError):
        get_provider("missing")
    capabilities = provider_capabilities()
    assert all(isinstance(caps, Capabilities) for caps in capabilities.values())


def test_worker_executor(tmp_path: Path) -> None:
    result = execute(
        [sys.executable, "-c", "print('ok')"],
        working_dir=tmp_path,
        log_path=tmp_path / "logs" / "run.log",
    )
    assert result.succeeded
    assert result.log_path and result.log_path.is_file()
    failed = execute([sys.executable, "-c", "raise SystemExit(2)"], working_dir=tmp_path)
    assert not failed.succeeded
    assert failed.exit_code == 2
    ticks: list[int] = []
    execute(
        [sys.executable, "-c", "import time; time.sleep(0.2)"],
        working_dir=tmp_path,
        tick=lambda: ticks.append(1),
        tick_interval=0.01,
    )
    assert ticks
    timeout = execute(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        working_dir=tmp_path,
        timeout_seconds=1,
    )
    assert timeout.timed_out and timeout.exit_code == 124
    with pytest.raises(ValueError):
        execute([], working_dir=tmp_path)
    with pytest.raises(ValueError):
        execute([sys.executable], working_dir=tmp_path, timeout_seconds=0)


def test_workers_hardware_helpers(tmp_path: Path) -> None:
    hardware = {
        "cuda_available": True,
        "gpu_memory_mb": 8192,
        "gpu_vendor": "NVIDIA",
        "gpu_name": "T4",
        "gpu_architecture": "7.5",
        "cpu_count": 4,
        "memory_gb": 16,
        "cpu_model": "cpu",
        "machine": "x86_64",
        "os": "Linux",
        "accelerators": [{"name": "T4"}],
    }
    assert cpu_summary(hardware=hardware)["logical_count"] == 4
    assert cpu_satisfies(2, 8, hardware=hardware)
    assert not cpu_satisfies(8, 8, hardware=hardware)
    assert not cpu_satisfies(2, 32, hardware=hardware)
    summary = gpu_summary() if False else gpu_summary(include_torch=False)
    assert "available" in summary
    assert validate_gpu_requirements(_job(tmp_path), hardware=hardware) == []
    assert validate_gpu_requirements(_job(tmp_path, accelerator="none"), hardware=hardware) == []
    assert validate_gpu_requirements(_job(tmp_path), hardware={"cuda_available": False})
    assert validate_gpu_requirements(
        _job(tmp_path).model_copy(
            update={
                "resources": _job(tmp_path).resources.model_copy(update={"minimum_vram_gb": 16})
            }
        ),
        hardware=hardware,
    )
    assert mixed_precision_supported(hardware)
    assert not mixed_precision_supported({"cuda_available": False})
    assert mixed_precision_supported({"cuda_available": True, "gpu_architecture": "unknown"})
    assert not mixed_precision_supported({"cuda_available": True, "gpu_architecture": "6.1"})

    snapshot = detect_runtime(include_torch=False, include_toolchains=False)
    assert snapshot.as_dict()["hardware"]
    assert snapshot.cuda_available is False


def test_heartbeat(tmp_path: Path) -> None:
    path = tmp_path / "heartbeat.json"
    assert read_heartbeat(path) is None
    assert heartbeat_age_seconds(path) is None
    with pytest.raises(ValueError):
        Heartbeat(path, interval_seconds=0)
    heartbeat = Heartbeat(path, interval_seconds=0.05).start(pid="x")
    heartbeat.beat()
    heartbeat.stop()
    payload = read_heartbeat(path)
    assert payload is not None and payload["pid"] == "x"
    assert heartbeat_age_seconds(path) is not None
    beat = make_beater(path, interval_seconds=0.05)
    beat()
    assert read_heartbeat(path) is not None
    path.write_text("not json")
    assert read_heartbeat(path) is None
    with Heartbeat(path, interval_seconds=0.05):
        pass


def test_observability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = Metrics()
    metrics.increment("runs", 2)
    metrics.gauge("gpu", 1)
    metrics.observe("duration", 0.5)
    with metrics.timer("block"):
        pass
    snapshot = metrics.snapshot()
    assert snapshot["counters"]["runs"] == 2
    assert snapshot["gauges"]["gpu"] == 1
    assert snapshot["timers"]["duration"]["count"] == 1

    class Good(BaseProvider):
        info = ProviderInfo("good", "local", True, False, "good")

        def health_check(self):
            from gpu_fabric.core.capabilities import ProviderHealth

            return ProviderHealth(name="good", healthy=True)

    class Bad(BaseProvider):
        info = ProviderInfo("bad", "local", True, False, "bad")

        def health_check(self):
            raise RuntimeError("boom")

    checks = check_providers({"good": Good(), "bad": Bad()})
    assert len(checks) == 2
    assert checks[0].healthy
    assert not checks[1].healthy
    report = build_health_report({"good": Good()})
    assert report.healthy
    assert report.as_dict()["checks"]
    assert not build_health_report({"bad": Bad()}).healthy

    from gpu_fabric.config import Settings

    settings = Settings(state_dir=tmp_path / "state", database=tmp_path / "state" / "db.sqlite3")
    doctor = run_doctor(settings, include_toolchains=False)
    assert doctor["healthy"]
    assert doctor["storage"]["writable"]
    assert doctor["registry"]["ok"]
    settings.state_dir = tmp_path / "afile"
    settings.state_dir.write_text("x")
    broken = run_doctor(settings, include_toolchains=False)
    assert not broken["healthy"]
    assert broken["problems"]


def test_worker_execution_result() -> None:
    result = ExecutionResult(command=("true",), exit_code=0, duration_seconds=0.1, timed_out=False)
    assert result.succeeded
    assert not ExecutionResult(
        command=("x",), exit_code=1, duration_seconds=0.1, timed_out=False
    ).succeeded
