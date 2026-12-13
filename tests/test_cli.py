from __future__ import annotations

import json
import sys
from pathlib import Path

from typer.testing import CliRunner

from gpu_fabric.artifacts import ArtifactManager
from gpu_fabric.checkpoint import CheckpointManager
from gpu_fabric.cli import app
from gpu_fabric.registry import RunRegistry

runner = CliRunner()


def _write_job(
    directory: Path, *, job_id: str = "cli-job", command: list[str] | None = None
) -> Path:
    source = directory / "source"
    source.mkdir(exist_ok=True)
    path = directory / f"{job_id}.yaml"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "id": job_id,
                "name": job_id,
                "kind": "gpu-training",
                "source_dir": str(source),
                "command": command or [sys.executable, "-c", "print('hello')"],
                "resources": {"accelerator": "none", "cpu_cores": 1, "memory_gb": 1},
                "execution": {"timeout_minutes": 5, "retries": 1},
                "policy": {"maximum_cost_usd": 0},
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_jobset(directory: Path) -> tuple[Path, list[Path]]:
    jobs = [_write_job(directory, job_id="set-one"), _write_job(directory, job_id="set-two")]
    path = directory / "jobset.yaml"
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "id": "cli-set",
                "name": "CLI set",
                "jobs": [job.name for job in jobs],
                "max_parallel_submissions": 2,
            }
        ),
        encoding="utf-8",
    )
    return path, jobs


def _invoke(state: Path, *args: str):
    return runner.invoke(app, ["--state-dir", str(state), *args])


def test_cli_top_level(tmp_path: Path) -> None:
    assert runner.invoke(app, ["version"]).exit_code == 0
    result = _invoke(tmp_path, "init")
    assert result.exit_code == 0
    assert (tmp_path / "registry.sqlite3").is_file()
    assert (tmp_path / "README.txt").is_file()
    assert _invoke(tmp_path, "--json", "init").exit_code == 0

    assert _invoke(tmp_path, "check-policy").exit_code == 0
    assert _invoke(tmp_path, "--json", "check-policy").exit_code == 0
    assert _invoke(tmp_path, "providers", "list").exit_code == 0
    assert _invoke(tmp_path, "--json", "providers", "list").exit_code == 0
    assert _invoke(tmp_path, "providers", "inspect", "local").exit_code == 0
    assert _invoke(tmp_path, "providers", "health").exit_code == 0
    assert _invoke(tmp_path, "--json", "providers", "health").exit_code == 0
    assert _invoke(tmp_path, "providers", "inspect", "missing").exit_code != 0
    assert _invoke(tmp_path, "hardware").exit_code == 0
    assert _invoke(tmp_path, "hardware", "bench").exit_code == 0
    assert _invoke(tmp_path, "hardware", "bogus").exit_code != 0
    assert _invoke(tmp_path, "doctor").exit_code == 0
    assert _invoke(tmp_path, "--json", "doctor").exit_code == 0
    assert _invoke(tmp_path, "resources", "report").exit_code == 0
    assert _invoke(tmp_path, "--json", "resources", "report").exit_code == 0


def test_cli_job_workflow(tmp_path: Path) -> None:
    state = tmp_path / "state"
    output = tmp_path / "created.yaml"
    result = _invoke(
        state,
        "job",
        "create",
        "--id",
        "created-job",
        "--command",
        f"{sys.executable} -c print(1)",
        "--output",
        str(output),
    )
    assert result.exit_code == 0
    assert output.is_file()
    assert (
        _invoke(
            state,
            "job",
            "create",
            "--id",
            "created-job",
            "--command",
            "true",
            "--output",
            str(output),
        ).exit_code
        != 0
    )
    assert (
        _invoke(
            state,
            "job",
            "create",
            "--id",
            "created-job",
            "--command",
            "true",
            "--output",
            str(output),
            "--force",
        ).exit_code
        == 0
    )

    manifest = _write_job(tmp_path)
    assert _invoke(state, "job", "validate", str(manifest)).exit_code == 0
    assert _invoke(state, "--json", "job", "validate", str(manifest)).exit_code == 0
    assert _invoke(state, "job", "plan", str(manifest)).exit_code == 0
    assert (
        _invoke(state, "--json", "job", "plan", str(manifest), "--provider", "local").exit_code == 0
    )
    assert _invoke(state, "job", "export-colab", str(manifest)).exit_code == 0
    assert _invoke(state, "job", "export-github-actions", str(manifest)).exit_code == 0

    assert _invoke(state, "job", "run", str(manifest), "--provider", "local").exit_code != 0
    result = _invoke(state, "job", "run", str(manifest), "--provider", "local", "--confirm-local")
    assert result.exit_code == 0
    assert _invoke(state, "job", "status", "cli-job-00000000").exit_code != 0

    records = RunRegistry(state / "registry.sqlite3").list()
    run_id = next(record["run_id"] for record in records if record["job_id"] == "cli-job")
    assert _invoke(state, "job", "status", run_id).exit_code == 0
    assert _invoke(state, "--json", "job", "status", run_id).exit_code == 0
    assert _invoke(state, "job", "list").exit_code == 0
    assert _invoke(state, "--json", "job", "list").exit_code == 0
    assert _invoke(state, "job", "logs", run_id).exit_code == 0
    assert _invoke(state, "--json", "job", "logs", run_id).exit_code == 0
    assert _invoke(state, "job", "logs", "missing").exit_code != 0
    assert _invoke(state, "job", "cancel", run_id).exit_code != 0

    queued = RunRegistry(state / "registry.sqlite3")
    queued.create("queued-run", "cli-job", "kaggle", {"schema_version": "1.0"}, status="queued")
    assert _invoke(state, "job", "cancel", "queued-run").exit_code == 0

    failing = _write_job(
        tmp_path, job_id="cli-failing", command=[sys.executable, "-c", "raise SystemExit(7)"]
    )
    result = _invoke(state, "job", "run", str(failing), "--provider", "local", "--confirm-local")
    assert result.exit_code == 7
    failed_records = RunRegistry(state / "registry.sqlite3").list()
    failed_id = failed_records[0]["run_id"]
    result = _invoke(
        state,
        "job",
        "retry",
        failed_id,
        "--manifest",
        str(failing),
        "--provider",
        "local",
        "--confirm-local",
    )
    assert result.exit_code == 7
    assert _invoke(state, "job", "retry", "missing", "--manifest", str(failing)).exit_code != 0

    assert _invoke(state, "job", "run", str(manifest), "--provider", "colab").exit_code != 0
    assert _invoke(state, "job", "run", str(manifest), "--provider", "lightning").exit_code != 0
    assert _invoke(state, "job", "validate", str(tmp_path / "missing.yaml")).exit_code != 0


def test_cli_jobset_and_checkpoints(tmp_path: Path) -> None:
    state = tmp_path / "state"
    jobset, _jobs = _write_jobset(tmp_path)
    assert _invoke(state, "jobset", "validate", str(jobset)).exit_code == 0
    assert _invoke(state, "jobset", "plan", str(jobset)).exit_code == 0
    assert _invoke(state, "--json", "jobset", "plan", str(jobset)).exit_code == 0
    assert _invoke(state, "jobset", "status", str(jobset)).exit_code == 0
    assert _invoke(state, "--json", "jobset", "status", str(jobset)).exit_code == 0
    result = _invoke(
        state,
        "jobset",
        "dispatch",
        str(jobset),
        "--provider",
        "local",
        "--confirm-local",
        "--max-parallel",
        "2",
    )
    assert result.exit_code == 0
    assert _invoke(state, "jobset", "status", str(jobset)).exit_code == 0
    assert _invoke(state, "jobset", "dispatch", str(jobset), "--provider", "colab").exit_code == 0
    assert _invoke(state, "jobset", "validate", str(tmp_path / "missing.yaml")).exit_code != 0

    manager = CheckpointManager(state / "checkpoints")
    source = tmp_path / "checkpoint-source"
    source.mkdir()
    (source / "weights.bin").write_bytes(b"weights")
    manager.create("ckpt", "attempt", source)
    assert _invoke(state, "checkpoint", "list").exit_code == 0
    assert _invoke(state, "--json", "checkpoint", "list", "ckpt").exit_code == 0
    assert _invoke(state, "checkpoint", "verify", "ckpt").exit_code == 0
    assert _invoke(state, "checkpoint", "verify", "missing").exit_code != 0
    assert (
        _invoke(state, "checkpoint", "restore", "ckpt", str(tmp_path / "restored")).exit_code == 0
    )
    assert (tmp_path / "restored" / "weights.bin").is_file()
    assert _invoke(state, "checkpoint", "restore", "missing", str(tmp_path / "no")).exit_code != 0


def test_cli_artifacts_and_builds(tmp_path: Path) -> None:
    state = tmp_path / "state"
    manager = ArtifactManager(state / "artifacts")
    source = tmp_path / "artifact-source"
    source.mkdir()
    (source / "result.txt").write_text("result")
    manager.register("run-artifacts", source)
    assert _invoke(state, "artifact", "list", "run-artifacts").exit_code == 0
    assert _invoke(state, "--json", "artifact", "list", "run-artifacts").exit_code == 0
    assert _invoke(state, "artifact", "verify", "run-artifacts").exit_code == 0
    assert _invoke(state, "artifact", "verify", "missing").exit_code != 0
    assert _invoke(state, "artifact", "pull", "missing").exit_code != 0

    assert _invoke(state, "build", "rust", "--dry-run").exit_code == 0
    assert (
        _invoke(
            state,
            "build",
            "rust",
            "--dry-run",
            "--command",
            "clippy",
            "--feature",
            "x",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--sccache",
            "--debug",
        ).exit_code
        == 0
    )
    assert _invoke(state, "build", "rust", "--dry-run", "--command", "bogus").exit_code != 0
    assert (
        _invoke(state, "build", "cpp", "--dry-run", "--test", "--sanitizer", "address").exit_code
        == 0
    )
    assert _invoke(state, "build", "llvm", "--dry-run").exit_code == 0
    assert _invoke(state, "build", "llvm", "--profile", "missing").exit_code != 0
    assert (
        _invoke(state, "build", "llvm", "--dry-run", "--profile", "full", "--jobs", "2").exit_code
        == 0
    )
