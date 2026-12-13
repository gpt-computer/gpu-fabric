from __future__ import annotations

import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

from gpu_fabric.worker import kaggle_worker


def _spec(**overrides: object) -> dict:
    spec: dict = {
        "id": "worker-test",
        "command": [sys.executable, "-c", "print('ok')"],
        "execution": {"timeout_minutes": 1, "checkpoint_interval_minutes": 0, "retries": 0},
        "runtime": {"pip_dependencies": []},
        "resources": {"accelerator": "none"},
        "artifact_store": {"backend": "local", "required": False},
    }
    spec.update(overrides)
    return spec


def test_get_secret_prefers_kaggle_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("kaggle_secrets")

    class Client:
        def get_secret(self, name: str) -> str:
            return f"secret-{name}"

    module.UserSecretsClient = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", module)
    assert kaggle_worker.get_secret("HF_TOKEN") == "secret-HF_TOKEN"

    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)
    monkeypatch.setenv("HF_TOKEN", "env-token")
    assert kaggle_worker.get_secret("HF_TOKEN") == "env-token"
    monkeypatch.delenv("HF_TOKEN")
    assert kaggle_worker.get_secret("HF_TOKEN") is None


def test_safe_extract_accepts_safe_members(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("source/train.py", "print('ok')\n")
        archive.writestr("source/data/input.txt", "data")
    destination = tmp_path / "extract"
    kaggle_worker.safe_extract(bundle, destination)
    assert (destination / "source" / "train.py").read_text() == "print('ok')\n"
    assert (destination / "source" / "data" / "input.txt").read_text() == "data"


def test_restore_and_publish_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "checkpoint.txt").write_text("new")
    monkeypatch.setattr(kaggle_worker, "OUTPUTS", outputs)
    monkeypatch.setenv("HF_TOKEN", "token")

    uploaded: dict = {}

    class Api:
        def __init__(self, token: str) -> None:
            self.token = token

        def create_repo(self, **kwargs: object) -> None:
            uploaded["repo"] = kwargs

        def list_repo_files(self, **kwargs: object) -> list[str]:
            return ["worker-test/checkpoint.txt"]

        def upload_folder(self, **kwargs: object) -> None:
            uploaded["folder"] = kwargs

    remote = tmp_path / "remote"
    (remote / "worker-test").mkdir(parents=True)
    (remote / "worker-test" / "checkpoint.txt").write_text("old")

    def snapshot_download(**kwargs: object) -> str:
        uploaded["snapshot"] = kwargs
        return str(remote)

    module = types.ModuleType("huggingface_hub")
    module.HfApi = Api  # type: ignore[attr-defined]
    module.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)

    spec = _spec(
        artifact_store={
            "backend": "huggingface",
            "repo_id": "user/repo",
            "repo_type": "dataset",
            "checkpoint_key": "worker-test",
            "token_secret_name": "HF_TOKEN",
            "required": True,
        }
    )
    kaggle_worker.restore_checkpoint(spec)
    assert (outputs / "checkpoint.txt").read_text() == "old"
    kaggle_worker.publish_checkpoint(spec)
    assert uploaded["folder"]["path_in_repo"] == "worker-test"
    assert uploaded["snapshot"]["allow_patterns"] == ["worker-test/**"]

    no_snapshot = types.ModuleType("huggingface_hub")
    no_snapshot.HfApi = Api  # type: ignore[attr-defined]

    class NoFiles(Api):
        def list_repo_files(self, **kwargs: object) -> list[str]:
            return []

    no_snapshot.HfApi = NoFiles  # type: ignore[attr-defined]
    no_snapshot.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", no_snapshot)
    kaggle_worker.restore_checkpoint(spec)


def test_checkpoint_requires_token_when_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    spec = _spec(
        artifact_store={
            "backend": "huggingface",
            "repo_id": "user/repo",
            "required": True,
        }
    )
    with pytest.raises(RuntimeError):
        kaggle_worker.restore_checkpoint(spec)
    with pytest.raises(RuntimeError):
        kaggle_worker.publish_checkpoint(spec)


def test_run_with_retries_timeout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(kaggle_worker, "OUTPUTS", tmp_path)

    class Hanging:
        returncode = None

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.returncode = 124

        def wait(self, timeout: int | None = None) -> int:
            return 124

    monkeypatch.setattr(kaggle_worker.subprocess, "Popen", lambda *a, **k: Hanging())
    spec = _spec(execution={"timeout_minutes": 0, "checkpoint_interval_minutes": 0, "retries": 0})
    assert kaggle_worker.run_with_retries(spec, ["true"], tmp_path) == 124
    assert "timed_out=True" in (tmp_path / "attempts.txt").read_text()


def test_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outputs = tmp_path / "outputs"
    (root / "job.json").write_text(json.dumps(_spec()))
    with zipfile.ZipFile(root / "source.zip", "w") as archive:
        archive.writestr("source/train.py", "print('ok')\n")
    monkeypatch.setattr(kaggle_worker, "ROOT", root)
    monkeypatch.setattr(kaggle_worker, "WORKING", tmp_path / "working")
    monkeypatch.setattr(kaggle_worker, "OUTPUTS", outputs)
    monkeypatch.setattr(kaggle_worker, "CHECKPOINTS", outputs / "checkpoints")
    monkeypatch.setattr(kaggle_worker.shutil, "which", lambda name: None)

    assert kaggle_worker.main() == 0
    assert (outputs / "exit-code.txt").read_text() == "0"
    assert (outputs / "environment.json").is_file()
    manifest = json.loads((outputs / "artifact-manifest.json").read_text())
    paths = {entry["path"] for entry in manifest["files"]}
    assert "exit-code.txt" in paths
    assert "artifact-manifest.json" not in paths
