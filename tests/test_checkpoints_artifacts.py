from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_fabric.artifacts import (
    ArtifactManager,
    ArtifactManifest,
    build_artifact_manifest,
    collect_artifacts,
    verify_directory,
)
from gpu_fabric.checkpoint import (
    CheckpointManager,
    CheckpointManifest,
    HuggingFaceCheckpointStorage,
    LocalCheckpointStorage,
    plan_recovery,
    restore_for_retry,
)
from gpu_fabric.exceptions import ArtifactError, CheckpointError
from gpu_fabric.models import JobSpec
from gpu_fabric.providers.base import BaseProvider
from gpu_fabric.utils.filesystem import atomic_write_text


def _job() -> JobSpec:
    return JobSpec.model_validate(
        {
            "schema_version": "1.0",
            "id": "job",
            "name": "Checkpoint job",
            "kind": "gpu-training",
            "command": ["python", "train.py"],
            "execution": {"timeout_minutes": 10},
        }
    )


def test_checkpoint_lifecycle(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / "checkpoints", retention=2)
    source = tmp_path / "weights"
    source.mkdir()
    (source / "model.bin").write_bytes(b"weights")
    (source / "nested").mkdir()
    (source / "nested" / "state.json").write_text("{}")

    first = manager.create("job", "attempt-1", source, framework_version="torch")
    assert first.generation == 1
    assert first.total_bytes > 0
    assert manager.list("job")[0].generation == 1
    assert manager.verify("job") == []
    latest = manager.latest("job")
    assert latest is not None and latest[0].generation == 1

    destination = tmp_path / "restored"
    manager.restore("job", destination)
    assert (destination / "model.bin").read_bytes() == b"weights"
    manager.restore("job", destination, generation=1)
    assert (destination / "nested" / "state.json").is_file()

    bundle = manager.bundle("job", tmp_path / "bundle.zip")
    assert bundle.is_file()
    assert manager.bundle("job", tmp_path / "bundle2.zip", generation=1).is_file()

    second = manager.create("job", "attempt-2", source)
    assert second.generation == 2
    third = manager.create("job", "attempt-3", source)
    assert third.generation == 3
    assert [item.generation for item in manager.list("job")] == [2, 3]

    single = tmp_path / "single.bin"
    single.write_bytes(b"single")
    manager.create("single", "attempt", single)
    assert (tmp_path / "checkpoints" / "single").is_dir()


def test_checkpoint_errors_and_recovery(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        CheckpointManager(tmp_path / "bad", retention=0)
    manager = CheckpointManager(tmp_path / "checkpoints")
    with pytest.raises(CheckpointError):
        manager.create("job", "attempt", tmp_path / "missing")
    with pytest.raises(CheckpointError):
        manager.verify("missing")
    with pytest.raises(CheckpointError):
        manager.restore("missing", tmp_path / "restore")
    with pytest.raises(CheckpointError):
        manager.bundle("missing", tmp_path / "bundle.zip")
    with pytest.raises(CheckpointError):
        manager.restore("job", tmp_path / "restore", generation=99)

    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_text("data")
    manager.create("job", "attempt", source)
    with pytest.raises(CheckpointError):
        manager.restore("job", tmp_path / "restore", generation=99)

    job = _job()
    plan = plan_recovery(manager, job)
    assert plan.available
    assert plan.verified
    assert plan.as_dict()["generation"] == 1
    restored = restore_for_retry(manager, job, tmp_path / "retry")
    assert restored is not None
    assert (tmp_path / "retry" / "data").is_file()

    empty = CheckpointManager(tmp_path / "empty")
    assert not plan_recovery(empty, job).available
    assert restore_for_retry(empty, job, tmp_path / "nothing") is None

    assert manager.prune("missing") == []
    assert manager.latest("missing") is None

    # Corrupt a checkpoint and confirm verification and automatic restore reject it.
    manifest, checkpoint_dir = manager.latest("job")  # type: ignore[misc]
    (checkpoint_dir / "data" / "data").write_text("tampered")
    assert manager.verify("job")
    assert manager.latest("job") is None
    with pytest.raises(CheckpointError):
        manager.restore("job", tmp_path / "corrupt")
    assert not plan_recovery(manager, job).available


def test_checkpoint_quota(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path / "checkpoints", quota_bytes=5)
    source = tmp_path / "source"
    source.mkdir()
    (source / "data").write_text("0123456789")
    with pytest.raises(CheckpointError):
        manager.create("job", "attempt", source)
    assert not (tmp_path / "checkpoints" / "job").exists()


def test_local_checkpoint_storage(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_text("x")
    storage = LocalCheckpointStorage(tmp_path / "storage")
    target = storage.put(source, "job/0001")
    assert (target / "file").is_file()
    destination = tmp_path / "destination"
    storage.get("job/0001", destination)
    assert (destination / "file").is_file()
    with pytest.raises(CheckpointError):
        storage.get("missing", tmp_path / "none")
    storage.delete("job/0001")
    assert not target.exists()
    storage.delete("job/0001")
    marker = tmp_path / "marker"
    marker.write_text("x")
    storage.root = tmp_path
    storage.delete("marker")
    assert not marker.exists()


def test_checkpoint_manifest_helpers(tmp_path: Path) -> None:
    storage = HuggingFaceCheckpointStorage("owner/repo", token="token")
    assert storage.repo_id == "owner/repo"
    with pytest.raises(CheckpointError):
        HuggingFaceCheckpointStorage("", token="x")
    with pytest.raises(CheckpointError):
        HuggingFaceCheckpointStorage("owner/repo", token="")
    manifest = CheckpointManifest(
        job_id="job",
        attempt_id="attempt",
        generation=1,
        timestamp="now",
        files=[],
    )
    path = tmp_path / "manifest.json"
    manifest.write(path)
    loaded = CheckpointManifest.read(path)
    assert loaded.job_id == "job"
    assert loaded.verify_files(tmp_path) == []


class _FakeProvider(BaseProvider):
    def __init__(self, files: dict[str, str] | None = None, create: bool = True) -> None:
        self.files = files or {"result.txt": "result"}
        self.create = create

    def collect_artifacts(self, external_id: str, destination: Path) -> Path:
        if self.create:
            destination.mkdir(parents=True, exist_ok=True)
            for name, content in self.files.items():
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        return destination


def test_artifacts_integrity_and_manager(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "a.txt").write_text("hello")
    (root / "nested").mkdir()
    (root / "nested" / "b.bin").write_bytes(b"123")
    manifest = build_artifact_manifest(root)
    assert len(manifest.files) == 2
    assert manifest.total_bytes == 8
    manifest.write(root / "artifact-manifest.json")
    assert verify_directory(root) == []
    extra = root / "extra.txt"
    extra.write_text("x")
    assert manifest.verify(root, extra_files_ok=False)
    extra.unlink()

    (root / "a.txt").write_text("HELLO")
    assert manifest.verify(root)
    (root / "a.txt").write_text("hello")
    (root / "nested" / "b.bin").unlink()
    assert manifest.verify(root)

    manager = ArtifactManager(tmp_path / "managed")
    source = tmp_path / "source"
    source.mkdir()
    (source / "file.txt").write_text("data")
    registered = manager.register("run-1", source)
    assert registered.files
    assert manager.manifest("run-1") is not None
    assert manager.list("run-1")[0]["path"] == "file.txt"
    assert manager.verify("run-1") == []
    assert manager.list("missing") == []
    assert manager.manifest("missing") is None
    with pytest.raises(ArtifactError):
        manager.verify("missing")
    with pytest.raises(ArtifactError):
        manager.register("run", tmp_path / "missing")

    limited = ArtifactManager(tmp_path / "limited", max_bytes=1)
    with pytest.raises(ArtifactError):
        limited.register("run", source)

    pulled = manager.pull(_FakeProvider(), "external", "run-2")
    assert pulled.files
    assert (manager.location("run-2") / "result.txt").is_file()
    with pytest.raises(ArtifactError):
        manager.pull(_FakeProvider(create=False), "external", "run-3")
    with pytest.raises(ArtifactError):
        collect_artifacts(
            _FakeProvider(files={"big": "x" * 10}), "ext", tmp_path / "too-big", max_bytes=1
        )

    invalid = tmp_path / "invalid.json"
    atomic_write_text(invalid, "not json")
    with pytest.raises(ArtifactError):
        ArtifactManifest.read(invalid)
    with pytest.raises(ArtifactError):
        build_artifact_manifest(tmp_path / "missing")
    assert (json.loads((root / "artifact-manifest.json").read_text()))["schema_version"] == "1.0"
