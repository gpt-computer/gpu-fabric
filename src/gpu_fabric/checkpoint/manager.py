"""Checkpoint creation, verification, retention, and restore."""

from __future__ import annotations

import builtins
import shutil
import sys
from pathlib import Path

from gpu_fabric.checkpoint.manifest import CheckpointManifest, build_manifest
from gpu_fabric.checkpoint.storage import CheckpointStorage, LocalCheckpointStorage
from gpu_fabric.constants import DEFAULT_CHECKPOINT_RETENTION
from gpu_fabric.exceptions import CheckpointError
from gpu_fabric.registry import utc_now


class CheckpointManager:
    def __init__(
        self,
        root: Path,
        *,
        storage: CheckpointStorage | None = None,
        retention: int = DEFAULT_CHECKPOINT_RETENTION,
        quota_bytes: int | None = None,
    ) -> None:
        if retention < 1:
            raise ValueError("retention must be >= 1")
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.storage = storage or LocalCheckpointStorage(self.root / "store")
        self.retention = retention
        self.quota_bytes = quota_bytes

    # -- creation --------------------------------------------------------------
    def _generations(self, job_id: str) -> builtins.list[int]:
        job_dir = self.root / job_id
        if not job_dir.is_dir():
            return []
        generations: builtins.list[int] = []
        for child in job_dir.iterdir():
            if child.is_dir():
                prefix = child.name.split("-", 1)[0]
                if prefix.isdigit():
                    generations.append(int(prefix))
        return sorted(generations)

    def create(
        self,
        job_id: str,
        attempt_id: str,
        source: Path,
        *,
        framework_version: str | None = None,
        source_revision: str | None = None,
        dataset_revision: str | None = None,
        model_configuration: dict | None = None,
        training_configuration: dict | None = None,
        hardware: dict | None = None,
        generation: int | None = None,
    ) -> CheckpointManifest:
        source = source.expanduser().resolve()
        if not source.exists():
            raise CheckpointError(f"Checkpoint source does not exist: {source}")
        if generation is None:
            existing = self._generations(job_id)
            generation = (existing[-1] + 1) if existing else 1
        checkpoint_dir = self.root / job_id / f"{generation:04d}-{attempt_id}"
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        data_dir = checkpoint_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        self._copy_source(source, data_dir)
        manifest = build_manifest(
            job_id=job_id,
            attempt_id=attempt_id,
            generation=generation,
            timestamp=utc_now(),
            data_root=data_dir,
            framework_version=framework_version,
            python_version=sys.version.split()[0],
            source_revision=source_revision,
            dataset_revision=dataset_revision,
            model_configuration=model_configuration,
            training_configuration=training_configuration,
            hardware=hardware,
        )
        if (
            self.quota_bytes is not None
            and self._total_bytes() + manifest.total_bytes > self.quota_bytes
        ):
            shutil.rmtree(checkpoint_dir, ignore_errors=True)
            job_dir = checkpoint_dir.parent
            if job_dir.is_dir() and not any(job_dir.iterdir()):
                job_dir.rmdir()
            raise CheckpointError(
                f"Checkpoint quota exceeded ({manifest.total_bytes} bytes would exceed "
                f"{self.quota_bytes})"
            )
        manifest.write(checkpoint_dir / "manifest.json")
        self.storage.put(checkpoint_dir, f"{job_id}/{generation:04d}")
        self.prune(job_id)
        return manifest

    def _copy_source(self, source: Path, data_dir: Path) -> None:
        if source.is_file():
            shutil.copy2(source, data_dir / source.name)
            return
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(source)
            target = data_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    # -- reads -----------------------------------------------------------------
    def list(self, job_id: str) -> builtins.list[CheckpointManifest]:
        manifests: builtins.list[CheckpointManifest] = []
        for generation in self._generations(job_id):
            checkpoint_dir = self._checkpoint_dir(job_id, generation)
            if checkpoint_dir is None:
                continue
            manifest_path = checkpoint_dir / "manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                manifests.append(CheckpointManifest.read(manifest_path))
            except (ValueError, OSError):
                continue
        return manifests

    def verify(self, job_id: str, generation: int | None = None) -> builtins.list[str]:
        checkpoint_dir = self._checkpoint_dir(job_id, generation)
        if checkpoint_dir is None:
            raise CheckpointError(f"No checkpoint found for {job_id}")
        manifest_path = checkpoint_dir / "manifest.json"
        if not manifest_path.is_file():
            raise CheckpointError(f"Missing manifest: {manifest_path}")
        manifest = CheckpointManifest.read(manifest_path)
        return manifest.verify_files(checkpoint_dir / "data")

    def latest(self, job_id: str, *, verify: bool = True) -> tuple[CheckpointManifest, Path] | None:
        for manifest in sorted(self.list(job_id), key=lambda item: item.generation, reverse=True):
            checkpoint_dir = self._checkpoint_dir(job_id, manifest.generation)
            if checkpoint_dir is None:
                continue
            if verify and manifest.verify_files(checkpoint_dir / "data"):
                continue
            return manifest, checkpoint_dir
        return None

    def restore(self, job_id: str, destination: Path, generation: int | None = None) -> Path:
        if generation is None:
            latest = self.latest(job_id)
            if latest is None:
                raise CheckpointError(f"No valid checkpoint available for {job_id}")
            manifest = latest[0]
            checkpoint_dir = latest[1]
        else:
            found = self._checkpoint_dir(job_id, generation)
            if found is None:
                raise CheckpointError(f"No checkpoint generation {generation} for {job_id}")
            checkpoint_dir = found
            manifest_path = checkpoint_dir / "manifest.json"
            if not manifest_path.is_file():
                raise CheckpointError(f"Missing manifest: {manifest_path}")
            manifest = CheckpointManifest.read(manifest_path)
        errors = manifest.verify_files(checkpoint_dir / "data")
        if errors:
            raise CheckpointError(f"Checkpoint integrity check failed: {errors[:5]}")
        destination = destination.expanduser().resolve()
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)
        for path in sorted((checkpoint_dir / "data").rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(checkpoint_dir / "data")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        return destination

    def bundle(self, job_id: str, destination: Path, generation: int | None = None) -> Path:
        import zipfile

        checkpoint_dir = self._checkpoint_dir(job_id, generation)
        if checkpoint_dir is None:
            raise CheckpointError(f"No checkpoint found for {job_id}")
        destination = destination.expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(checkpoint_dir.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    archive.write(path, path.relative_to(checkpoint_dir).as_posix())
        return destination

    # -- maintenance -----------------------------------------------------------
    def prune(self, job_id: str) -> builtins.list[int]:
        generations = self._generations(job_id)
        removed: builtins.list[int] = []
        while len(generations) > self.retention:
            generation = generations.pop(0)
            checkpoint_dir = self._checkpoint_dir(job_id, generation)
            if checkpoint_dir is not None:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)
            removed.append(generation)
        return removed

    def _checkpoint_dir(self, job_id: str, generation: int | None) -> Path | None:
        job_dir = self.root / job_id
        if not job_dir.is_dir():
            return None
        if generation is None:
            generations = self._generations(job_id)
            if not generations:
                return None
            generation = generations[-1]
        for child in job_dir.iterdir():
            if child.is_dir() and child.name.startswith(f"{generation:04d}-"):
                return child
        return None

    def _total_bytes(self) -> int:
        total = 0
        for path in self.root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        return total
