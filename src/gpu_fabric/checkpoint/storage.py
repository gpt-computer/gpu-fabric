"""Checkpoint storage backends."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

from gpu_fabric.exceptions import CheckpointError


class CheckpointStorage(Protocol):
    def put(self, source: Path, key: str) -> Path: ...
    def get(self, key: str, destination: Path) -> Path: ...
    def delete(self, key: str) -> None: ...


class LocalCheckpointStorage:
    """Durable local filesystem storage."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, source: Path, key: str) -> Path:
        target = self.root / key
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target)
        return target

    def get(self, key: str, destination: Path) -> Path:
        source = self.root / key
        if not source.is_dir():
            raise CheckpointError(f"Checkpoint not found: {key}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
        return destination

    def delete(self, key: str) -> None:
        target = self.root / key
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


class HuggingFaceCheckpointStorage:
    """Optional Hugging Face Hub storage.

    Requires ``huggingface_hub`` and an explicit token plus repository id. Storage,
    bandwidth, and retention are governed by Hugging Face terms.
    """

    def __init__(
        self, repo_id: str, *, token: str, repo_type: str = "dataset", revision: str | None = None
    ) -> None:
        if not repo_id:
            raise CheckpointError("Hugging Face checkpoint storage requires repo_id")
        if not token:
            raise CheckpointError("Hugging Face checkpoint storage requires a token")
        self.repo_id = repo_id
        self.token = token
        self.repo_type = repo_type
        self.revision = revision

    def _api(self):  # type: ignore[no-untyped-def]
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise CheckpointError(
                "huggingface_hub is not installed; pip install 'gpu-fabric[huggingface]'"
            ) from exc
        return HfApi(token=self.token)

    def put(self, source: Path, key: str) -> Path:
        api = self._api()
        api.create_repo(repo_id=self.repo_id, repo_type=self.repo_type, private=True, exist_ok=True)
        api.upload_folder(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            folder_path=str(source),
            path_in_repo=key,
            commit_message=f"gpu-fabric checkpoint {key}",
        )
        return source

    def get(self, key: str, destination: Path) -> Path:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise CheckpointError(
                "huggingface_hub is not installed; pip install 'gpu-fabric[huggingface]'"
            ) from exc
        destination.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            revision=self.revision,
            token=self.token,
            allow_patterns=[f"{key}/**"],
            local_dir=str(destination),
        )
        return destination / key

    def delete(self, key: str) -> None:
        api = self._api()
        api.delete_folder(repo_id=self.repo_id, repo_type=self.repo_type, path_in_repo=key)
