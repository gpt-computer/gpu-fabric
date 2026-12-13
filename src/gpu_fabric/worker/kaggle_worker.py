#!/usr/bin/env python3
"""Standalone Kaggle kernel entry point; intentionally uses only stdlib by default."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
WORKING = Path("/kaggle/working")
OUTPUTS = WORKING / "gpu-fabric-outputs"
CHECKPOINTS = OUTPUTS / "checkpoints"


def safe_extract(path: Path, destination: Path) -> None:
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            mode = (member.external_attr >> 16) & 0o170000
            if member_path.is_absolute() or ".." in member_path.parts or stat.S_ISLNK(mode):
                raise RuntimeError(f"Unsafe bundle entry: {member.filename}")
            target = (destination / Path(*member_path.parts)).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"Bundle entry escapes destination: {member.filename}")
        archive.extractall(destination)


def get_secret(name: str) -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def restore_checkpoint(spec: dict) -> None:
    """Restore the latest job-scoped Hub snapshot before starting the command."""
    store = spec.get("artifact_store", {})
    if store.get("backend") != "huggingface":
        return
    token = get_secret(store.get("token_secret_name", "HF_TOKEN"))
    if not token:
        message = "HF checkpoint restore skipped: Kaggle Secret token is not configured"
        print(message)
        if store.get("required"):
            raise RuntimeError(message)
        return
    try:
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)
            from huggingface_hub import HfApi, snapshot_download
        repo_id = store["repo_id"]
        repo_type = store.get("repo_type", "dataset")
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        remote_files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type)
        checkpoint_key = store.get("checkpoint_key") or spec["id"]
        prefix = f"{checkpoint_key}/"
        if not any(name.startswith(prefix) for name in remote_files):
            print(f"No previous checkpoint snapshot found for {checkpoint_key}")
            return
        cache_dir = WORKING / "gpu-fabric-restore"
        restored = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                revision=store.get("revision") or "main",
                token=token,
                allow_patterns=[f"{checkpoint_key}/**"],
                local_dir=str(cache_dir),
            )
        )
        previous = restored / checkpoint_key
        if previous.is_dir():
            shutil.copytree(previous, OUTPUTS, dirs_exist_ok=True)
            print(f"Restored previous checkpoint snapshot for {checkpoint_key}")
        else:
            print(f"No previous checkpoint snapshot found for {checkpoint_key}")
    except Exception as exc:
        if store.get("required"):
            raise
        print(f"WARNING: optional checkpoint restore failed: {exc}")


def publish_checkpoint(spec: dict) -> None:
    store = spec.get("artifact_store", {})
    if store.get("backend") != "huggingface":
        return
    token = get_secret(store.get("token_secret_name", "HF_TOKEN"))
    if not token:
        message = "HF checkpoint publishing skipped: Kaggle Secret token is not configured"
        print(message)
        if store.get("required"):
            raise RuntimeError(message)
        return
    try:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)
            from huggingface_hub import HfApi
        api = HfApi(token=token)
        repo_id = store["repo_id"]
        repo_type = store.get("repo_type", "dataset")
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(OUTPUTS),
            path_in_repo=store.get("checkpoint_key") or spec["id"],
            commit_message=f"gpu-fabric checkpoint {store.get('checkpoint_key') or spec['id']}",
        )
        print(
            f"Published resumable outputs to {repo_type}:{repo_id}/{store.get('checkpoint_key') or spec['id']}"
        )
    except Exception as exc:
        if store.get("required"):
            raise
        print(f"WARNING: optional checkpoint publishing failed: {exc}")


def run_with_retries(spec: dict, command: list[str], source_dir: Path) -> int:
    """Run a workload with bounded restarts and checkpoint restoration."""
    timeout_seconds = spec["execution"]["timeout_minutes"] * 60
    checkpoint_interval = spec["execution"].get("checkpoint_interval_minutes", 0) * 60
    retries = int(spec["execution"].get("retries", 0))
    code = 1
    for attempt in range(retries + 1):
        if attempt:
            print(f"Retrying workload ({attempt}/{retries}); restoring latest checkpoint first")
            restore_checkpoint(spec)
        started = time.monotonic()
        next_checkpoint = started + checkpoint_interval if checkpoint_interval else None
        process = subprocess.Popen(command, cwd=source_dir, env=os.environ.copy())
        timed_out = False
        while process.poll() is None:
            now = time.monotonic()
            if now - started > timeout_seconds:
                timed_out = True
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                break
            if next_checkpoint is not None and now >= next_checkpoint:
                try:
                    publish_checkpoint(spec)
                except Exception as exc:
                    if spec.get("artifact_store", {}).get("required"):
                        process.terminate()
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise
                    print(f"WARNING: periodic checkpoint publish failed: {exc}")
                next_checkpoint = time.monotonic() + checkpoint_interval
            time.sleep(5)
        code = 124 if timed_out else int(process.returncode or 0)
        with (OUTPUTS / "attempts.txt").open("a", encoding="utf-8") as attempts_file:
            attempts_file.write(f"attempt={attempt + 1} exit_code={code} timed_out={timed_out}\n")
        if code == 0:
            break
        if attempt < retries:
            try:
                publish_checkpoint(spec)
            except Exception:
                if spec.get("artifact_store", {}).get("required"):
                    raise
                print("WARNING: failed to publish checkpoint before retry")
    return code


def main() -> int:
    spec_path = ROOT / "job.json"
    source_zip = ROOT / "source.zip"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    restore_checkpoint(spec)
    source_root = WORKING / "gpu-fabric-source"
    safe_extract(source_zip, source_root)
    source_dir = source_root / "source"
    os.environ["GPU_FABRIC_OUTPUT_DIR"] = str(OUTPUTS)
    os.environ["GPU_FABRIC_JOB_ID"] = spec["id"]
    (OUTPUTS / "job.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    for requirement in spec["runtime"].get("pip_dependencies", []):
        subprocess.run([sys.executable, "-m", "pip", "install", requirement], check=True)
    environment = {
        "python": sys.version,
        "platform": sys.platform,
        "job_id": spec["id"],
        "started_at_epoch": time.time(),
    }
    try:
        import torch

        environment["torch"] = getattr(torch, "__version__", "unknown")
        environment["torch_cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
        environment["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            environment["gpu_name"] = torch.cuda.get_device_name(0)
            environment["gpu_memory_bytes"] = properties.total_memory
    except ImportError:
        environment["torch"] = None
        environment["torch_cuda"] = None
        environment["cuda_available"] = False
    if shutil.which("nvidia-smi"):
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            environment["nvidia_driver"] = (
                probe.stdout.strip().splitlines()[0] if probe.stdout.strip() else None
            )
    requirements = spec.get("resources", {})
    if requirements.get("accelerator") == "nvidia":
        if not environment["cuda_available"]:
            raise RuntimeError(
                "This job requires an NVIDIA CUDA GPU, but the selected runtime has none"
            )
        minimum_vram = requirements.get("minimum_vram_gb")
        if minimum_vram and environment.get("gpu_memory_bytes", 0) < minimum_vram * 1024**3:
            raise RuntimeError(f"GPU VRAM is below the required {minimum_vram} GiB")
    (OUTPUTS / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    command = spec["command"]
    print("gpu-fabric executing command:", command)
    code = run_with_retries(spec, command, source_dir)
    (OUTPUTS / "exit-code.txt").write_text(str(code), encoding="utf-8")
    manifest = []
    for path in sorted(OUTPUTS.rglob("*")):
        if path.is_file() and path.name != "artifact-manifest.json":
            file_digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    file_digest.update(chunk)
            manifest.append(
                {
                    "path": str(path.relative_to(OUTPUTS)),
                    "size": path.stat().st_size,
                    "sha256": file_digest.hexdigest(),
                }
            )
    (OUTPUTS / "artifact-manifest.json").write_text(
        json.dumps({"files": manifest}, indent=2), encoding="utf-8"
    )
    publish_checkpoint(spec)
    print(f"gpu-fabric completed with exit code {code}; outputs={OUTPUTS}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
