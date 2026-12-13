from __future__ import annotations

import json
import zipfile
from pathlib import Path

from gpu_fabric.models import JobSpec
from gpu_fabric.security import bundle_source


def _colab_notebook(job_id: str, expected_bundle: str) -> dict:
    code = r"""# gpu-fabric interactive Colab runner
# Run this notebook interactively in the Colab UI. It is not a background worker.
import json, os, pathlib, shutil, stat, subprocess, sys, zipfile
from google.colab import files

EXPECTED_BUNDLE = "__EXPECTED_BUNDLE__"
print("Upload the matching source bundle:", EXPECTED_BUNDLE)
uploaded = files.upload()
if EXPECTED_BUNDLE not in uploaded:
    raise RuntimeError(f"Upload {EXPECTED_BUNDLE} to continue")
bundle_path = pathlib.Path("/content") / EXPECTED_BUNDLE
root = pathlib.Path("/content/gpu-fabric-job")
root.mkdir(parents=True, exist_ok=True)

def checked_extract(path, destination):
    with zipfile.ZipFile(path) as archive:
        destination = pathlib.Path(destination).resolve()
        for member in archive.infolist():
            member_path = pathlib.PurePosixPath(member.filename)
            mode = (member.external_attr >> 16) & 0o170000
            if member_path.is_absolute() or ".." in member_path.parts or stat.S_ISLNK(mode):
                raise RuntimeError(f"Unsafe archive entry: {member.filename}")
            target = (destination / pathlib.Path(*member_path.parts)).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"Archive entry escapes destination: {member.filename}")
        archive.extractall(destination)

checked_extract(bundle_path, root)
# The outer bundle contains job.json and source.zip. Extract the source payload too.
checked_extract(root / "source.zip", root)
spec = json.loads((root / "job.json").read_text())
source = root / "source"
outputs = pathlib.Path("/content/gpu-fabric-outputs")
outputs.mkdir(exist_ok=True)
os.environ["GPU_FABRIC_OUTPUT_DIR"] = str(outputs)
os.environ["GPU_FABRIC_JOB_ID"] = spec["id"]
for requirement in spec["runtime"]["pip_dependencies"]:
    subprocess.run([sys.executable, "-m", "pip", "install", requirement], check=True)
try:
    import torch
    cuda_available = bool(torch.cuda.is_available())
    print("CUDA available:", cuda_available)
    if cuda_available:
        properties = torch.cuda.get_device_properties(0)
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU VRAM GiB:", round(properties.total_memory / (1024 ** 3), 2))
    requirements = spec.get("resources", {})
    if requirements.get("accelerator") == "nvidia":
        if not cuda_available:
            raise RuntimeError("This job requires an NVIDIA CUDA GPU, but the selected Colab runtime has none")
        minimum_vram = requirements.get("minimum_vram_gb")
        if minimum_vram and properties.total_memory < minimum_vram * 1024 ** 3:
            raise RuntimeError(f"GPU VRAM is below the required {minimum_vram} GiB")
except ImportError:
    if spec.get("resources", {}).get("accelerator") == "nvidia":
        raise RuntimeError("PyTorch is required to validate this NVIDIA GPU workload")
    print("PyTorch is not installed in this runtime")
command = spec["command"]
print("Running:", command)
last_error = None
for attempt in range(spec["execution"].get("retries", 0) + 1):
    try:
        subprocess.run(command, cwd=source, check=True, timeout=spec["execution"]["timeout_minutes"] * 60)
        last_error = None
        break
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        last_error = exc
        with (outputs / "attempts.txt").open("a") as attempts_file:
            attempts_file.write(f"attempt={attempt + 1} error={exc!r}\n")
        if attempt < spec["execution"].get("retries", 0):
            print(f"Workload failed; retrying ({attempt + 1})")
if last_error is not None:
    (outputs / "run-error.txt").write_text(repr(last_error))
# Copy declared outputs (files or directories) into the downloadable output folder.
for relative in spec.get("outputs", []):
    candidate = (source / relative).resolve()
    if source.resolve() not in candidate.parents:
        raise RuntimeError(f"Declared output escapes source tree: {relative}")
    if candidate.is_file():
        shutil.copy2(candidate, outputs / candidate.name)
    elif candidate.is_dir():
        shutil.copytree(candidate, outputs / candidate.name, dirs_exist_ok=True)
archive_out = pathlib.Path("/content") / (spec["id"] + "-outputs.zip")
with zipfile.ZipFile(archive_out, "w", zipfile.ZIP_DEFLATED) as zf:
    for item in outputs.rglob("*"):
        if item.is_file(): zf.write(item, item.relative_to(outputs))
print("Output archive:", archive_out)
files.download(str(archive_out))
if last_error is not None:
    raise RuntimeError("Workload failed after the configured retry limit; partial outputs were downloaded") from last_error
""".replace("__EXPECTED_BUNDLE__", expected_bundle)
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "overview",
                "metadata": {},
                "source": [
                    "# gpu-fabric: interactive Colab job\n",
                    "This is a user-operated notebook, not an always-on service or distributed worker.\n",
                    "Review the manifest and source before running. Select a GPU runtime in Runtime settings if needed.\n",
                ],
            },
            {
                "cell_type": "code",
                "id": "execute-job",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
        "metadata": {
            "colab": {"name": f"{job_id}.ipynb", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def export_colab_bundle(job: JobSpec, source_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / f"{job.id}.bundle.zip"
    source_zip = output_dir / f"{job.id}.source.zip"
    bundle_source(source_dir, source_zip, max_bytes=500 * 1024 * 1024)
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as target:
        target.write(source_zip, "source.zip")
        target.writestr("job.json", job.model_dump_json(indent=2))
    source_zip.unlink(missing_ok=True)
    notebook_path = output_dir / f"{job.id}.colab.ipynb"
    notebook = _colab_notebook(job.id, bundle_path.name)
    notebook_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return notebook_path, bundle_path
