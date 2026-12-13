from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from gpu_fabric.config import ManifestError, load_job
from gpu_fabric.models import JobSetSpec, JobSpec


def load_jobset(path: Path) -> JobSetSpec:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ManifestError(f"Jobset manifest not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ManifestError("Jobset root must be a YAML mapping")
        return JobSetSpec.model_validate(raw)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ManifestError(str(exc)) from exc


def load_jobset_jobs(jobset: JobSetSpec, jobset_path: Path) -> list[tuple[Path, JobSpec]]:
    base = jobset_path.expanduser().resolve().parent
    loaded: list[tuple[Path, JobSpec]] = []
    ids: set[str] = set()
    for relative in jobset.jobs:
        manifest_path = (base / relative).resolve()
        if base not in manifest_path.parents:
            raise ManifestError(f"Job manifest escapes jobset directory: {relative}")
        job = load_job(manifest_path)
        if job.id in ids:
            raise ManifestError(f"Jobset contains duplicate job id: {job.id}")
        ids.add(job.id)
        loaded.append((manifest_path, job))
    return loaded
