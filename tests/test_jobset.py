import threading
import time

import pytest
import yaml
from pydantic import ValidationError

from gpu_fabric.dispatch import dispatch_jobset
from gpu_fabric.jobset import load_jobset, load_jobset_jobs
from gpu_fabric.models import JobSetSpec
from gpu_fabric.providers import kaggle as kaggle_module
from gpu_fabric.providers.base import Submission
from gpu_fabric.registry import RunRegistry


def test_jobset_rejects_parent_paths_and_duplicates():
    with pytest.raises(ValidationError):
        JobSetSpec.model_validate(
            {
                "schema_version": "1.0",
                "id": "bad-set",
                "name": "Bad",
                "jobs": ["../outside.yaml"],
            }
        )
    with pytest.raises(ValidationError):
        JobSetSpec.model_validate(
            {
                "schema_version": "1.0",
                "id": "bad-set",
                "name": "Bad",
                "jobs": ["one.yaml", "one.yaml"],
            }
        )


def test_jobset_loads_and_fans_out_to_kaggle(tmp_path, monkeypatch, valid_manifest):
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    for job_id in ("gpu-job-one", "gpu-job-two"):
        manifest = dict(valid_manifest)
        manifest["id"] = job_id
        (jobs_dir / f"{job_id}.yaml").write_text(yaml.safe_dump(manifest))
    jobset_path = jobs_dir / "set.yaml"
    jobset_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "id": "parallel-test-set",
                "name": "Parallel test set",
                "jobs": ["gpu-job-one.yaml", "gpu-job-two.yaml"],
                "max_parallel_submissions": 2,
            }
        )
    )
    jobset = load_jobset(jobset_path)
    assert len(load_jobset_jobs(jobset, jobset_path)) == 2

    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_submit(self, job, manifest_path, state_dir, run_id=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return Submission(f"owner/{job.id}", "queued")

    monkeypatch.setattr(kaggle_module.KaggleAdapter, "submit", fake_submit)
    registry = RunRegistry(tmp_path / "state" / "runs.sqlite3")
    results = dispatch_jobset(
        jobset,
        jobset_path,
        tmp_path / "state",
        registry,
        "kaggle",
    )

    assert [item.job_id for item in results] == ["gpu-job-one", "gpu-job-two"]
    assert all(item.status == "submitted" for item in results)
    assert peak == 2
    for item in results:
        record = registry.get(item.run_id)
        assert record is not None
        assert record["status"] == "submitted"
        assert record["external_id"] == f"owner/{item.job_id}"


def test_local_jobset_requires_explicit_acknowledgement(tmp_path, valid_manifest):
    manifest = dict(valid_manifest)
    manifest["id"] = "local-job-one"
    (tmp_path / "one.yaml").write_text(yaml.safe_dump(manifest))
    jobset = JobSetSpec.model_validate(
        {
            "schema_version": "1.0",
            "id": "local-test-set",
            "name": "Local",
            "jobs": ["one.yaml"],
        }
    )
    registry = RunRegistry(tmp_path / "state.sqlite3")
    with pytest.raises(ValueError, match="--confirm-local"):
        dispatch_jobset(jobset, tmp_path / "set.yaml", tmp_path / "state", registry, "local")
