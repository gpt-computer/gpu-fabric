import json
from pathlib import Path
from types import SimpleNamespace

from gpu_fabric.models import JobSpec
from gpu_fabric.providers import kaggle as kaggle_module
from gpu_fabric.providers.kaggle import KaggleAdapter


def test_kaggle_submit_stages_worker_and_metadata(tmp_path, monkeypatch, valid_manifest):
    job_dir = tmp_path / "project"
    job_dir.mkdir()
    (job_dir / "train.py").write_text("print('ok')\n")
    manifest_path = job_dir / "job.yaml"
    manifest_path.write_text("# fixture\n")
    valid_manifest["source_dir"] = "."
    valid_manifest["kaggle"] = {
        "username": "test-owner",
        "kernel_slug": "test-kernel",
        "accelerator": "NvidiaTeslaT4",
    }
    job = JobSpec.model_validate(valid_manifest)

    monkeypatch.setattr(kaggle_module.shutil, "which", lambda name: "/usr/bin/kaggle")
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        if args[1:3] == ["kernels", "init"]:
            staging = Path(args[-1])
            (staging / "kernel-metadata.json").write_text(
                json.dumps({"id": "owner/kernel", "dataset_sources": []})
            )
        return SimpleNamespace(returncode=0, stdout="submitted", stderr="")

    monkeypatch.setattr(kaggle_module.subprocess, "run", fake_run)
    result = KaggleAdapter().submit(job, manifest_path, tmp_path / "state")

    assert result.external_id.startswith("test-owner/test-kernel-")
    assert (result.staging_dir / "main.py").is_file()
    assert (result.staging_dir / "source.zip").is_file()
    metadata = json.loads((result.staging_dir / "kernel-metadata.json").read_text())
    assert metadata["id"] == result.external_id
    assert metadata["enable_gpu"] is True
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert calls[0][:3] == ["kaggle", "kernels", "init"]
    assert calls[1][:4] == ["kaggle", "kernels", "push", "-p"]
