import pytest
from pydantic import ValidationError

from gpu_fabric.models import JobSpec


def test_valid_manifest_loads(valid_manifest):
    job = JobSpec.model_validate(valid_manifest)
    assert job.id == "test-training"
    assert job.resources.accelerator == "nvidia"


def test_paid_cost_is_rejected(valid_manifest):
    valid_manifest["policy"]["maximum_cost_usd"] = 0.01
    with pytest.raises(ValidationError, match="enforces maximum_cost_usd"):
        JobSpec.model_validate(valid_manifest)


def test_minimum_vram_requires_nvidia(valid_manifest):
    valid_manifest["resources"] = {"accelerator": "none", "minimum_vram_gb": 8}
    with pytest.raises(ValidationError, match="only valid"):
        JobSpec.model_validate(valid_manifest)


def test_unknown_manifest_fields_are_rejected(valid_manifest):
    valid_manifest["surprise"] = True
    with pytest.raises(ValidationError):
        JobSpec.model_validate(valid_manifest)


def test_checkpoint_key_must_be_safe(valid_manifest):
    valid_manifest["artifact_store"] = {
        "backend": "huggingface",
        "repo_id": "test-user/test-checkpoints",
        "checkpoint_key": "../other-job",
    }
    with pytest.raises(ValidationError, match="checkpoint_key"):
        JobSpec.model_validate(valid_manifest)
