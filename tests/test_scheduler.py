from gpu_fabric.models import JobSpec
from gpu_fabric.scheduler import plan_job


def test_gpu_job_has_conditional_kaggle_and_manual_colab(valid_manifest):
    job = JobSpec.model_validate(valid_manifest)
    plans = {item.provider: item for item in plan_job(job)}
    assert plans["kaggle"].decision == "conditional"
    assert plans["colab"].decision == "manual"


def test_unknown_provider_is_unsupported(valid_manifest):
    job = JobSpec.model_validate(valid_manifest)
    result = plan_job(job, "some-cloud")
    assert result[0].decision == "unsupported"
