from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gpu_fabric.config import (
    Settings,
    load_job,
    load_policy,
    load_providers,
    load_settings,
    load_yaml,
    manifest_json,
)
from gpu_fabric.constants import JobState
from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode
from gpu_fabric.core.events import Classification, Event, EventType, FailureKind
from gpu_fabric.core.lifecycle import can_transition, ensure_transition, is_active, is_terminal
from gpu_fabric.core.schemas import BuildTarget, TrainingProfile, WorkloadProfile
from gpu_fabric.exceptions import (
    AuthenticationError,
    InvalidJobError,
    ManifestError,
    PermanentProviderError,
    ProviderUnavailable,
    QuotaExceeded,
    SchedulerError,
    TransientProviderError,
)
from gpu_fabric.models import JobSpec


def test_lifecycle_transitions() -> None:
    assert can_transition(JobState.CREATED, JobState.CREATED)
    assert can_transition(JobState.CREATED, JobState.VALIDATED)
    assert not can_transition(JobState.SUCCEEDED, JobState.RUNNING)
    assert is_terminal(JobState.SUCCEEDED)
    assert is_active(JobState.RUNNING)
    assert not is_active(JobState.FAILED)
    ensure_transition(JobState.QUEUED, JobState.SUBMITTING)
    with pytest.raises(SchedulerError):
        ensure_transition(JobState.CANCELLED, JobState.RUNNING)


@pytest.mark.parametrize(
    ("error", "kind", "retryable"),
    [
        (AuthenticationError("bad token"), FailureKind.AUTHENTICATION, False),
        (QuotaExceeded("quota"), FailureKind.QUOTA, False),
        (InvalidJobError("invalid"), FailureKind.INVALID_JOB, False),
        (ProviderUnavailable("down"), FailureKind.TRANSIENT, True),
        (TransientProviderError("again"), FailureKind.TRANSIENT, True),
        (PermanentProviderError("nope"), FailureKind.PERMANENT, False),
        (RuntimeError("odd"), FailureKind.UNKNOWN, False),
    ],
)
def test_classification(error: BaseException, kind: FailureKind, retryable: bool) -> None:
    result = Classification.from_error(error)
    assert result.kind is kind
    assert result.retryable is retryable
    assert result.reason


def test_classification_retryable_attribute() -> None:
    error = RuntimeError("retry me")
    error.retryable = True  # type: ignore[attr-defined]
    result = Classification.from_error(error)
    assert result.kind is FailureKind.TRANSIENT
    assert result.retryable is True


def test_event_and_failure_kind() -> None:
    event = Event(event_type=EventType.CREATED, message="hello", data={"a": 1})
    assert event.timestamp
    assert FailureKind.TRANSIENT.retryable
    assert not FailureKind.QUOTA.retryable


def test_capabilities_payment() -> None:
    caps = Capabilities(name="paid", execution_mode=ExecutionMode.SUBMIT, cost_model=CostModel.PAID)
    assert caps.requires_payment()
    free = Capabilities(name="free", execution_mode=ExecutionMode.LOCAL)
    assert not free.requires_payment()


def test_training_profile_and_build_target() -> None:
    profile = TrainingProfile(profile=WorkloadProfile.INFERENCE, batch_size=4)
    assert profile.recommended_memory_gb() > 0
    with pytest.raises(ValidationError):
        TrainingProfile(shard_index=2, shard_count=1)
    with pytest.raises(ValueError):
        # validate_assignment makes post-init checks run through assignment? At least
        # constructing an invalid triple must fail.
        BuildTarget(triple="bad triple")
    target = BuildTarget(triple="x86_64-unknown-linux-gnu", tested=True)
    assert target.tested


def test_config_loaders(tmp_path: Path, valid_manifest: dict) -> None:
    job_path = tmp_path / "job.yaml"
    job_path.write_text(json.dumps(valid_manifest), encoding="utf-8")
    job = load_job(job_path)
    assert isinstance(job, JobSpec)
    assert json.loads(manifest_json(job))["id"] == job.id
    assert load_yaml(job_path)["id"] == job.id

    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text("policy:\n  maximum_cost_usd: 0\n", encoding="utf-8")
    policy = load_policy(policy_path)
    assert str(policy.maximum_cost_usd) == "0"
    assert load_policy() is not None

    providers_path = tmp_path / "providers.yaml"
    providers_path.write_text("providers:\n  kaggle:\n    username: me\n", encoding="utf-8")
    assert load_providers(providers_path)["kaggle"]["username"] == "me"
    assert load_providers() == {}

    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(f"state_dir: {tmp_path / 'state'}\n", encoding="utf-8")
    settings = load_settings(
        settings_path,
        environment={
            "GPU_FABRIC_LOG_LEVEL": "DEBUG",
            "GPU_FABRIC_JSON_LOGS": "true",
            "GPU_FABRIC_DATABASE": str(tmp_path / "db.sqlite3"),
        },
    )
    assert settings.log_level == "DEBUG"
    assert settings.json_logs is True
    assert settings.resolved_database().name == "db.sqlite3"
    assert Settings().resolved_state_dir().name == ".gpu-fabric"


def test_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ManifestError):
        load_job(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- list\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_yaml(bad)
    bad.write_text("id: [unclosed\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_yaml(bad)
    bad.write_text("id: test\ncommand: nope\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_job(bad)
    bad_policy = tmp_path / "bad-policy.yaml"
    bad_policy.write_text("maximum_execution_minutes: 0\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_policy(bad_policy)
    bad_providers = tmp_path / "bad-providers.yaml"
    bad_providers.write_text("providers: [1]\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_providers(bad_providers)
    bad_settings = tmp_path / "bad-settings.yaml"
    bad_settings.write_text("unknown_setting: true\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_settings(bad_settings)
