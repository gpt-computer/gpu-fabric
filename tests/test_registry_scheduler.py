from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gpu_fabric.constants import JobState
from gpu_fabric.core.capabilities import Capabilities, CostModel, ExecutionMode
from gpu_fabric.exceptions import PolicyViolation, RegistryError, SchedulerError
from gpu_fabric.models import JobSpec, ResourcePolicy
from gpu_fabric.registry import RunRegistry
from gpu_fabric.scheduler import (
    JobQueue,
    RetryPolicy,
    Scheduler,
    plan_job,
    resource_matches,
    run_bounded,
    select_providers,
)
from gpu_fabric.scheduler.policies import enforce_job_policy


def _job(**updates: object) -> JobSpec:
    manifest = {
        "schema_version": "1.0",
        "id": "test-job",
        "name": "Test job",
        "kind": "gpu-training",
        "source_dir": ".",
        "command": ["python", "train.py"],
        "resources": {"accelerator": "nvidia", "cpu_cores": 2, "memory_gb": 8},
        "execution": {"timeout_minutes": 10, "retries": 2},
        "policy": {"maximum_cost_usd": 0},
    }
    manifest.update(updates)
    return JobSpec.model_validate(manifest)


@pytest.fixture
def registry(tmp_path: Path) -> RunRegistry:
    return RunRegistry(tmp_path / "registry.sqlite3")


def _caps(name: str = "kaggle", **overrides: object) -> Capabilities:
    data = {
        "name": name,
        "execution_mode": ExecutionMode.SUBMIT,
        "supports_cpu": True,
        "supports_gpu": True,
        "cost_model": CostModel.FREE_TIER,
    }
    data.update(overrides)
    return Capabilities.model_validate(data)


def test_registry_crud_events_attempts(registry: RunRegistry) -> None:
    manifest = _job().model_dump(mode="json")
    run_id = registry.create(
        "run-1",
        "job-1",
        "kaggle",
        manifest,
        status="queued",
        priority=9,
        max_retries=2,
        output_dir="/tmp/out",
        manifest_path="/tmp/job.yaml",
    )
    assert run_id == "run-1"
    record = registry.get(run_id)
    assert record is not None
    assert record["manifest"]["id"] == "test-job"
    assert registry.get("missing") is None

    registry.update(
        run_id,
        status="running",
        external_id="ext",
        message="started",
        lease_owner="owner",
        lease_expires_at="2099-01-01T00:00:00+00:00",
        failure_kind="unknown",
    )
    assert registry.get(run_id)["status"] == "running"
    registry.update(run_id, clear_lease=True)
    assert registry.get(run_id)["lease_owner"] is None
    with pytest.raises(KeyError):
        registry.update("missing", status="running")
    with pytest.raises(ValueError):
        registry.update(run_id, status="nonsense")

    assert registry.list(limit=10)[0]["run_id"] == run_id
    registry.add_event(run_id, "custom", "message", {"x": 1})
    events = registry.list_events(run_id)
    assert any(event["event_type"] == "created" for event in events)
    assert events[-1]["data"] == {"x": 1}

    registry.record_attempt(run_id, 1, state="running", started_at="now")
    registry.record_attempt(run_id, 1, state="succeeded", finished_at="later", exit_code=0)
    attempts = registry.list_attempts(run_id)
    assert len(attempts) == 1
    assert attempts[0]["state"] == "succeeded"
    with pytest.raises(ValueError):
        registry.record_attempt(run_id, 2, unexpected="x")

    stats = registry.stats()
    assert stats["total"] == 1
    assert stats["by_status"]["running"] == 1
    backup = registry.backup(Path(str(registry.database) + ".bak"))
    assert backup.is_file()


def test_registry_idempotency_and_conflicts(registry: RunRegistry) -> None:
    manifest = _job().model_dump(mode="json")
    first = registry.create("a", "job", "local", manifest, idempotency_key="key")
    second = registry.create("b", "job", "local", manifest, idempotency_key="key")
    assert first == second == "a"
    assert registry.find_by_idempotency("key")["run_id"] == "a"
    assert registry.find_by_idempotency("missing") is None
    with pytest.raises(RegistryError):
        registry.create("a", "job", "local", manifest)
    with pytest.raises(ValueError):
        registry.create("c", "job", "local", manifest, status="bogus")


def test_registry_leases_and_priority(registry: RunRegistry) -> None:
    manifest = _job().model_dump(mode="json")
    registry.create("low", "job-low", "kaggle", manifest, status="queued", priority=1)
    registry.create("high", "job-high", "kaggle", manifest, status="queued", priority=10)
    tickets = registry.claim("owner-a", limit=1, lease_seconds=60)
    assert [ticket.run_id for ticket in tickets] == ["high"]
    assert tickets[0].attempt == 1
    assert registry.claim("owner-b", limit=5)[0].run_id == "low"
    assert registry.claim("owner-c", limit=5) == []

    assert registry.renew_lease("high", "owner-b", 60) is False
    assert registry.renew_lease("high", "owner-a", 60) is True
    assert registry.release_lease("high", "owner-b") is False
    assert registry.release_lease("high", "owner-a", status="succeeded", message="done") is True
    assert registry.get("high")["status"] == "succeeded"
    with pytest.raises(ValueError):
        registry.release_lease("low", "owner-b", status="bogus")

    registry.create("expire", "job", "kaggle", manifest, status="queued")
    ticket = registry.claim("owner-x", limit=1, lease_seconds=1)
    assert ticket[0].run_id == "expire"
    future = datetime.now(UTC) + timedelta(minutes=5)
    assert registry.expire_leases(now=future) == ["expire"]
    assert registry.get("expire")["status"] == JobState.INTERRUPTED.value
    assert registry.expire_leases(now=future) == []
    assert registry.claim("owner-y", limit=1)[0].run_id == "expire"
    assert registry.claim("owner-z", limit=0) == []


def test_migrations_legacy_database(tmp_path: Path) -> None:
    import sqlite3

    database = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, job_id TEXT NOT NULL, "
        "provider TEXT NOT NULL, status TEXT NOT NULL, external_id TEXT, "
        "message TEXT NOT NULL DEFAULT '', manifest_json TEXT NOT NULL, "
        "created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    connection.commit()
    connection.close()
    registry = RunRegistry(database)
    assert registry.get("missing") is None
    with sqlite3.connect(database) as check:
        columns = {row[1] for row in check.execute("PRAGMA table_info(runs)")}
    assert "lease_owner" in columns
    assert "manifest_path" in columns


def test_retry_policy() -> None:
    policy = RetryPolicy(
        base_delay_seconds=10, max_delay_seconds=25, jitter_ratio=0.5, max_attempts=2
    )
    assert policy.delay_for_attempt(1, jitter=0.0) == 10
    assert policy.delay_for_attempt(2, jitter=0.0) == 20
    assert policy.delay_for_attempt(3, jitter=-1.0) == 0
    assert policy.delay_for_attempt(5, jitter=1.0) == 50
    random_delay = policy.delay_for_attempt(1)
    assert 5 <= random_delay <= 15
    assert policy.should_retry(1, retryable=True)
    assert policy.should_retry(2, retryable=True)
    assert not policy.should_retry(3, retryable=True)
    assert not policy.should_retry(1, retryable=False)
    with pytest.raises(ValueError):
        policy.delay_for_attempt(0)
    for kwargs in (
        {"base_delay_seconds": -1},
        {"base_delay_seconds": 10, "max_delay_seconds": 5},
        {"jitter_ratio": 2},
        {"max_attempts": -1},
    ):
        with pytest.raises(ValueError):
            RetryPolicy(**kwargs)


def test_run_bounded_and_queue(registry: RunRegistry) -> None:
    assert run_bounded(lambda x: x * 2, [], max_workers=2) == []
    assert run_bounded(lambda x: x * 2, [1, 2, 3], max_workers=2) == [2, 4, 6]
    with pytest.raises(ValueError):
        run_bounded(lambda x: x, [1], max_workers=0)

    queue = JobQueue(registry)
    manifest = _job()
    run_id = queue.enqueue(manifest, "kaggle", idempotency_key="idem")
    assert run_id == "test-job-idem"
    assert queue.depth().queued == 1
    tickets = queue.dequeue("owner", limit=1)
    assert tickets[0].run_id == run_id
    assert queue.depth().running == 1


def test_scheduler_lifecycle(registry: RunRegistry) -> None:
    caps = {"kaggle": _caps(), "local": _caps("local", cost_model=CostModel.FREE)}
    scheduler = Scheduler(registry, caps, owner="owner-1", retry_policy=RetryPolicy(max_attempts=1))
    job = _job()
    run_id = scheduler.create_job(job, "kaggle", idempotency_key="sched")
    assert run_id.startswith("test-job-")
    assert scheduler.create_job(job, "kaggle", idempotency_key="sched") == run_id

    with pytest.raises(SchedulerError):
        scheduler.create_job(job, "missing")
    cpu_only = _caps("local", supports_gpu=False, cost_model=CostModel.FREE)
    with pytest.raises(SchedulerError):
        Scheduler(registry, {"local": cpu_only}).create_job(job, "local")
    cpu_job = _job(resources={"accelerator": "none", "cpu_cores": 1, "memory_gb": 1})
    no_cpu = _caps("huggingface", supports_cpu=False)
    with pytest.raises(SchedulerError):
        Scheduler(registry, {"huggingface": no_cpu}).create_job(cpu_job, "huggingface")

    ticket = scheduler.claim(limit=1)[0]
    assert ticket.run_id == run_id
    assert scheduler.job_for(ticket).id == job.id
    assert scheduler.renew(ticket)
    scheduler.mark_running(ticket, output_dir="/tmp/out")
    scheduler.mark_checkpointing(ticket, "saving")
    scheduler.mark_succeeded(ticket, message="ok", exit_code=0)
    assert registry.get(run_id)["status"] == JobState.SUCCEEDED.value
    assert not scheduler.cancel(run_id)

    failed_id = scheduler.create_job(job, "kaggle", idempotency_key="fail")
    failed_ticket = scheduler.claim(limit=1)[0]
    assert failed_ticket.run_id == failed_id
    state = scheduler.mark_failed(failed_ticket, RuntimeError("transient? no attribute"))
    assert state == JobState.FAILED.value
    scheduler.create_job(job, "kaggle", idempotency_key="retry")
    retry_ticket = scheduler.claim(limit=1)[0]
    state = scheduler.mark_failed(retry_ticket, "retry me")
    assert state == JobState.FAILED.value
    cancel_id = scheduler.create_job(job, "kaggle", idempotency_key="cancel")
    assert scheduler.cancel(cancel_id)
    assert not scheduler.cancel("missing")

    interrupted_id = scheduler.create_job(job, "kaggle", idempotency_key="interrupt")
    interrupted_ticket = scheduler.claim(limit=1)[0]
    scheduler.mark_interrupted(interrupted_ticket)
    assert registry.get(interrupted_id)["status"] == JobState.INTERRUPTED.value
    stats = scheduler.stats()
    assert stats.total >= 4
    assert scheduler.recover_expired() == []


def test_scheduler_retry_pending(registry: RunRegistry) -> None:
    scheduler = Scheduler(
        registry,
        {"kaggle": _caps()},
        owner="owner",
        retry_policy=RetryPolicy(max_attempts=3),
    )
    from gpu_fabric.exceptions import TransientProviderError

    run_id = scheduler.create_job(_job(), "kaggle")
    ticket = scheduler.claim()[0]
    state = scheduler.mark_failed(ticket, TransientProviderError("try later"))
    assert state == JobState.RETRY_PENDING.value
    assert registry.get(run_id)["status"] == JobState.RETRY_PENDING.value
    ticket2 = scheduler.claim()[0]
    assert ticket2.attempt == 2
    assert (
        scheduler.mark_failed(ticket2, TransientProviderError("again"))
        == JobState.RETRY_PENDING.value
    )


def test_placement_and_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    job = _job(
        resources={"accelerator": "nvidia", "minimum_vram_gb": 16, "cpu_cores": 4, "memory_gb": 8}
    )
    plans = {plan.provider: plan for plan in plan_job(job)}
    assert plans["local"].decision in {"incompatible", "eligible"}
    assert plans["kaggle"].decision == "conditional"
    assert plans["github-actions"].decision == "incompatible"
    assert plans["huggingface"].decision == "manual"
    assert plan_job(job, "unknown")[0].decision == "unsupported"
    assert {plan.provider for plan in plan_job(job, "kaggle")} == {"kaggle"}

    monkeypatch.setattr(
        "gpu_fabric.scheduler.placement.detect_hardware",
        lambda: {"cuda_available": True, "gpu_memory_mb": 8192, "cpu_count": 2, "memory_gb": 4},
    )
    local = plan_job(job, "local")[0]
    assert local.decision == "incompatible"
    assert "VRAM" in local.reason
    small_cpu = plan_job(_job(resources={"accelerator": "none", "cpu_cores": 99}), "local")[0]
    assert small_cpu.decision == "incompatible"
    low_memory = plan_job(
        _job(resources={"accelerator": "none", "cpu_cores": 1, "memory_gb": 99}), "local"
    )[0]
    assert low_memory.decision == "incompatible"
    monkeypatch.setattr(
        "gpu_fabric.scheduler.placement.detect_hardware",
        lambda: {"cuda_available": True, "gpu_memory_mb": 65536, "cpu_count": 16, "memory_gb": 64},
    )
    assert plan_job(job, "local")[0].decision == "eligible"

    caps = {
        "gpu": _caps("gpu", supports_cpu=False),
        "cpu": _caps("cpu", supports_gpu=False, cost_model=CostModel.FREE),
        "paid": _caps("paid", cost_model=CostModel.PAID),
    }
    assert resource_matches(caps["gpu"], job)
    assert not resource_matches(caps["cpu"], job)
    selected = select_providers(job, ResourcePolicy(), caps)
    assert "gpu" in selected and "cpu" not in selected and "paid" not in selected
    assert select_providers(job, ResourcePolicy(allowed_providers=["cpu"]), caps) == []
    assert select_providers(job, ResourcePolicy(), caps, requested=["missing"]) == []
    enforce_job_policy(job, ResourcePolicy(), caps["gpu"])
    with pytest.raises(PolicyViolation):
        enforce_job_policy(job, ResourcePolicy(maximum_memory_gb=1), caps["gpu"])
