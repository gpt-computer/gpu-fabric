from gpu_fabric.registry import RunRegistry


def test_registry_lifecycle(tmp_path, valid_manifest):
    registry = RunRegistry(tmp_path / "registry.sqlite3")
    registry.create("run-1", "test-training", "kaggle", valid_manifest)
    registry.update("run-1", status="submitted", external_id="owner/kernel")
    record = registry.get("run-1")
    assert record["status"] == "submitted"
    assert record["external_id"] == "owner/kernel"
    assert record["manifest"]["id"] == "test-training"
    assert registry.list()[0]["run_id"] == "run-1"
