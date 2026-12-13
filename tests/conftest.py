from pathlib import Path

import pytest


@pytest.fixture
def valid_manifest() -> dict:
    return {
        "schema_version": "1.0",
        "id": "test-training",
        "name": "Test training job",
        "kind": "gpu-training",
        "source_dir": ".",
        "command": ["python", "train.py"],
        "resources": {"accelerator": "nvidia", "cpu_cores": 2, "memory_gb": 8},
        "runtime": {"python": "3.11", "pip_dependencies": ["torch"]},
        "execution": {"timeout_minutes": 60, "checkpoint_interval_minutes": 5, "retries": 1},
        "policy": {"maximum_cost_usd": 0},
    }


@pytest.fixture
def tmp_path_factory_path(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("gpu-fabric")
