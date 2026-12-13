from gpu_fabric.worker import kaggle_worker


class FakeProcess:
    def __init__(self, returncode: int):
        self.returncode = returncode

    def poll(self):
        return self.returncode


def test_worker_retries_and_restores_checkpoint(tmp_path, monkeypatch):
    attempts = iter([FakeProcess(1), FakeProcess(0)])
    launched = []
    restored = []
    published = []

    def fake_popen(command, cwd, env):
        launched.append((command, cwd))
        return next(attempts)

    monkeypatch.setattr(kaggle_worker.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        kaggle_worker, "restore_checkpoint", lambda spec: restored.append(spec["id"])
    )
    monkeypatch.setattr(
        kaggle_worker, "publish_checkpoint", lambda spec: published.append(spec["id"])
    )
    monkeypatch.setattr(kaggle_worker, "OUTPUTS", tmp_path)

    spec = {
        "id": "retry-test",
        "execution": {"timeout_minutes": 1, "checkpoint_interval_minutes": 0, "retries": 1},
        "artifact_store": {"backend": "local", "required": False},
    }
    code = kaggle_worker.run_with_retries(spec, ["python", "train.py"], tmp_path)

    assert code == 0
    assert len(launched) == 2
    assert restored == ["retry-test"]
    assert published == ["retry-test"]
    assert (tmp_path / "attempts.txt").read_text().splitlines() == [
        "attempt=1 exit_code=1 timed_out=False",
        "attempt=2 exit_code=0 timed_out=False",
    ]


def test_worker_rejects_symlink_bundle_member(tmp_path):
    import stat
    import zipfile

    bundle = tmp_path / "malicious.zip"
    link = zipfile.ZipInfo("link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(link, "../../outside")
    try:
        kaggle_worker.safe_extract(bundle, tmp_path / "extract")
    except RuntimeError as exc:
        assert "Unsafe bundle entry" in str(exc)
    else:
        raise AssertionError("symlink ZIP entry was accepted")
