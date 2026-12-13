from __future__ import annotations

import json
import os
import stat
import sys
import zipfile
from pathlib import Path

import pytest

from gpu_fabric.exceptions import (
    ArtifactError,
    PolicyViolation,
    SecurityError,
    UnsafeArchiveError,
    ValidationError,
)
from gpu_fabric.logging import (
    JsonFormatter,
    bind_context,
    clear_context,
    configure_logging,
    get_logger,
)
from gpu_fabric.models import JobSpec, ResourcePolicy
from gpu_fabric.security import (
    bundle_source,
    check_environment_permissions,
    enforce_policy,
    ensure_private_file,
    get_secret,
    is_ignored,
    load_yaml_mapping,
    mask_secret,
    redact_mapping,
    redact_text,
    resolve_within,
    safe_extract_zip,
    sha256_file,
    validate_command,
    validate_identifier,
    validate_relative_path,
    validate_slug,
    validate_target,
    validate_url,
)
from gpu_fabric.utils import (
    CommandError,
    CommandTimeout,
    atomic_write_bytes,
    atomic_write_text,
    detect_platform,
    directory_size,
    ensure_directory,
    free_disk_bytes,
    run_command,
    temporary_directory,
    tool_version,
    total_memory_gb,
    which,
)
from gpu_fabric.utils.filesystem import temporary_directory as tempdir_alias


def test_filesystem_helpers(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "data.bin"
    atomic_write_bytes(target, b"hello")
    assert target.read_bytes() == b"hello"
    atomic_write_text(target, "world")
    assert target.read_text() == "world"
    assert ensure_directory(tmp_path / "new") == tmp_path / "new"
    (tmp_path / "new" / "a").write_bytes(b"12345")
    assert directory_size(tmp_path / "new") == 5
    with pytest.raises(ArtifactError):
        directory_size(tmp_path / "new", limit_bytes=1)
    assert directory_size(tmp_path / "missing") == 0
    assert free_disk_bytes(tmp_path) >= 0
    with temporary_directory() as directory:
        assert directory.is_dir()
    with tempdir_alias("x-") as directory:
        assert directory.name.startswith("x-")


def test_platform_and_subprocess() -> None:
    info = detect_platform()
    assert info.as_dict()["system"] == info.system
    assert total_memory_gb() is None or total_memory_gb() > 0
    assert which("python") or which("python3")
    assert tool_version("python", "--version")
    assert tool_version("definitely-not-a-real-tool") is None
    result = run_command([sys.executable, "-c", "print('ok')"])
    assert result.returncode == 0
    assert "ok" in result.stdout
    assert result.check() is result
    failing = run_command([sys.executable, "-c", "raise SystemExit(3)"])
    with pytest.raises(CommandError) as excinfo:
        failing.check()
    assert excinfo.value.returncode == 3
    timeout = run_command([sys.executable, "-c", "import time; time.sleep(2)"], timeout=0.05)
    assert timeout.timed_out
    with pytest.raises(CommandTimeout):
        timeout.check()
    with pytest.raises(CommandError):
        run_command(["definitely-not-a-real-tool"])
    with pytest.raises(ValidationError):
        run_command([])
    with pytest.raises(CommandError):
        run_command([str(Path("/definitely/missing"))])


def test_validation_helpers() -> None:
    assert validate_identifier("valid-id_1.2")
    assert validate_slug("valid-slug")
    assert validate_command(["echo", "hi"]) == ["echo", "hi"]
    assert validate_relative_path("a/b") == "a/b"
    assert resolve_within(Path.cwd(), "x").name == "x"
    assert validate_url("https://example.com/path")
    assert validate_target("x86_64-unknown-linux-gnu")
    assert load_yaml_mapping("a: 1")["a"] == 1
    assert load_yaml_mapping("") == {}
    for call in (
        lambda: validate_identifier("-bad"),
        lambda: validate_slug("BAD"),
        lambda: validate_command([]),
        lambda: validate_command(["ok", ""]),
        lambda: validate_relative_path("/abs"),
        lambda: validate_relative_path("../escape"),
        lambda: resolve_within(Path.cwd(), "../escape"),
        lambda: validate_url("http://example.com"),
        lambda: validate_target("bad target"),
        lambda: load_yaml_mapping("- 1"),
        lambda: load_yaml_mapping("a: ["),
    ):
        with pytest.raises(ValidationError):
            call()


def test_redaction_and_secrets(tmp_path: Path) -> None:
    text = "token=ghp_abcdefghijklmnopqrstuvwxyz123456 and hf_abcdefghijklmnopqrstuvwxyz"
    redacted = redact_text(text)
    assert "ghp_" not in redacted
    assert "hf_" not in redacted
    assert redact_text("") == ""
    bearer = redact_text("Authorization: Bearer abcdefghijklmnop")
    assert "abcdefghijklmnop" not in bearer
    mapping = redact_mapping(
        {"password": "secret", "nested": {"api_key": "x"}, "items": [{"token": "t"}]}
    )
    assert mapping["password"] == "***REDACTED***"
    assert mapping["nested"]["api_key"] == "***REDACTED***"
    assert mapping["items"][0]["token"] == "***REDACTED***"
    assert redact_mapping(("token",)) == ("token",)
    assert redact_mapping(42) == 42
    assert mask_secret("abcdefgh") == "abcd****"
    assert mask_secret("abc") == "***"
    assert mask_secret("") == ""
    assert get_secret("TOKEN", environment={"TOKEN": " value "}) == "value"
    assert get_secret("TOKEN", environment={"TOKEN": "  "}) is None
    assert get_secret("MISSING", environment={}) is None
    assert check_environment_permissions({"HF_TOKEN": "x", "OTHER": "y"}) == ["HF_TOKEN"]

    credential = tmp_path / "kaggle.json"
    assert ensure_private_file(credential) is False
    with pytest.raises(SecurityError):
        ensure_private_file(credential, required=True)
    credential.write_text("{}")
    credential.chmod(0o644)
    with pytest.raises(SecurityError):
        ensure_private_file(credential)
    credential.chmod(0o600)
    assert ensure_private_file(credential) is True


def test_policy_enforcement(valid_manifest: dict) -> None:
    job = JobSpec.model_validate(valid_manifest)
    policy = ResourcePolicy()
    enforce_policy(job, policy, provider="local", provider_cost="free")

    with pytest.raises(PolicyViolation):
        enforce_policy(job, ResourcePolicy(maximum_execution_minutes=1))
    with pytest.raises(PolicyViolation):
        enforce_policy(job, ResourcePolicy(maximum_retries=0))
    with pytest.raises(PolicyViolation):
        enforce_policy(job, ResourcePolicy(maximum_memory_gb=1))
    long_job = job.model_copy(
        update={
            "execution": job.execution.model_copy(
                update={"timeout_minutes": 120, "checkpoint_interval_minutes": 0}
            )
        }
    )
    with pytest.raises(PolicyViolation):
        enforce_policy(long_job, policy)
    remote = job.model_copy(
        update={
            "artifact_store": job.artifact_store.model_copy(
                update={"backend": "huggingface", "repo_id": "owner/repo"}
            )
        }
    )
    enforce_policy(remote, policy)
    with pytest.raises(PolicyViolation):
        enforce_policy(job, ResourcePolicy(allowed_providers=["kaggle"]), provider="local")
    with pytest.raises(PolicyViolation):
        enforce_policy(job, policy, provider="local", provider_cost="paid")
    with pytest.raises(PolicyViolation):
        enforce_policy(job, policy, provider="mystery", provider_cost="unknown")
    enforce_policy(
        job,
        ResourcePolicy(allow_unknown_provider_cost=True),
        provider="mystery",
        provider_cost="unknown",
    )


def test_archive_bundle_and_extract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.py").write_text("print('hi')")
    (source / ".env").write_text("SECRET=1")
    (source / "sub").mkdir()
    (source / "sub" / "data.txt").write_text("data")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside")
    try:
        (source / "link.txt").symlink_to(outside)
    except OSError:
        pass
    assert is_ignored(Path(".git/config"))
    assert is_ignored(Path("nested/.env"))
    assert is_ignored(Path("keys/id_rsa"))
    assert is_ignored(Path("key.pem"))
    assert not is_ignored(Path("src/main.py"))

    bundle = tmp_path / "bundle.zip"
    size, digest = bundle_source(source, bundle)
    assert size >= 0
    assert len(digest) == 64
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
    assert "source/main.py" in names
    assert not any(".env" in name or "link" in name for name in names)
    assert sha256_file(bundle) != digest

    destination = tmp_path / "extracted"
    safe_extract_zip(bundle, destination)
    assert (destination / "source" / "main.py").is_file()

    with pytest.raises(ValueError):
        bundle_source(tmp_path / "missing", bundle)
    with pytest.raises(ValueError):
        bundle_source(source, bundle, max_bytes=1)

    # Traversal member.
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../escape.txt", "evil")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(bad, tmp_path / "out")

    # Absolute path member.
    absolute = tmp_path / "absolute.zip"
    with zipfile.ZipFile(absolute, "w") as archive:
        archive.writestr("/tmp/evil.txt", "evil")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(absolute, tmp_path / "out")

    # Symlink member.
    link = tmp_path / "link.zip"
    with zipfile.ZipFile(link, "w") as archive:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "target")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(link, tmp_path / "out")

    # Too many members.
    many = tmp_path / "many.zip"
    with zipfile.ZipFile(many, "w") as archive:
        for index in range(3):
            archive.writestr(f"file{index}", "x")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(many, tmp_path / "out", max_members=2)

    # Expansion limit (``many`` has three one-byte members).
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(many, tmp_path / "out", max_bytes=1)

    # Compression ratio.
    ratio = tmp_path / "ratio.zip"
    with zipfile.ZipFile(ratio, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("zeros", "0" * 100_000)
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(ratio, tmp_path / "out", max_compression_ratio=2)


def test_logging_formatters() -> None:
    configure_logging("DEBUG", json_logs=True)
    bind_context(request_id="abc")
    logger = get_logger("test")
    record = logger.makeRecord(
        "gpu_fabric.test", 20, "file.py", 1, "token=ghp_abcdefghijklmnopqrstuvwxyz123456", (), None
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["request_id"] == "abc"
    assert "ghp_" not in payload["message"]
    clear_context()
    configure_logging("INFO")
    assert get_logger("other").name == "gpu_fabric.other"
    assert os.path.exists("/")
