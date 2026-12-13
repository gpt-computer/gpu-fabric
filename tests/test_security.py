import zipfile

import pytest

from gpu_fabric.security import UnsafeArchiveError, bundle_source, safe_extract_zip


def test_bundle_omits_secrets_and_venv(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "app.py").write_text("print('hello')")
    (source / ".env").write_text("SECRET=do-not-ship")
    (source / "kaggle.json").write_text("{}")
    (source / ".venv").mkdir()
    (source / ".venv" / "large.txt").write_text("ignored")
    bundle = tmp_path / "bundle.zip"
    bundle_source(source, bundle)
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
    assert "source/app.py" in names
    assert not any(".env" in name or "kaggle.json" in name or ".venv" in name for name in names)


def test_rejects_zip_slip(tmp_path):
    bundle = tmp_path / "bad.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("../escape.txt", "bad")
    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(bundle, tmp_path / "out")


def test_bundle_skips_destination_inside_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "app.py").write_text("print('ok')")
    bundle = source / "bundle.zip"
    bundle_source(source, bundle)
    with zipfile.ZipFile(bundle) as archive:
        assert archive.namelist() == ["source/app.py"]


def test_rejects_symlink_zip_member(tmp_path):
    import stat

    bundle = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("source-link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr(info, "../../outside")
    with pytest.raises(UnsafeArchiveError, match="Unsafe archive member"):
        safe_extract_zip(bundle, tmp_path / "out")
