import ast
import json

from gpu_fabric.models import JobSpec
from gpu_fabric.notebooks import export_colab_bundle


def test_colab_export_creates_notebook_and_bundle(tmp_path, valid_manifest):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("print('training')")
    valid_manifest["source_dir"] = "."
    job = JobSpec.model_validate(valid_manifest)
    notebook, bundle = export_colab_bundle(job, source, tmp_path / "export")
    content = json.loads(notebook.read_text())
    assert content["nbformat"] == 4
    assert bundle.exists()
    assert "interactive" in "".join(content["cells"][0]["source"]).lower()
    ast.parse("".join(content["cells"][1]["source"]))
