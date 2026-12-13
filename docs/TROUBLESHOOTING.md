# Troubleshooting

## `Invalid policy config/policy.yaml`

The policy schema is strict. Use only documented fields (see [`CONFIGURATION.md`](CONFIGURATION.md)); unknown/renamed fields are rejected. `config/policy.yaml` shipped with the package is a valid baseline.

## `Kaggle CLI not installed` / authentication errors

```bash
pip install 'gpu-fabric[kaggle]'
kaggle --version
```

Authenticate with the Kaggle CLI's current credential procedure, then set `KAGGLE_USERNAME` or `kaggle.username`. The tool does not store credentials.

## `job run ... --provider local` refuses to start

Local execution requires `--confirm-local`. Review the manifest first; commands are executable code.

## Colab dispatch says manual

Expected. `job export-colab` produces a notebook and bundle; there is no supported unattended submit API. Open it in Colab, select a runtime, upload the bundle, run cells.

## `accelerator availability`/quota issues

Planning is capability-based and cannot see live quota. Kaggle GPU model/availability and limits are account/provider controlled. Retry later or choose another allowed runtime; do not attempt quota bypass.

## No GPU detected

- `nvidia-smi` must exist and succeed.
- `gpu-fabric hardware` shows `nvidia_smi`, `cuda_available`, and torch info.
- Local GPU use requires a working driver/CUDA stack; this project does not install drivers.
- On Kaggle, the worker writes `environment.json`; check it in collected outputs.

## VRAM check fails in the worker

The job requested `resources.accelerator: nvidia` and `minimum_vram_gb` above what the runtime provides. Reduce the requirement or select an appropriate runtime.

## Checkpoint restore finds nothing

- `artifact_store.backend` must be `huggingface`.
- Token must exist (Kaggle Secret `HF_TOKEN` or configured name).
- The job must have written outputs under `GPU_FABRIC_OUTPUT_DIR`.
- Use a stable `checkpoint_key` for concurrent runs.
- `required: true` turns missing token/restore failures into errors.

## Artifact checksum mismatch

Re-collect from the provider, then `artifact verify`. A mismatch means corruption or modification; do not consume the result. Checksums are not signatures.

## `ruff`/`mypy`/tests fail locally

```bash
pip install -e '.[dev]'
ruff check .
mypy src/gpu_fabric
pytest --cov=gpu_fabric
```

Use the same Python minor version as CI (3.11–3.13) for closest parity.

## Build tool missing

```bash
scripts/install-rust.sh
scripts/install-llvm.sh
# C/C++: apt-get install build-essential cmake ninja-build ccache
gpu-fabric doctor
```

`build ... --dry-run` shows the exact argv for inspection.

## State/registry locked

SQLite WAL allows concurrent readers; a long writer can block. Stop stray dispatchers, retry, and back up via the registry backup API rather than deleting the database.

## Windows

Use WSL2 for the supported Linux behavior. Native Windows is exercised only for Rust/CMake CI builds.
