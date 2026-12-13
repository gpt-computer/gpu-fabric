# Installation

## Supported platforms

- Linux (x86_64/arm64), macOS (Intel/Apple silicon), Windows via WSL2.
- Python 3.11, 3.12, or 3.13 (3.14 works locally but is not yet in the CI matrix).
- Optional toolchains: Rust (rustup), CMake + Ninja + a C/C++ compiler, LLVM build prerequisites.

`gpu-fabric` is pure Python. GPU features require provider-side or local hardware; no CUDA toolkit is required to validate/plan jobs.

## Standard install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install gpu-fabric
```

From a checkout:

```bash
pip install -e '.[dev]'
```

## Extras

| Extra | Purpose |
| --- | --- |
| `dev` | pytest, coverage, ruff, mypy, build, bandit, types-PyYAML, pip-audit |
| `kaggle` | Official Kaggle CLI for submission/status/output collection |
| `huggingface` | `huggingface_hub` for checkpoint/artifact publishing helpers |

Kaggle is only needed when submitting to Kaggle, not for validation or planning.

## Kaggle credentials

Use the Kaggle CLI's current documented authentication method. This project does not collect or store credentials. The account owner can be set with `KAGGLE_USERNAME` or per-job in the manifest.

For checkpoint publishing inside a Kaggle kernel, store the Hugging Face token as a **Kaggle Secret** (`HF_TOKEN` by default). Never put tokens in a manifest or commit them.

## Toolchains

- Rust: `scripts/install-rust.sh` or `rustup`; `gpu-fabric build rust` uses `cargo`.
- C/C++: CMake, Ninja, and a compiler; `gpu-fabric build cpp`.
- LLVM: see [`LLVM_BUILD.md`](LLVM_BUILD.md); source checkout is large and builds are expensive.

Run `gpu-fabric doctor` and `gpu-fabric hardware` to inspect what is available. Missing optional tools are reported as warnings, not fatal errors.

## Container / CI

CI installs the package with `pip install -e '.[dev,kaggle]'` and runs tests without network access to providers. GitHub-hosted runners are CPU-only; GPU submission remains an explicit credentialed step.
