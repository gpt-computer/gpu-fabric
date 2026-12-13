# Development

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev,kaggle]'
pre-commit install
```

## Checks

```bash
make lint        # ruff check .
make format      # ruff format . (optional)
make typecheck   # mypy src/gpu_fabric
make test        # pytest
make check       # lint + test
```

Full local gate:

```bash
ruff format --check .
ruff check .
mypy src/gpu_fabric
pytest --cov=gpu_fabric --cov-report=term-missing
python -m build
```

Pre-commit uses local hooks only (ruff, ruff-format, mypy, pytest fast subset) so it works offline.

## Conventions

- Python 3.11+ typing, `from __future__ import annotations` in modules.
- Pydantic v2 models with `extra="forbid"` for manifests/config.
- No `shell=True`; use `utils.subprocess.run_command`.
- Provider operations unsupported by a documented API must raise `UnsupportedOperation`.
- Never add paid fallback, quota bypass, account rotation, or restricted-runtime SSH/keep-alive.
- Add tests for validation, state transitions, archive safety, and failure/recovery; mock all provider/network calls.
- Keep `$0` policy defaults.

## Tests

```bash
pytest -q
pytest tests/test_cli.py -q
pytest --cov=gpu_fabric --cov-report=term-missing
```

Tests must not consume provider quotas or require credentials/hardware. Use monkeypatch/fakes.

## Adding a provider

1. Implement `ProviderAdapter` in `providers/`.
2. Return truthful `Capabilities` (mode, CPU/GPU, cost model).
3. Fail closed with `UnsupportedOperation` for missing features.
4. Register in `providers/registry.py`.
5. Add unit tests and update provider docs/matrix.

## Adding a manifest field

Update `models.py`, validation in `security/validation.py`/`config.py` as needed, tests, examples, and [`CONFIGURATION.md`](CONFIGURATION.md). Keep backwards-compatible defaults where possible.

## Packaging

Hatchling builds wheel/sdist; `py.typed` ships typed markers. Verify:

```bash
python -m build
python -m twine check dist/*
```

Install the wheel in a clean venv and run `gpu-fabric version` before release.

## CI

Workflows: lint, typecheck, test (3.11–3.13 + coverage), security (bandit/pip-audit/dependency-review), package, rust/cpp/llvm builds, GPU plan, artifact publish, release. All third-party actions are pinned to commit SHAs.
