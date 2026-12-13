# gpu-fabric

**Provider-aware, zero-cash orchestration for GPU notebooks, reproducible builds, and resumable workloads.**

`gpu-fabric` coordinates *independent jobs* across supported execution surfaces. Free notebook compute is temporary, capacity is not guaranteed, and providers do not form one persistent GPU server. The project therefore keeps manifests, source bundles, checkpoints, and output metadata portable rather than assuming stable remote hosts.

> **Cost guarantee:** the project itself is free/open source and its scheduler defaults to a hard `$0.00` maximum cloud spend with no automatic paid fallback. This does not mean providers guarantee free capacity, storage, or uninterrupted execution. Trial credits are not treated as free recurring capacity. The policy is an application guard, not provider billing enforcement.

## Features

- Strict typed YAML manifests and jobsets with a hard zero-cost policy.
- Capability-based planning: `eligible`, `conditional`, `manual`, `incompatible`; no invented live availability.
- Providers: local, Kaggle (official CLI submit/status/output), Colab notebook export, Hugging Face ZeroGPU handoff, GitHub Actions (CPU), Lightning AI and Paperspace manual handoffs.
- SQLite WAL registry with migrations, leases/claims, attempts, events, idempotency, backups.
- Scheduler engine with retry/backoff, concurrency limits, and lifecycle validation.
- Checkpoint generations with SHA-256 verification/restore; artifact collection with integrity manifests.
- Build runners for Rust, CMake/Ninja C/C++, and resource-aware LLVM builds.
- `doctor`, `hardware`, `resources report`, health probes, structured/JSON logging.
- Hardened source/archive handling, secret redaction, no `shell=True`.
- Packaging (`py.typed`, wheel/sdist), pre-commit, and CI for lint, types, tests, security, packaging, Rust/C++/LLVM, GPU planning, artifacts, release.

## Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install gpu-fabric
```

From a checkout: `pip install -e '.[dev,kaggle]'`. See [`docs/INSTALLATION.md`](docs/INSTALLATION.md).

## Quick start

```bash
gpu-fabric init
gpu-fabric doctor
gpu-fabric hardware
gpu-fabric job validate jobs/gpu-training.yaml
gpu-fabric job plan jobs/gpu-training.yaml
```

Run locally only after reviewing the manifest:

```bash
gpu-fabric job run jobs/rust-build.yaml --provider local --confirm-local
gpu-fabric job list
gpu-fabric job logs <run-id>
```

Submit to Kaggle with an authenticated official CLI:

```bash
export KAGGLE_USERNAME="your-kaggle-username"
gpu-fabric job run jobs/gpu-training.yaml --provider kaggle
gpu-fabric job status <run-id> --refresh
gpu-fabric artifact pull <run-id>
```

Fan out independent jobs to one explicitly selected provider:

```bash
gpu-fabric jobset dispatch jobs/gpu-jobset.yaml --provider kaggle --max-parallel 2
```

Colab is manual/interactive:

```bash
gpu-fabric job export-colab jobs/gpu-training.yaml --output-dir .gpu-fabric/colab
```

More: [`docs/QUICKSTART.md`](docs/QUICKSTART.md) and [`docs/CLI.md`](docs/CLI.md).

## Job manifest

```yaml
schema_version: "1.0"
id: example-training
name: Example PyTorch training
kind: gpu-training
source_dir: .
command: ["python", "train.py"]
resources:
  accelerator: nvidia
  cpu_cores: 2
  memory_gb: 8
  minimum_vram_gb: 8
runtime:
  python: "3.11"
  pip_dependencies: ["torch", "transformers"]
execution:
  timeout_minutes: 180
  checkpoint_interval_minutes: 10
  retries: 1
outputs: ["checkpoints", "metrics.json", "training.log"]
artifact_store:
  backend: local
  required: false
policy:
  maximum_cost_usd: 0
  allow_interruptions: true
  require_checkpointing: true
```

Commands are argv arrays, never shell strings. Manifests and source are untrusted input.

## Provider reality

| Provider | Mode | Submit | Notes |
| --- | --- | --- | --- |
| Local | local | explicit `--confirm-local` | Uses this machine; driver/CUDA not managed. |
| Kaggle | submit | official CLI | Quota/GPU model provider-controlled; CPU/RAM are planning metadata. |
| Colab | manual notebook | none | Free runtimes prohibit SSH/remote-control/distributed workers. |
| Hugging Face ZeroGPU | manual Space | none | Availability/terms provider-controlled. |
| GitHub Actions | submit/export | `gh` or workflow | Hosted runners are CPU-only. |
| Lightning AI | manual handoff | none | Cost `UNKNOWN`; default policy rejects paid/unknown automatic paths. |
| Paperspace | manual handoff | none | Cost `UNKNOWN`; verify terms/quota. |

See [`docs/PROVIDERS.md`](docs/PROVIDERS.md) and [`docs/PROVIDER_SUPPORT.md`](docs/PROVIDER_SUPPORT.md).

## Explicit non-goals

- A permanently allocated free GPU VM, guaranteed SSH, or keep-alive service.
- Account rotation, quota bypass, disguised background workloads, or restricted-runtime remote control.
- Treating multiple notebook GPUs as one shared-memory GPU or auto-launching multi-node training.
- Automatic paid fallback or cross-provider failover.

True multi-node training requires independently confirmed networking, worker lifetime, and provider permission; it is not emulated here. See [`docs/DISTRIBUTED_EXECUTION.md`](docs/DISTRIBUTED_EXECUTION.md).

## Security and reliability

- Never commit Kaggle credentials, Hugging Face tokens, or cloud keys. Use provider secret stores; for Kaggle checkpoints use a Kaggle Secret named `HF_TOKEN` (or the configured name).
- Source bundles exclude VCS metadata, virtualenvs, build outputs, and common secret files; review the staged bundle before submitting.
- Outputs/checkpoints use SHA-256 manifests. A checksum is integrity, not a backup or signature.
- Remote working storage is ephemeral. Recovery works only for checkpoints persisted to a configured durable destination before interruption.
- Report vulnerabilities privately per [`SECURITY.md`](SECURITY.md); do not open public issues.

## Repository layout

```text
src/gpu_fabric/         CLI, schemas, scheduler, registry, providers, builds
src/gpu_fabric/worker/  Standalone Kaggle worker entrypoint
notebooks/              Kaggle/Colab templates
jobs/                   Example job and jobset manifests
config/                 Policy and provider defaults
.github/workflows/      CI, build, planning, packaging, release workflows
environments/           Ubuntu/PyTorch/Rust-LLVM setup notes
scripts/                Bootstrap, installers, benchmark, diagnostics
tests/                  Unit/CLI tests (provider calls mocked)
docs/                   Architecture, CLI, config, providers, builds, ops
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) · [Implementation status](docs/IMPLEMENTATION_STATUS.md) · [Roadmap](docs/ROADMAP.md)
- [Installation](docs/INSTALLATION.md) · [Quick start](docs/QUICKSTART.md) · [CLI](docs/CLI.md) · [Configuration](docs/CONFIGURATION.md)
- [Providers](docs/PROVIDERS.md) · [Support matrix](docs/PROVIDER_SUPPORT.md) · [GPU training](docs/GPU_TRAINING.md) · [Checkpoints](docs/CHECKPOINT_RECOVERY.md) · [Distributed execution](docs/DISTRIBUTED_EXECUTION.md) · [Scheduling](docs/JOB_SCHEDULING.md)
- [Ubuntu server](docs/UBUNTU_SERVER.md) · [Rust](docs/RUST_BUILD.md) · [C/C++](docs/CPP_BUILD.md) · [LLVM](docs/LLVM_BUILD.md)
- [Security](docs/SECURITY.md) · [Operations](docs/OPERATIONS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Development](docs/DEVELOPMENT.md) · [Production readiness](docs/PRODUCTION_READINESS.md)

## Development

```bash
pip install -e '.[dev,kaggle]'
make check        # ruff check + pytest
make typecheck    # mypy src/gpu_fabric
python -m build   # wheel + sdist
```

See [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

See [`LICENSE`](LICENSE).
