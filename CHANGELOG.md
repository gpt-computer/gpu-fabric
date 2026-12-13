# Changelog

All notable changes are documented here. This project follows semantic versioning.

## 0.2.0 — Production hardening

### Added

- Provider capability model with truthful execution modes and fail-closed unsupported operations.
- Providers: local, Kaggle CLI, Colab notebook export, Hugging Face ZeroGPU handoff, GitHub Actions, Lightning AI, Paperspace.
- SQLite WAL registry with migrations, leases/claims, attempts, events, idempotency keys, stats, and backups.
- Scheduler engine with placement, retry/backoff, concurrency, and lifecycle validation.
- Jobset validate/plan/dispatch/status with bounded fan-out.
- Job create/validate/plan/run/status/list/logs/cancel/retry/export commands.
- Checkpoint generation store with manifests, verification, retention, and restore.
- Artifact managed store with size limits, SHA-256 manifests, and verification.
- Rust, CMake/C++, and resource-aware LLVM build runners with dry-run.
- `doctor`, `hardware` (detect/benchmark), `resources report`, health probes, structured JSON logging.
- Source validation, secret redaction, and hardened ZIP extraction against traversal/symlinks.
- Packaging metadata, `py.typed`, MANIFEST, pre-commit local hooks, bootstrap/install scripts.
- CI: lint, typecheck, tests (3.11–3.13) with coverage, security scans, packaging/wheel smoke, Rust/C++/LLVM builds, GPU planning, artifact publishing, release.
- Test suite (83+ tests) covering models/config, security, registry/scheduler, checkpoints/artifacts, builds, providers/workers, hardware, and CLI.

### Changed

- Version is now `0.2.0`.
- Registry default checkpoint storage is isolated (`root/store`) to prevent generation-listing corruption.
- Artifact registration copies source into the managed location.
- Local command execution passes only valid `subprocess.Popen` arguments.
- Documentation expanded across architecture, CLI, config, providers, builds, operations, and troubleshooting.

### Fixed

- Hardware vendor detection no longer misclassifies Apple silicon names containing "max" as Intel.
- Removed an invalid `check=False` keyword from `Popen` in the local provider.

### Known limitations

- Live Kaggle/Colab/Hugging Face/Lightning/Paperspace behavior requires credentials/hardware and is not validated in CI.
- No cross-provider failover, persistent free GPU server, or multi-node training.
- Provider quotas, terms, and free allowances are outside this project's control.

## 0.1.0 — Initial scaffold

- Typed, zero-cost job and jobset manifests.
- Provider-aware planning, bounded independent job fan-out, and SQLite run tracking.
- Kaggle CLI submission and output collection.
- Interactive Colab notebook export.
- Kaggle worker with CUDA/VRAM checks, bounded retries, and optional Hugging Face checkpoint persistence.
- Safe source bundling, archive extraction validation, Ubuntu toolchain bootstrap, and reusable GitHub workflows.
