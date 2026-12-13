# Implementation status

## Implemented and tested

- Strict Pydantic manifests (`JobSpec`, `JobSetSpec`, `ResourcePolicy`, priorities/tags/resources).
- Zero-cost policy enforcement; unknown provider cost rejected; no automatic paid fallback.
- Capability-based provider planning with `eligible|conditional|manual|incompatible`.
- Providers: local, Kaggle CLI (submit/status/output), Colab notebook export, Hugging Face ZeroGPU handoff, GitHub Actions workflow export, Lightning AI handoff, Paperspace handoff.
- SQLite registry (WAL, migrations, leases/claims, attempts, events, idempotency, stats, backup).
- Scheduler engine with placement, retry/backoff, concurrency, queue policies.
- Jobsets: validate/plan/dispatch/status with bounded parallelism.
- Jobs: create/validate/plan/run/status/list/logs/cancel/retry/export.
- Checkpoints: numbered generations, manifests, checksum verification, restore, retention.
- Artifacts: managed copy, size limits, SHA-256 manifests, verification.
- Builds: Rust (build/check/test/clippy/fmt), CMake/Ninja C/C++, LLVM profiles.
- Observability: doctor, health probes, metrics, diagnostics, resources report.
- Security: secret redaction, command validation, ZIP path/symlink protections, policy parsing.
- Packaging: `py.typed`, hatchling wheel/sdist, extras, MANIFEST, pre-commit (local hooks).
- CI: lint, typecheck, tests (3.11–3.13), security (bandit, pip-audit, dependency review), package build/wheel smoke, Rust/C++/LLVM build jobs, GPU plan, artifact publish, release.
- Tests: 83+ unit/CLI tests, coverage gate ≥80% (current 86.9%).

## Requires credentials or hardware (not validated in CI)

- Live Kaggle submission, quota, GPU model availability, output download.
- Colab interactive execution and GPU runtime behavior.
- Hugging Face ZeroGPU, Lightning AI, Paperspace manual handoffs.
- Real CUDA/NVIDIA detection (code paths unit-tested with fakes).
- GPU performance/benchmark numbers vary by hardware.

These are documented as manual/conditional and fail closed; CI mocks provider calls and never consumes personal quotas.

## Known constraints

- No persistent free GPU server, SSH service, keep-alive, or account/quota circumvention.
- No cross-provider automatic failover or multi-node distributed training.
- Kaggle CPU/RAM requests are planning metadata, not exact reservations.
- Provider terms, free allowances, and storage limits can change; verify before use.
- Application-level `$0` policy does not replace provider billing controls.
