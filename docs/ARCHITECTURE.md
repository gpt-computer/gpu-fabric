# Architecture

## Principle

The control plane is durable; provider runtimes are disposable. `gpu-fabric` stores declarative manifests, tracks runs in local SQLite, submits only through documented provider interfaces, and treats all remote capacity as dynamic and non-guaranteed.

## Layers

```text
cli.py                  Typer commands, JSON/text rendering, exit codes
config/models/security  Strict schemas, policy, validation, archive safety
scheduler/              placement, retry, concurrency, lifecycle engine
providers/              truthful capability adapters
registry/               SQLite WAL registry: runs, leases, attempts, events
workers/ + worker/      generic runtime + standalone Kaggle entrypoint
checkpoint/ artifacts/  generation store, integrity, recovery, collection
build/                  Rust, CMake/C++, LLVM command construction
observability/          health, metrics, diagnostics
utils/                  filesystem, subprocess, platform helpers
```

## Data flow

1. A manifest (`JobSpec`/`JobSetSpec`) is parsed with `extra="forbid"`, path containment, and command validation.
2. `job plan` asks provider adapters for `Capabilities` and produces `eligible|conditional|manual|incompatible`.
3. `job run` creates a registry run, stages a provider-specific bundle, submits, and records attempts/events.
4. Provider status is mapped to local states; transient failures may be retried by policy.
5. Outputs are collected with SHA-256 manifests; checkpoints are stored as numbered generations.

## State model

`pending -> queued -> submitted -> running -> completed|failed|interrupted|cancelled`

Transitions are validated in `constants.py`. The registry stores `state`, `provider`, external handle, manifest snapshot, attempts, idempotency keys, and event history. `job status --refresh` maps provider responses to coarse local state; it is polling, not a real-time event stream.

## Registry durability

- SQLite with WAL, foreign keys, schema migrations (`registry/migrations.py`).
- Lease/claim APIs support multiple concurrent dispatchers without double-claiming.
- Idempotency keys let callers safely repeat submissions.
- Attempts and events are append-only for auditability; backups use SQLite's backup API.

## Scheduling semantics

- `eligible`: adapter capabilities satisfy the job; local execution still needs `--confirm-local`.
- `conditional`: submission is possible but account quota/live capacity is provider-controlled.
- `manual`: a user must operate the provider UI.
- `incompatible`: declared requirements cannot be expressed.

`jobset dispatch` is bounded fan-out of independent jobs to one explicitly selected provider. It is not a persistent queue, cross-provider failover, or distributed all-reduce launcher.

## Recovery

Remote working storage is ephemeral. Recovery requires a checkpoint persisted outside the runtime before interruption. The Kaggle worker restores the latest job-scoped snapshot, publishes every `checkpoint_interval_minutes`, and publishes after exit. Optional failures warn unless `artifact_store.required: true`. Commands must write to `GPU_FABRIC_OUTPUT_DIR`.

## Trust boundaries

- Manifests and source are untrusted input: strict parsing, symlink/path containment, archive member checks, SHA-256 integrity.
- Provider CLIs are trusted executables invoked as argv arrays; no `shell=True`.
- Credentials come only from provider mechanisms/environment/Kaggle Secrets, never manifests or logs.
- The zero-cost policy is an application guard, not provider billing enforcement.

## Extensibility

Add a provider by implementing `ProviderAdapter` (`providers/base.py`), returning truthful `Capabilities`, using only documented APIs, and defaulting unsupported operations to `UnsupportedOperation`. Register it in `providers/registry.py` and add tests.
