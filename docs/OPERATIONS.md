# Operations

## Health and diagnostics

```bash
gpu-fabric doctor
gpu-fabric doctor --network
gpu-fabric hardware
gpu-fabric hardware benchmark
gpu-fabric resources report
gpu-fabric providers health
gpu-fabric --json doctor
```

`doctor` checks Python/dependencies, state storage, registry connectivity, provider readiness, hardware, and toolchains. Missing optional tools are warnings.

## State and backups

- State root: `.gpu-fabric` (override with `--state-dir`/`GPU_FABRIC_STATE_DIR`).
- Registry: SQLite WAL (`registry.sqlite3`); use the backup API (`RunRegistry.backup`) rather than copying live files.
- Checkpoints and artifacts have per-generation/run manifests with checksums.
- Keep state on durable storage for long-running or repeated dispatch.

## Run lifecycle

```bash
gpu-fabric job list
gpu-fabric job status <run-id> --refresh
gpu-fabric job logs <run-id> --tail 200
gpu-fabric job cancel <run-id>
gpu-fabric job retry <run-id>
```

Provider status refreshes are polling-based. A failed submission is recorded; it is never silently rerouted.

## Artifacts

```bash
gpu-fabric artifact pull <run-id> --output-dir ./out
gpu-fabric artifact list <run-id>
gpu-fabric artifact verify <run-id>
```

Verify checksums before consuming results. Collection is explicit for automated providers; manual providers require downloading from their UI.

## Capacity and quotas

Free/provider capacity is not guaranteed. Jobsets bound submit concurrency but do not reserve compute. Respect provider terms and quotas; the tool intentionally provides no bypass.

## Incident checklist

1. Stop further submissions (`job cancel`, stop `jobset dispatch`).
2. Preserve state/logs with secrets removed.
3. Rotate exposed credentials.
4. Verify artifacts/checkpoints before resuming.
5. Record provider status and timestamps for diagnosis.

## Logging

Use `--verbose` for diagnostics and `--log-json` for structured logs. `--quiet` suppresses informational output. JSON command output (`--json`) is suitable for automation.
