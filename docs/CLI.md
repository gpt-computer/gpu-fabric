# CLI reference

Global options come before the command:

```text
--state-dir PATH     State root (env GPU_FABRIC_STATE_DIR; default .gpu-fabric)
--json/--no-json     Machine-readable output
--quiet/-q           Suppress informational output
--verbose/-v         Verbose diagnostics
--log-json           Structured logs
--config PATH        Optional Settings YAML
```

## Top level

| Command | Purpose |
| --- | --- |
| `version` | Print package version. |
| `init` | Create state/config directories and starter files. |
| `doctor [--network]` | Inspect Python, dependencies, storage, registry, providers, hardware, toolchains. |
| `hardware [detect\|benchmark]` | Detect CPU/GPU/CUDA or run a small benchmark. |
| `check-policy` | Print the enforced zero-cost policy. |
| `resources report` | Report CPU/GPU, disk, registry, and provider state. |
| `providers list` | List provider execution modes/capabilities. |
| `providers health [name]` | Non-destructive provider readiness checks. |
| `providers inspect <name>` | Detailed capabilities. |

## Jobs

| Command | Purpose |
| --- | --- |
| `job create --id ID --command "..."` | Write a validated starter manifest. |
| `job validate <manifest>` | Strict schema/path/policy validation. |
| `job plan <manifest> [--provider]` | Capability plan; no remote availability implied. |
| `job run <manifest> --provider <p> [--confirm-local] [--idempotency-key]` | Submit to Kaggle or run locally. |
| `job status <run-id> [--refresh]` | Local state, optionally refreshed from provider. |
| `job list` | Locally registered runs. |
| `job logs <run-id>` | Captured local logs. |
| `job cancel <run-id>` | Cancel a queued/active run locally. |
| `job retry <run-id> [--manifest] [--provider] [--confirm-local]` | Retry as a new run. |
| `job export-colab <manifest> [--output-dir]` | Notebook + source bundle for manual Colab use. |
| `job export-github-actions <manifest> [--output-dir]` | Render a CPU-compatible Actions workflow. |

## Jobsets

`jobset validate|plan|dispatch|status <manifest>`; `dispatch` requires `--provider` and optionally `--max-parallel N` (1–64). Dispatch is bounded fan-out of independent jobs to a single explicitly selected provider.

## Artifacts

| Command | Purpose |
| --- | --- |
| `artifact list <run-id>` | Files recorded for a run. |
| `artifact pull <run-id> [--output-dir]` | Download outputs from a completed provider run. |
| `artifact verify <run-id>` | Verify recorded SHA-256 values and sizes. |

## Checkpoints

| Command | Purpose |
| --- | --- |
| `checkpoint list [job-id]` | List generations (latest first). |
| `checkpoint verify <job-id> [--generation]` | Verify checksums/sizes. |
| `checkpoint restore <job-id> <destination> [--generation]` | Restore a verified generation. |

## Builds

| Command | Purpose |
| --- | --- |
| `build rust [-C DIR] [--command build\|check\|test\|clippy\|fmt] [--release/--debug] [--feature F] [--target T] [--sccache] [--dry-run]` | Cargo workflows. |
| `build cpp [-S SRC] [-B DIR] [--build-type] [--target] [--compiler] [--sanitizer] [--ccache] [--test] [--parallel N] [--dry-run]` | CMake + Ninja. |
| `build llvm [-S SRC] [-B DIR] [--profile minimal\|clang-lld\|full] [--version] [--revision] [--jobs N] [--clone/--configure/--build/--test/--package] [--dry-run]` | Resource-aware LLVM build. |

All build commands support `--dry-run` and bounded `--timeout-minutes`.

## Exit codes

- `0` success.
- `1` validation/config/runtime failure.
- `2` CLI usage error (Typer).
- `124` timeout (worker convention).
- Provider/transport failures are reported as non-zero and recorded in the registry when a run exists.
