# Configuration

Configuration is layered: built-in defaults → optional `--config` Settings YAML → environment variables → CLI flags. Job manifests are separate and always validated strictly.

## State directory

Default `.gpu-fabric/` (override with `--state-dir` or `GPU_FABRIC_STATE_DIR`). Subdirectories include:

```text
registry.sqlite3   SQLite WAL registry
runs/              per-run logs/state
checkpoints/       managed checkpoint store
artifacts/         managed artifact store and manifests
staging/           Kaggle/Colab bundles
config/            default config/policy/providers copies
```

## Policy (`config/policy.yaml`)

```yaml
policy:
  maximum_cost_usd: 0
  automatic_paid_fallback: false
  require_checkpointing_for_long_jobs: true
  allow_unknown_provider_cost: false
  long_job_threshold_minutes: 60
  maximum_execution_minutes: 720
  maximum_worker_concurrency: 4
  maximum_memory_gb: 2048
  maximum_retries: 3
  artifact_limit_bytes: 524288000
  checkpoint_retention: 3
  allowed_providers: []
  allow_network: true
```

Notes:

- Unknown fields are rejected (`extra="forbid"`).
- `maximum_cost_usd` must be zero for the default zero-cash guarantee.
- `allowed_providers: []` means no provider-name restriction; a populated list restricts selection.
- Environment overrides currently cover `GPU_FABRIC_STATE_DIR`, `GPU_FABRIC_LOG_LEVEL`, `GPU_FABRIC_JSON_LOGS`, and `GPU_FABRIC_DATABASE`.

## Providers (`config/providers.yaml`)

`config/providers.yaml` is loaded at startup and controls which providers are enabled. Provider entries are capability declarations, not credentials. Execution modes:

| Mode | Meaning |
| --- | --- |
| `local` | Runs on this machine after explicit confirmation. |
| `submit` | Automated submission through a supported CLI (Kaggle). |
| `manual` | User-operated workflow (Colab, Hugging Face ZeroGPU, Lightning, Paperspace). |

Each provider entry supports an `enabled` flag. A provider with `enabled: false` cannot be selected for job submission or planning. When `config/providers.yaml` is absent, all providers are enabled.

See [`PROVIDERS.md`](PROVIDERS.md) and [`PROVIDER_SUPPORT.md`](PROVIDER_SUPPORT.md).

## Job manifests

Strict Pydantic schema. Key fields:

```yaml
schema_version: "1.0"
id: example
name: Example
kind: gpu-training
source_dir: .
command: ["python", "train.py"]
resources:
  accelerator: nvidia        # none | nvidia | amd | intel | apple | any
  cpu_cores: 2
  memory_gb: 8
  minimum_vram_gb: 8
runtime:
  python: "3.11"
  pip_dependencies: ["torch"]
execution:
  timeout_minutes: 180
  checkpoint_interval_minutes: 10
  retries: 1
outputs: ["checkpoints", "metrics.json"]
artifact_store:
  backend: local             # local | huggingface | none
  required: false
policy:
  maximum_cost_usd: 0
  allow_interruptions: true
  require_checkpointing: true
```

- `source_dir` is resolved relative to the manifest; validation rejects paths outside the repository/workspace root and symlink escapes.
- Shell metacharacters in commands are rejected where a shell would be implied; commands are argv arrays.
- Secrets belong in provider secrets/environment, never in manifests or YAML config.

## Jobsets

```yaml
schema_version: "1.0"
id: example-set
jobs:
  - jobs/a.yaml
  - jobs/b.yaml
max_parallel: 2
```

Relative job paths resolve against the jobset file. Each job is independently validated and tracked.
