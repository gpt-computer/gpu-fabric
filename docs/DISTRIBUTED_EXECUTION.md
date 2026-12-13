# Distributed execution

## What this project does

`gpu-fabric` distributes **independent jobs**, not a single training graph. Jobsets fan out separate manifests to one explicitly selected provider with bounded submit concurrency. Each job has its own run, registry row, attempts, logs, and artifacts.

```bash
gpu-fabric jobset dispatch jobs/gpu-jobset.yaml --provider kaggle --max-parallel 2
```

## What it does not do

- No shared-memory multi-GPU across notebook sessions.
- No automatic multi-node `torch.distributed` / NCCL setup.
- No cross-provider queue, auto-failover, or work stealing.
- No SSH/keep-alive workers on runtimes whose terms prohibit them.
- No guarantee of simultaneous capacity even when `--max-parallel` is set.

## Suitable patterns

- Hyperparameter/seed sweeps where each job is independent.
- Per-fold or per-shard evaluation that writes separate outputs.
- CPU build/test fan-out on local machines or GitHub Actions.
- Checkpointed jobs that can resume after interruption.

## Coordination

Aggregate results only after collection and checksum verification:

```bash
gpu-fabric job list
gpu-fabric artifact pull <run-id> --output-dir results/<run-id>
gpu-fabric artifact verify <run-id>
```

Use unique `checkpoint_key` values for concurrent runs sharing a Hub repo. Do not assume a stable hostname, IP, or persistent filesystem across sessions.

## True multi-node training

If you need it, you must independently confirm: provider permission, compatible networking/interconnect, coordinated process launch, shared or sharded data access, worker lifetime, and failure semantics. Those are outside this project's supported guarantees and are not emulated.
