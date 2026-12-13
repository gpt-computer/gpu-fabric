# GPU training

## Runtime checks

At job start capture Python, framework, CUDA runtime, driver, GPU model, and VRAM. Select wheels compatible with the actual runtime; a UI-selected GPU does not guarantee a specific device. `gpu-fabric hardware` and `doctor` report what is visible locally; the Kaggle worker writes `environment.json` in the output directory.

## Checkpoint design

Save:

- model state dict;
- optimizer and scheduler state;
- epoch/step and RNG state;
- configuration and dataset revision;
- metrics and software environment metadata.

Write to a temporary file and atomically rename when complete. Resume from the latest valid checkpoint. Write all durable outputs under `GPU_FABRIC_OUTPUT_DIR`.

## Durable storage

Remote filesystems are ephemeral. Kaggle outputs are retrievable after a completed run via `gpu-fabric artifact pull <run-id>`. To preserve checkpoints during/between sessions, set:

```yaml
artifact_store:
  backend: huggingface
  repo_id: your-user/private-checkpoints
  checkpoint_key: my-job-key
  required: false
```

Provide the token through a Kaggle Secret (`HF_TOKEN` by default). The worker restores the latest job-scoped snapshot before execution, publishes every `checkpoint_interval_minutes`, and publishes after exit. Optional failures warn; `required: true` makes them fatal. Your script must write checkpoints under `GPU_FABRIC_OUTPUT_DIR`.

The local checkpoint manager also supports numbered generations:

```bash
gpu-fabric checkpoint list <job-id>
gpu-fabric checkpoint verify <job-id>
gpu-fabric checkpoint restore <job-id> ./restored
```

## Parallel experiments

Prefer independent jobs (seeds, hyperparameters, folds, evaluation shards) over multi-node training. Give each a unique run ID and output prefix. Aggregate only after validating schema and checksums.

## Local GPU

Local execution uses whatever GPU is visible to the current process. It does not install CUDA/drivers. Verify with:

```bash
gpu-fabric hardware
gpu-fabric hardware benchmark
```
