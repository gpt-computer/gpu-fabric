# Checkpoint and recovery

## Model

A checkpoint is a job-scoped, numbered snapshot with a manifest of relative paths, sizes, and SHA-256 digests. Generation `N` is immutable; the manager writes to a temporary generation and promotes it after integrity checks.

Layout under the state directory:

```text
checkpoints/
  <job-id>/
    store/            default LocalCheckpointStorage root
      <generation>/   snapshot files
      manifest-<n>.json
```

The default storage root is `checkpoints/<job-id>/store`, separate from the job directory, so generation discovery is not polluted by duplicated copies.

## Local workflow

```bash
# after writing outputs under GPU_FABRIC_OUTPUT_DIR
gpu-fabric checkpoint list my-job
gpu-fabric checkpoint verify my-job
gpu-fabric checkpoint restore my-job ./restored
gpu-fabric checkpoint restore my-job ./restored --generation 2
```

Retention keeps the newest `checkpoint_retention` generations (policy). Cleanup removes empty job directories.

## Remote (Kaggle) workflow

Set `artifact_store.backend: huggingface`, a private `repo_id`, and optionally `checkpoint_key` and `required`. The worker:

1. restores the latest matching prefix before the first attempt;
2. publishes periodically at `checkpoint_interval_minutes`;
3. publishes once more after exit and before retries.

The token comes from a Kaggle Secret (`token_secret_name`, default `HF_TOKEN`) or the environment. It is never written to manifests or logs.

## Recovery rules

- Only persisted checkpoints survive runtime loss; `/kaggle/working` alone is not durable.
- The command must write state under `GPU_FABRIC_OUTPUT_DIR`.
- `required: true` turns missing token/publish/restore failures into fatal errors.
- Optional failures are warnings and do not fail a successful command.
- Verify checksums before relying on restored state; a checksum is integrity, not a backup.
- Test with a tiny checkpoint before large uploads; storage/bandwidth limits belong to the destination provider.
