# Provider integration and limitations

Providers are capability adapters, never a single persistent cluster. Live capacity, quotas, and free-tier terms are controlled by each provider and can change.

## Kaggle (automated submit)

Uses the official CLI kernel workflow: stage a folder with `kernel-metadata.json`, `kaggle kernels push`, `kaggle kernels status`, `kaggle kernels output`.

Prerequisites:

1. `pip install 'gpu-fabric[kaggle]'`.
2. Authenticate the Kaggle CLI using its current supported credential method.
3. Set `KAGGLE_USERNAME` or `kaggle.username` in the manifest.
4. Review the staged bundle under `.gpu-fabric/staging/`.

Accelerator availability and quota are account/provider controlled. The planner reports conditional eligibility, not a particular GPU. The worker verifies detected VRAM and exits cleanly if requirements are not met. CPU/RAM fields are planning metadata, not exact reservations. Default NVIDIA shape is T4 unless `kaggle.accelerator` is set.

## Google Colab (manual notebook)

`job export-colab` writes an `.ipynb` plus source bundle. Open it in Colab, select an allowed runtime, upload the bundle, and run cells interactively.

Free managed runtimes prohibit SSH/remote control and distributed workers. This adapter implements no headless dispatch, persistent SSH, keep-alive, or background worker registration.

## Local (explicit opt-in)

Requires `--confirm-local`. Executes the manifest argv array with `shell=False`, applies a timeout, and exports `GPU_FABRIC_OUTPUT_DIR` / `GPU_FABRIC_JOB_ID`. Captures logs and artifacts under the state directory.

## Hugging Face ZeroGPU (manual)

`prepare_job` produces a Space-style handoff (`job.json`, app template) with capability warnings. ZeroGPU availability, quotas, and terms are controlled by Hugging Face. No inference endpoint or remote-submit API is assumed.

## GitHub Actions (CPU only)

`job export-github-actions` renders a workflow, or the adapter can dispatch with the `gh` CLI when configured. Hosted runners provide CPU, not GPUs. Cancellation/collection use documented `gh` commands or the Actions UI; the adapter fails closed where unsupported.

## Lightning AI / Paperspace (manual handoff)

Both produce a deterministic staged handoff and manual status. Cost model is `UNKNOWN`; the default zero-cost policy rejects paid/unknown automatic paths. Verify current terms, credits, and GPU availability yourself.

## Extending providers

Implement `ProviderAdapter` (`providers/base.py`). Adapters must:

- declare CPU/GPU support, execution mode, and truthful capabilities;
- use only documented provider interfaces;
- reject unsupported or paid execution paths;
- never read credentials from manifests;
- return an external ID and useful diagnostics;
- default unsupported operations to `UnsupportedOperation`.

Do not add account rotation, quota circumvention, SSH tunnels into restricted runtimes, or mechanisms intended to defeat provider policy.
