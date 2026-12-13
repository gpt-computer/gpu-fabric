# Quick start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,kaggle]'
gpu-fabric init
gpu-fabric doctor
gpu-fabric hardware
```

`init` creates `.gpu-fabric/` (state, registry, runs, checkpoints, artifacts, staging) and a starter `config/policy.yaml`/`config/providers.yaml` if missing. It is safe to re-run.

## Validate and plan

```bash
gpu-fabric job validate jobs/gpu-training.yaml
gpu-fabric job plan jobs/gpu-training.yaml
gpu-fabric --json job plan jobs/gpu-training.yaml --provider kaggle
```

Planning is capability-based. It reports whether a provider can express a job and whether submission is automated, manual, or local. It cannot observe live queue depth, account quota, or guaranteed GPU availability.

## Run locally (explicit opt-in)

```bash
gpu-fabric job run jobs/rust-build.yaml --provider local --confirm-local
gpu-fabric job list
gpu-fabric job logs <run-id>
```

A manifest command is executable code. Review it first. Commands are executed as argument arrays, never through `shell=True`.

## Submit to Kaggle

```bash
export KAGGLE_USERNAME="your-kaggle-username"
gpu-fabric job run jobs/gpu-training.yaml --provider kaggle
gpu-fabric job status <run-id> --refresh
gpu-fabric artifact pull <run-id>
```

The CLI stages a self-contained kernel (source bundle, worker, metadata), pushes it with `kaggle kernels push`, and records the run in SQLite. Quota and accelerator availability are not guaranteed.

## Fan out independent jobs

```bash
gpu-fabric jobset validate jobs/gpu-jobset.yaml
gpu-fabric jobset plan jobs/gpu-jobset.yaml
gpu-fabric jobset dispatch jobs/gpu-jobset.yaml --provider kaggle --max-parallel 2
gpu-fabric jobset status jobs/gpu-jobset.yaml
```

This is bounded fan-out to one explicitly selected provider, not a persistent multi-provider queue or distributed training launcher.

## Colab (manual)

```bash
gpu-fabric job export-colab jobs/gpu-training.yaml --output-dir .gpu-fabric/colab
```

Upload the generated `.ipynb` to Colab, choose a GPU runtime in the UI, and provide the matching bundle when prompted. Free Colab runtimes prohibit SSH/remote-control and distributed workers; this workflow is notebook-first and user-operated.

## Zero-cost policy

```bash
gpu-fabric check-policy
```

Default: maximum spend `$0.00`, no automatic paid fallback, unknown provider cost is rejected. The policy is an application guard, not a substitute for provider billing controls or terms.
