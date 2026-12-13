# PyTorch worker notes

Install the PyTorch build appropriate to the runtime image and CUDA driver. Do not hard-code a CUDA build based only on a provider's advertised GPU name. Verify `torch.cuda.is_available()` and record the driver, GPU model, VRAM, Python, and PyTorch versions before training.

Keep checkpoint writes atomic: save to a temporary path and rename after a successful write. Persist checkpoints outside the notebook's ephemeral working directory before the runtime is terminated.
