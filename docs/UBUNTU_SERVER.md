# Ubuntu server setup

`scripts/bootstrap-ubuntu.sh` is an idempotent developer-toolchain bootstrap for Ubuntu/Debian. It installs build essentials, clang/LLVM, CMake/Ninja, ccache, git-lfs, Python, and common native dependencies, then installs Rust and a Python virtualenv. It deliberately **does not** install proprietary NVIDIA drivers.

## Usage

```bash
sudo apt-get update
bash scripts/bootstrap-ubuntu.sh
source "$HOME/.venvs/gpu-fabric/bin/activate"
gpu-fabric doctor
gpu-fabric hardware
```

Environment overrides: `PYTHON_BIN` (default `python3`), `GPU_FABRIC_EXTRAS` (default `dev`), `VENV_PATH` (default `~/.venvs/gpu-fabric`).

## GPU host notes

- Use the provider's supported GPU image/runtime when possible; driver installation is host-specific.
- Verify with `nvidia-smi` and `gpu-fabric hardware`.
- Do not run untrusted manifests. Review commands and source first.
- For headless servers, keep state on durable storage and set `--state-dir` accordingly.

## Minimal versus GPU host

A CPU-only CI/build host needs no CUDA. A GPU host additionally needs a compatible driver/CUDA runtime for the framework you use; `gpu-fabric` does not install or manage drivers. The Kaggle worker relies on the provider image's CUDA stack.

## macOS

Use `scripts/bootstrap-macos.sh` (Homebrew-based) instead. See [`INSTALLATION.md`](INSTALLATION.md).
