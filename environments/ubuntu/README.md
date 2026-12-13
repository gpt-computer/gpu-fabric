# Ubuntu worker environment

Run `bash scripts/bootstrap-ubuntu.sh` on a disposable development VM. The script installs a standard C/C++/Rust toolchain and a project virtual environment. It deliberately does not install NVIDIA drivers; use the provider's supported GPU image and CUDA driver stack.

For CI and large builds, prefer pinned toolchain versions in each project's own `rust-toolchain.toml`, CMake presets, and lockfiles. Keep build directories and compiler caches on the same worker when possible; ephemeral free workers should treat caches as opportunistic, not durable.
