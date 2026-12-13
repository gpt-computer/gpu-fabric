# Rust, C/C++, and LLVM build workers

GPU resources are not the primary constraint for compiler workloads. Use CPU CI runners and interactive development environments for compilation; reserve GPU notebooks for training and inference.

## Rust

- Pin toolchain in `rust-toolchain.toml` where practical.
- Commit `Cargo.lock` for applications and use `cargo --locked`.
- Run `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, and `cargo test --locked` in separate or combined CI lanes.
- Use `sccache` only where cache storage and authentication comply with provider rules.

## C/C++ and LLVM

- Use CMake presets and Ninja.
- Record compiler version, target triple, build type, feature flags, and CMake cache options.
- Separate LLVM build directories by OS, architecture, compiler, and configuration.
- Keep a clean configure/build lane as well as an incremental lane.

## Cross-platform

GitHub Actions reusable workflows can centralize deterministic job logic. Build/test Linux, macOS, and Windows separately on their native runner types. Do not claim that a Linux cross-compilation verifies native macOS behavior. Standard GitHub-hosted runner minutes and storage remain subject to plan and repository eligibility.
