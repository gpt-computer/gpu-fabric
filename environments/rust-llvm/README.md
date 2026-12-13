# Rust / LLVM build notes

- Pin Rust with `rust-toolchain.toml` and commit `Cargo.lock` for applications.
- Prefer `cargo build --locked` and `cargo test --locked`.
- Use `sccache` for Rust and `ccache` for C/C++ where cache storage is permitted.
- Build LLVM with explicit CMake presets and Ninja; use separate build directories per compiler/configuration/target.
- Do not share native build caches between incompatible OS/architecture/toolchain combinations.
- GitHub-hosted runner time and workspace size remain bounded; split LLVM into deterministic build/test jobs when needed.
