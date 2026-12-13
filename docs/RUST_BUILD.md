# Rust build worker

`gpu-fabric build rust` wraps Cargo for local or CI builds. It never uses a shell and supports dry-run command inspection.

```bash
gpu-fabric build rust -C examples/rust-starter --command build --release
gpu-fabric build rust -C examples/rust-starter --command test --feature serde
gpu-fabric build rust -C examples/rust-starter --command clippy
gpu-fabric build rust -C examples/rust-starter --command fmt
gpu-fabric build rust -C . --target x86_64-unknown-linux-gnu --sccache --dry-run
```

## Behaviour

- Uses `cargo --locked` by default (no dependency drift).
- `build|test|clippy` add `--release` unless `--debug`.
- Optional `RUSTC_WRAPPER=sccache` when available.
- `rustup toolchain install <toolchain>` is attempted when rustup exists.
- Bounded by `--timeout-minutes` (default 60).
- `--dry-run` prints the resolved argv without executing.

## Setup

```bash
scripts/install-rust.sh
# or
rustup toolchain install stable
rustup component add rustfmt clippy
```

Target availability is platform-specific. `RUST_TARGETS` marks targets as tested only when actually exercised; do not assume cross-compilation works without the target's linker/toolchain.

## CI

`.github/workflows/rust-build.yml` and `reusable-rust-build.yml` build on Linux, Windows, and Intel macOS using `rustup` plus `actions/cache` (no third-party Rust actions). Standard GitHub-hosted runners are CPU-only.
