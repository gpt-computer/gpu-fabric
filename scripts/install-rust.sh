#!/usr/bin/env bash
# Idempotent Rust toolchain installation without shell profile edits.
set -Eeuo pipefail

TOOLCHAIN="${RUST_TOOLCHAIN:-stable}"

if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain "$TOOLCHAIN"
fi

# shellcheck disable=SC1091
source "${CARGO_HOME:-$HOME/.cargo}/env"

rustup toolchain install "$TOOLCHAIN" --profile minimal
rustup component add --toolchain "$TOOLCHAIN" rustfmt clippy
rustc --version
cargo --version
