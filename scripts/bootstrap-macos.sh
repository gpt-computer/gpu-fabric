#!/usr/bin/env bash
# Idempotent macOS bootstrap for local development.
set -Eeuo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This script is for macOS. Use scripts/bootstrap-ubuntu.sh on Ubuntu." >&2
  exit 1
fi

if ! xcode-select -p >/dev/null 2>&1; then
  echo "Installing Xcode command line tools..."
  xcode-select --install || true
  echo "Rerun this script after the command line tools finish installing." >&2
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it from https://brew.sh and rerun." >&2
  exit 1
fi

brew list python >/dev/null 2>&1 || brew install python
brew list cmake >/dev/null 2>&1 || brew install cmake ninja pkg-config ccache
brew list llvm >/dev/null 2>&1 || brew install llvm

bash "$(dirname "$0")/install-rust.sh"
PYTHON_BIN="${PYTHON_BIN:-$(brew --prefix)/bin/python3}" bash "$(dirname "$0")/install-python.sh"

cat <<'EOF'
macOS bootstrap completed.
Note: Apple Silicon and Intel Macs are CPU development targets only in this
repository. They do not provide NVIDIA CUDA GPUs for training workloads.
EOF
