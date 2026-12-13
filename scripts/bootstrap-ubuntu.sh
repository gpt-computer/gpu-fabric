#!/usr/bin/env bash
# Idempotent Ubuntu/Debian developer toolchain bootstrap.
# This script deliberately does not install proprietary NVIDIA drivers; use the
# provider's supported GPU image/runtime and verify CUDA availability separately.
set -Eeuo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This script is for Ubuntu/Debian. Use scripts/bootstrap-macos.sh on macOS." >&2
  exit 1
fi

if [[ "${EUID}" -eq 0 ]]; then SUDO=""; else SUDO="sudo"; fi

if command -v apt-get >/dev/null 2>&1; then
  $SUDO apt-get update
  $SUDO apt-get install -y --no-install-recommends \
    build-essential clang clang-format clang-tidy lld llvm llvm-dev \
    cmake ninja-build pkg-config ccache git git-lfs curl ca-certificates \
    jq unzip zip zstd xz-utils python3 python3-venv python3-pip python3-dev \
    libedit-dev libffi-dev libxml2-dev libzstd-dev zlib1g-dev libcurl4-openssl-dev
else
  echo "apt-get not found; install the C/C++/LLVM/Python prerequisites manually." >&2
  exit 1
fi

if command -v git-lfs >/dev/null 2>&1; then
  git lfs install --skip-repo || true
fi

bash "$(dirname "$0")/install-rust.sh"
PYTHON_BIN="${PYTHON_BIN:-python3}" bash "$(dirname "$0")/install-python.sh"

cat <<'EOF'
Bootstrap completed.
Activate the Python environment:
  source "$HOME/.venvs/gpu-fabric/bin/activate"
Check hardware:
  gpu-fabric hardware
EOF
