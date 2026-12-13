#!/usr/bin/env bash
# Idempotent LLVM/Clang toolchain installation for Ubuntu and macOS.
set -Eeuo pipefail

if [[ "$(uname -s)" == "Darwin" ]]; then
  if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is required on macOS. Install it from https://brew.sh and rerun." >&2
    exit 1
  fi
  brew list llvm >/dev/null 2>&1 || brew install llvm cmake ninja
else
  if [[ "${EUID}" -eq 0 ]]; then SUDO=""; else SUDO="sudo"; fi
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO apt-get update
    $SUDO apt-get install -y --no-install-recommends \
      clang clang-format clang-tidy lld llvm llvm-dev cmake ninja-build libedit-dev libffi-dev libxml2-dev libzstd-dev zlib1g-dev
  else
    echo "Unsupported Linux distribution: install clang, lld, llvm-dev, cmake, and ninja manually." >&2
    exit 1
  fi
fi

if command -v llvm-config >/dev/null 2>&1; then
  llvm-config --version
else
  echo "LLVM installed, but llvm-config is not on PATH. Add the toolchain bin directory to PATH." >&2
fi
