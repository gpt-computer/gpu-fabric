#!/usr/bin/env bash
# Collect read-only diagnostics for bug reports. No credentials are printed.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== gpu-fabric doctor =="
gpu-fabric doctor || true
echo
echo "== hardware =="
gpu-fabric hardware || true
echo
echo "== providers health =="
gpu-fabric providers health || true
echo
echo "== versions =="
python --version || true
gpu-fabric version || true
git rev-parse --short HEAD 2>/dev/null || true
echo
echo "Diagnostics complete. Review output before sharing; no tokens are read."
