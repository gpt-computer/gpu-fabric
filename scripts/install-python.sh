#!/usr/bin/env bash
# Idempotent Python environment bootstrap for gpu-fabric.
set -Eeuo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_PATH="${VENV_PATH:-$HOME/.venvs/gpu-fabric}"
EXTRAS="${GPU_FABRIC_EXTRAS:-dev}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python interpreter '$PYTHON_BIN' was not found." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "gpu-fabric requires Python 3.11 or newer." >&2
  exit 1
fi

if [[ ! -x "$VENV_PATH/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_PATH"
fi

"$VENV_PATH/bin/python" -m pip install --upgrade pip
"$VENV_PATH/bin/python" -m pip install -e ".[$EXTRAS]"

cat <<EOF
Python environment ready: $VENV_PATH
Activate it with:
  source "$VENV_PATH/bin/activate"
EOF
