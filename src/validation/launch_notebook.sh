#!/bin/bash
set -euo pipefail
VALIDATION_DIR="$(cd "$(dirname "$0")" && pwd)"
# Use the active environment, or explicitly set VALIDATION_PYTHON to its interpreter.
VALIDATION_PYTHON="${VALIDATION_PYTHON:-python3}"
VALIDATION_PYTHON="$("$VALIDATION_PYTHON" -c 'import sys; print(sys.executable)')"
export JUPYTER_PATH="$VALIDATION_DIR/.jupyter/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
export JUPYTER_CONFIG_DIR="$VALIDATION_DIR/.jupyter/config"
export JUPYTER_DATA_DIR="$VALIDATION_DIR/.jupyter/data"
export JUPYTER_RUNTIME_DIR="$VALIDATION_DIR/.jupyter/runtime"
export IPYTHONDIR="$VALIDATION_DIR/.jupyter/ipython"
"$VALIDATION_PYTHON" -m ipykernel install --prefix "$VALIDATION_DIR/.jupyter" --name python3 --display-name "Validation (Python)"
cd "$VALIDATION_DIR"
exec "$VALIDATION_PYTHON" -m jupyterlab "$VALIDATION_DIR/Validate_Models.ipynb" \
  --ServerApp.root_dir="$VALIDATION_DIR" --ServerApp.ip=127.0.0.1 "$@"
