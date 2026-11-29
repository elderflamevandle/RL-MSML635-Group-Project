#!/usr/bin/env bash
# Reproducible environment setup via uv. Works the same on Windows (Git Bash),
# macOS and Linux: uv reads .python-version, downloads CPython 3.12 if the
# machine does not have it, and installs the exact versions pinned in uv.lock.
#
# Usage:
#     bash scripts/setup_uv.sh            # project + [dev] (tests, ruff, mypy)
#     EXTRAS="dev,train" bash scripts/setup_uv.sh   # + vLLM/accelerate/peft/wandb (Linux GPU box)
#
# This script is a convenience wrapper. The canonical command is one line:
#     uv sync --extra dev
#
# For the legacy pip/venv path see scripts/setup_venv.sh (laptop) or
# scripts/setup_env.sh (GPU server + verl).

set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

EXTRAS="${EXTRAS:-dev}"

# ---- 1. uv present? --------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found on PATH."
    echo
    echo "Install it (no Python needed - uv is a standalone binary):"
    echo "  macOS/Linux:  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "  Windows:      powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\""
    echo
    echo "Then re-run: bash scripts/setup_uv.sh"
    exit 2
fi
echo "[1/3] $(uv --version)"

# ---- 2. sync ---------------------------------------------------------
# --frozen: install exactly what uv.lock says and fail if the lock is stale,
# rather than silently re-resolving. That is what makes this reproducible.
echo "[2/3] Syncing .venv from uv.lock (extras: $EXTRAS)..."
EXTRA_ARGS=()
IFS=',' read -ra _extras <<< "$EXTRAS"
for e in "${_extras[@]}"; do
    [[ -n "$e" ]] && EXTRA_ARGS+=(--extra "$e")
done

if ! uv sync --frozen "${EXTRA_ARGS[@]}"; then
    echo
    echo "Sync failed. If the error mentions the lockfile being out of date,"
    echo "someone edited pyproject.toml without re-locking. Fix with:"
    echo "    uv lock && git add uv.lock"
    exit 1
fi

# ---- 3. verify -------------------------------------------------------
echo "[3/3] Verifying..."
uv run python -c "
import sys, platform
import torch, transformers, datasets
print(f'python:      {sys.version.split()[0]}  ({platform.system()} {platform.machine()})')
print(f'torch:       {torch.__version__}')
print(f'transformers:{transformers.__version__}')
print(f'datasets:    {datasets.__version__}')
print(f'cuda avail:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'device:      {torch.cuda.get_device_name(0)}')
    print(f'VRAM:        {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('note:        CPU-only torch. Fine for tests; training needs a CUDA box.')
import src  # proves the project itself is installed, not just its deps
print('src package: importable')
"

echo
echo "Done. Run commands through uv - no activation needed:"
echo "    uv run pytest -q"
echo "    uv run python scripts/local_sanity.py --n 3 --device cuda"
echo
echo "Or activate the env the old way if you prefer:"
echo "    source .venv/Scripts/activate   # Git Bash on Windows"
echo "    source .venv/bin/activate       # macOS/Linux"
