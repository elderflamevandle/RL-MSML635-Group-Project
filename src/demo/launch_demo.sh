#!/usr/bin/env bash
set -euo pipefail
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
DEMO_PYTHON="${DEMO_PYTHON:-python}"
DEMO_PYTHON="$(command -v "$DEMO_PYTHON")"
exec "$DEMO_PYTHON" -u "$DEMO_DIR/server.py" "$@"
