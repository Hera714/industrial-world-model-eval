#!/usr/bin/env bash
# Validate saved metrics only. Never starts BOPTEST or training.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$SCRIPT_DIR/reproduce_results.py" "$@"
