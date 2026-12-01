#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Compatibility entry point: compile-only benchmark now includes all lightweight runtime variants.
export RUN_REGRESSION=0
exec bash run-batch.sh "$@"
