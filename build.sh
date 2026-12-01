#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
features="${FEATURES:-}"
args=(); if [[ -n "$features" ]]; then args+=(--features "$features"); fi
cargo test --workspace "${args[@]}"
cargo build --release -p matching-test-cli "${args[@]}"
