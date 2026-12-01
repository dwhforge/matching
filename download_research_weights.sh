#!/usr/bin/env bash
# Optional additional official multilingual cross-encoder. Existing weights untouched.
set -euo pipefail
cd "$(dirname "$0")"
repo=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
path="${CROSS_DIR:-models/mmarco-cross}"
args=(); [[ -z "${CROSS_REVISION:-}" ]] || args=(--revision "$CROSS_REVISION")
# HF CLI uses local-dir cache and downloads only missing/changed files.
if command -v hf >/dev/null; then
  hf download "$repo" "${args[@]}" --local-dir "$path" --include 'tokenizer.json' 'config.json' 'tokenizer_config.json' 'onnx/model.onnx' 'onnx/model.onnx_data'
else
  echo 'Install huggingface_hub (hf CLI) first, then repeat this script.' >&2; exit 2
fi
