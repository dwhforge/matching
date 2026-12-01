#!/usr/bin/env bash
# Explicit one-time download. No pip, Python ML stack or model server.
set -euo pipefail
cd "$(dirname "$0")"
export QWEN_EMBED_DIR="${QWEN_EMBED_DIR:-models/qwen3-embedding-fp32}"
export QWEN_RERANKER_DIR="${QWEN_RERANKER_DIR:-models/qwen3-reranker}"
fetch(){ local url="$1" dst="$2"; mkdir -p "$(dirname "$dst")"; if [[ -s "$dst" ]]; then echo "Already present: $dst"; return; fi; curl -fL --retry 3 --retry-delay 2 "$url" -o "$dst.part"; test -s "$dst.part"; mv "$dst.part" "$dst"; }
embed='https://huggingface.co/Qdrant/Qwen3-Embedding-0.6B-onnx/resolve/af95f2c'
rerank='https://huggingface.co/shawnw3i/Qwen3-Reranker-0.6B-ONNX/resolve/21fb0d0'
fetch "$embed/tokenizer.json" "$QWEN_EMBED_DIR/tokenizer.json"
fetch "$embed/onnx/model.onnx" "$QWEN_EMBED_DIR/model.onnx"
fetch "$embed/onnx/model.onnx_data" "$QWEN_EMBED_DIR/model.onnx_data"
fetch "$rerank/tokenizer.json" "$QWEN_RERANKER_DIR/tokenizer.json"
fetch "$rerank/model.onnx" "$QWEN_RERANKER_DIR/model.onnx"
printf '%s\n' "$embed" > "$QWEN_EMBED_DIR/source.txt"
printf '%s\n' "$rerank" > "$QWEN_RERANKER_DIR/source.txt"
