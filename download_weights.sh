#!/usr/bin/env bash
# Network access only here (model preparation), never during experiments.
set -euo pipefail
cd "$(dirname "$0")"
v4="${V4_ROOT:-/app2/dwh/semantic-matching-v4}"
fetch(){ local url="$1" dest="$2"; mkdir -p "$(dirname "$dest")"; if [[ -s "$dest" ]]; then echo "KEEP $dest"; return; fi; curl -fL --retry 3 "$url" -o "$dest.part"; test -s "$dest.part"; mv "$dest.part" "$dest"; }
model_files(){ local repo="$1" dir="$2"; shift 2; for f in "$@"; do fetch "https://huggingface.co/$repo/resolve/main/$f" "$dir/$f"; done; }
if [[ -s "${MODEL2VEC_DIR:-$v4/models/static}/model.safetensors" ]]; then echo 'Reuse Model2Vec'; else model_files minishlab/potion-multilingual-128M "${MODEL2VEC_DIR:-models/static}" model.safetensors tokenizer.json config.json; fi
frida="${FRIDA_DIR:-models/frida-onnx}"
if [[ ! -s "$frida/matching-frida.json" || ! -s "$frida/model.onnx" ]]; then
  src="${FRIDA_CHECKPOINT:-$v4/models/frida}"
  if [[ ! -s "$src/config.json" || ! -s "$src/model.safetensors" ]]; then
    src="${FRIDA_CHECKPOINT:-models/frida-original}"
    model_files sergeyzh/rubert-mini-frida "$src" config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
  fi
  py="${PYTHON_BIN:-python3}"; if [[ -z "${PYTHON_BIN:-}" && -x "$v4/.export-venv/bin/python" ]]; then py="$v4/.export-venv/bin/python"; fi
  "$py" -c 'import numpy, torch, onnx, onnxruntime, transformers' || { echo 'FRIDA one-time export requires numpy torch onnx onnxruntime transformers in PYTHON_BIN'; exit 1; }
  "$py" tools/export_frida.py "$src" "$frida"
fi
model_files fastino/gliner2.5-multi-v1 "${GLINER_DIR:-models/gliner}" config.json encoder_config/config.json model.safetensors tokenizer.json
model_files knowledgator/gliclass-modern-base-v3.0 "${GLICLASS_DIR:-models/gliclass}" config.json model.safetensors tokenizer.json
if [[ -n "${LLM_MODEL:-}" ]]; then test -s "$LLM_MODEL"; else fetch 'https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf' models/qwen/Qwen3.5-2B-Q4_K_M.gguf; fi
if [[ "${DOWNLOAD_SMALL_LLM:-0}" == 1 ]]; then fetch 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf' models/qwen/Qwen3.5-0.8B-Q4_K_M.gguf; fi
