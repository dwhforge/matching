#!/usr/bin/env bash
# One consolidated test point. All outputs, including failures, are preserved.
set -uo pipefail
ulimit -c 0 || true
cd "$(dirname "$0")"
root="$PWD"
out="${RESULT_DIR:-results/full-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p "$out"; out="$(realpath "$out")"
printf 'experiment\tstatus\tseconds\tlog\n' > "$out/status.tsv"
failed=0
step(){ local name="$1"; shift; local start=$SECONDS rc=0; echo "== $name =="; "$@" > "$out/$name.log" 2>&1 || rc=$?; if ((rc)); then failed=1; printf '%s\tFAIL(%s)\t%s\t%s.log\n' "$name" "$rc" "$((SECONDS-start))" "$name" >> "$out/status.tsv"; tail -20 "$out/$name.log"; return "$rc"; fi; printf '%s\tOK\t%s\t%s.log\n' "$name" "$((SECONDS-start))" "$name" >> "$out/status.tsv"; }
missing(){ failed=1; printf '%s\tBLOCKED\t0\t%s.log\n' "$1" "$1" >> "$out/status.tsv"; printf '%s\n' "$2" > "$out/$1.log"; }
# Runtime must not consult the network. Cargo may install dependencies in the build phase.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${THREADS:-4}" RAYON_NUM_THREADS="${THREADS:-4}"
unset ENCODER ENCODER_ID MODEL_DIR SEMANTIC_BACKEND
v4="${V4_ROOT:-/app2/dwh/semantic-matching-v4}"
if [[ -s "$v4/models/static/model.safetensors" ]]; then static_default="$v4/models/static"; else static_default=models/static; fi
static="${MODEL2VEC_DIR:-$static_default}"; frida="${FRIDA_DIR:-models/frida-onnx}"
export GLINER_DIR="${GLINER_DIR:-models/gliner}" GLICLASS_DIR="${GLICLASS_DIR:-models/gliclass}"
llm="${LLM_MODEL:-models/qwen/Qwen3.5-2B-Q4_K_M.gguf}"; unset LLM_MODEL
export THINKING_PREFILL="${THINKING_PREFILL:-1}"
export LLM_DEBUG_RAW="${LLM_DEBUG_RAW:-1}"
cli="$root/target/release/matching-test-cli"; f=fixtures/v03
{ rustc --version; cargo --version; uname -a; printf 'Model2Vec=%s\nFRIDA=%s\nGLiNER=%s\nGLiClass=%s\nLLM=%s\n' "$static" "$frida" "$GLINER_DIR" "$GLICLASS_DIR" "$llm"; } > "$out/environment.txt" 2>&1
# Explicit core build, independent of optional native model dependencies.
if step core-tests cargo test --workspace && step core-build cargo build --release -p matching-test-cli; then
 step old-contexts "$cli" suite fixtures/context-suite.json || true
 step structured "$cli" suite "$f/structured-suite.json" || true
 step regression-workflow "$cli" experiment "$f/regression-workflow.json" "$out/regression-workflow" || true
 step baseline "$cli" experiment "$f/bilingual-baseline.json" "$out/baseline" || true
 step automatic-split "$cli" experiment "$f/automatic-split.json" "$out/automatic-split" || true
 step reference-v4 "$cli" reference fixtures/v4-relations-reference.json || true
 for size in ${SCALE_SIZES:-1000 10000 100000}; do
  step "scale-$size" timeout "${BENCH_TIMEOUT:-30m}" "$cli" scale "$size" "${SCALE_QUERIES:-20}" || true
 done
else missing core-experiments 'Core compilation/tests did not succeed'; fi
features='static-model,onnx,gliner,gliclass'
if [[ ${LEGACY_LLM_TESTS:-0} == 1 ]]; then features+=',llm'; fi
# Test each feature family separately if all-feature compilation fails, retaining useful output.
all=0
if step full-build cargo build --release -p matching-test-cli --features "$features"; then all=1; step full-tests cargo test --workspace --features "$features" || true; fi
ensure_features(){ if ((all)); then return 0; fi; step "build-$1" cargo build --release -p matching-test-cli --features "$2"; }
identity(){ local dir="$1"; shift; (cd "$dir" && sha256sum "$@") | sha256sum | cut -d' ' -f1; }
experiment(){ local name="$1" manifest="$2"; shift 2; step "$name" timeout "${BENCH_TIMEOUT:-30m}" env "$@" "$cli" experiment "$manifest" "$out/$name" || true; }
static_id=''; frida_id=''
if [[ -s "$static/model.safetensors" && -s "$static/tokenizer.json" && -s "$static/config.json" ]]; then static_id="model2vec:$(identity "$static" model.safetensors tokenizer.json config.json)"; fi
if [[ -s "$frida/model.onnx" && -s "$frida/matching-frida.json" && -s "$frida/tokenizer.json" ]]; then frida_id="frida:$(identity "$frida" model.onnx matching-frida.json tokenizer.json)"; fi
if [[ -n "$static_id" ]] && ensure_features static static-model; then
 experiment model2vec "$f/bilingual-projection.json" ENCODER=model2vec MODEL_DIR="$static" ENCODER_ID="$static_id"
 experiment model2vec-ranking "$f/ranking-workflow.json" ENCODER=model2vec MODEL_DIR="$static" ENCODER_ID="$static_id"
else missing model2vec 'Model2Vec files or build unavailable'; fi
if [[ -n "$frida_id" ]] && ensure_features frida onnx; then
 experiment frida "$f/bilingual-projection.json" ENCODER=frida MODEL_DIR="$frida" ENCODER_ID="$frida_id"
 experiment frida-ranking "$f/ranking-workflow.json" ENCODER=frida MODEL_DIR="$frida" ENCODER_ID="$frida_id"
else missing frida 'FRIDA export or build unavailable'; fi
if [[ -s "$GLINER_DIR/model.safetensors" && -s "$GLINER_DIR/encoder_config/config.json" ]] && ensure_features gliner gliner; then experiment gliner "$f/bilingual-baseline.json" SEMANTIC_BACKEND=gliner; else missing gliner 'GLiNER model or build unavailable'; fi
if [[ -s "$GLICLASS_DIR/model.safetensors" ]] && ensure_features gliclass gliclass; then experiment gliclass "$f/bilingual-baseline.json" SEMANTIC_BACKEND=gliclass; else missing gliclass 'GLiClass model or build unavailable'; fi
if [[ -s "$GLINER_DIR/model.safetensors" && -s "$GLICLASS_DIR/model.safetensors" ]] && ensure_features cascade gliner,gliclass; then experiment cascade "$f/bilingual-baseline.json" SEMANTIC_BACKEND=cascade; else missing cascade 'Both semantic models required'; fi
if [[ ${LEGACY_LLM_TESTS:-0} == 1 ]]; then
if [[ -s "$llm" ]] && ensure_features llm llm; then
 experiment llm-context "$f/bilingual-llm-only.json" LLM_MODEL="$llm"
 experiment llm-feedback "$f/bilingual-baseline.json" LLM_MODEL="$llm"
else missing llm 'GGUF or build unavailable'; fi
if [[ -n "$frida_id" && -s "$llm" && -s "$GLINER_DIR/model.safetensors" && -s "$GLICLASS_DIR/model.safetensors" ]] && ((all)); then
 experiment combined "$f/bilingual-llm.json" ENCODER=frida MODEL_DIR="$frida" ENCODER_ID="$frida_id" SEMANTIC_BACKEND=cascade LLM_MODEL="$llm"
else missing combined 'All-feature build and FRIDA, GLiNER, GLiClass, GGUF required'; fi
small="${LLM_SMALL_MODEL:-models/qwen/Qwen3.5-0.8B-Q4_K_M.gguf}"
if [[ -s "$small" ]] && ensure_features small-llm llm; then experiment small-llm "$f/bilingual-llm-only.json" LLM_MODEL="$small"; fi
fi
cp Cargo.lock "$out/Cargo.lock" 2>/dev/null || true
cat "$out/status.tsv"
tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1
printf 'Results: %s\nArchive: %s.tar.gz\n' "$out" "$out"
exit "$failed"
