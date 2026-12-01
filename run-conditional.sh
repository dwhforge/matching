#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
root="$PWD"
out="${RESULT_DIR:-results/conditional-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ -e "$out" ]]; then echo "Refusing to overwrite $out" >&2; exit 2; fi
mkdir -p "$out" || exit 1; out="$(realpath "$out")"
status="$out/batch-status.tsv"; printf 'step\tstatus\tseconds\n' > "$status"
failed=0
step(){ local name="$1"; shift; local start=$SECONDS rc=0; echo "=== $name ==="; "$@" 2>&1 | tee "$out/$name.log" || rc=$?; if ((rc)); then failed=1; printf '%s\tFAIL(%s)\t%s\n' "$name" "$rc" "$((SECONDS-start))" >> "$status"; else printf '%s\tOK\t%s\n' "$name" "$((SECONDS-start))" >> "$status"; fi; return "$rc"; }
archive(){ local rc=$?; trap - EXIT; if ((rc)); then failed=1; fi; step documents python3 tools/document_results.py "$out" || true; cat "$status"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1; printf 'Results: %s\nArchive: %s.tar.gz\n' "$out" "$out"; exit "$failed"; }
trap archive EXIT; trap 'failed=1; exit 130' INT TERM
export THREADS="${THREADS:-4}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export QWEN_EMBED_DIR="${QWEN_EMBED_DIR:-models/qwen3-embedding-fp32}" QWEN_RERANKER_DIR="${QWEN_RERANKER_DIR:-models/qwen3-reranker}"
export FRIDA_DIR="${FRIDA_DIR:-models/frida-onnx}"
if [[ -s "${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static/model.safetensors" ]]; then static_default="${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static"; else static_default=models/static; fi
export MODEL2VEC_DIR="${MODEL2VEC_DIR:-$static_default}"
export CONDITIONAL_APPROACHES="${CONDITIONAL_APPROACHES:-fuzzy,model2vec,frida,qwen-plain,qwen-instruct,case-sentence,case-condition,qwen-reranker}"
# Compiler credentials are used only by explicitly enabled benchmark host adapters.
unset ENCODER ENCODER_ID MODEL_DIR LLM_MODEL
{ rustc --version; cargo --version; python3 --version; uname -a; lscpu; free -b; printf 'THREADS=%s\nAPPROACHES=%s\n' "$THREADS" "$CONDITIONAL_APPROACHES"; git rev-parse HEAD 2>/dev/null || true; } > "$out/environment.txt" 2>&1
if [[ ${DOWNLOAD_WEIGHTS:-0} == 1 ]]; then step download bash download_conditional_weights.sh || exit 1; fi
step fixture-tests python3 -m unittest discover -s tools -p 'test_conditional*.py' || exit 1
step composite-fixture-tests python3 -m unittest discover -s tools -p 'test_composite*.py' || exit 1
step document-tests python3 -m unittest discover -s tools -p 'test_document_results.py' || exit 1
step assisted-fixture-tests python3 -m unittest discover -s tools -p 'test_assisted_bench.py' || exit 1
step core-tests cargo test --workspace || exit 1
features=onnx
if [[ "${ASSISTED_APPROACHES:-}" == *gliner* ]]; then features+=,gliner; fi
if [[ "${ASSISTED_APPROACHES:-}" == *gliclass* ]]; then features+=,gliclass; fi
if [[ ",$CONDITIONAL_APPROACHES,${COMPOSITE_APPROACHES:-}," == *,model2vec,* ]]; then features+=,static-model; fi
step feature-tests cargo test --workspace --features "$features" || exit 1
step build cargo build --release -p matching-test-cli --features "$features" || exit 1
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
args=(); [[ ${RUN_REFERENCE:-0} != 1 ]] || args+=(--reference)
if [[ ${RUN_CASE_STUDY:-0} == 1 ]]; then step case-study python3 -u tools/case_study.py "$out/case-study" --cli "$root/target/release/matching-test-cli" || true; fi
step assisted python3 -u tools/assisted_bench.py "$out/assisted" --cli "$root/target/release/matching-test-cli" || true
step matrix python3 -u tools/conditional_bench.py "$out/conditional" --cli "$root/target/release/matching-test-cli" "${args[@]}" || true
step composite python3 -u tools/composite_bench.py "$out/composite" --cli "$root/target/release/matching-test-cli" || true
exit "$failed"
