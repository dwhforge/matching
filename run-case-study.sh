#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${RESULT_DIR:-results/case-study-$(date +%Y%m%d-%H%M%S)-$$}"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"; out="$(realpath "$out")"
archive(){ local rc=$?; trap - EXIT; printf 'exit_code=%s\n' "$rc" > "$out/run-status.txt"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || exit 1; printf 'Archive: %s.tar.gz\n' "$out"; exit "$rc"; }
trap archive EXIT
export THREADS="${THREADS:-4}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export QWEN_EMBED_DIR="${QWEN_EMBED_DIR:-models/qwen3-embedding-fp32}" QWEN_RERANKER_DIR="${QWEN_RERANKER_DIR:-models/qwen3-reranker}"
export ASSISTED_COMPILE_MODE="${ASSISTED_COMPILE_MODE:-control}"
[[ ${ASSISTED_LLM_RANK:-0} != 1 ]] || { echo 'Runtime LLM ranking is disabled; use ASSISTED_COMPILE_MODE=both.' >&2; exit 2; }
export ASSISTED_LLM_RANK=0
args=(); features=(--features onnx)
if [[ ${CASE_OFFLINE:-0} == 1 ]]; then args+=(--offline); features=(--no-default-features); fi
{ rustc --version; cargo --version; python3 --version; uname -a; git rev-parse HEAD || true; printf 'THREADS=%s\nCOMPILE_MODE=%s\nCASE_OFFLINE=%s\n' "$THREADS" "$ASSISTED_COMPILE_MODE" "${CASE_OFFLINE:-0}"; } > "$out/environment.txt" 2>&1
python3 -m unittest discover -s tools -p 'test_case_study.py' 2>&1 | tee "$out/python-tests.log"
python3 -m unittest discover -s tools -p 'test_assisted_bench.py' 2>&1 | tee "$out/assisted-tests.log"
cargo test -p dwhforge-matching --no-default-features 2>&1 | tee "$out/rust-tests.log"
cargo build --release -p matching-test-cli "${features[@]}" 2>&1 | tee "$out/build.log"
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
python3 -u tools/case_study.py "$out/case-study" --cli "$PWD/target/release/matching-test-cli" "${args[@]}" 2>&1 | tee "$out/study.log"
