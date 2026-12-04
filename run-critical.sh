#!/usr/bin/env bash
# Matching Library only: critical semantic tests and independent LLM-only baseline.
set -uo pipefail
cd "$(dirname "$0")"
export THREADS="${THREADS:-4}" OMP_NUM_THREADS="${THREADS:-4}" RAYON_NUM_THREADS="${THREADS:-4}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="${RESULT_DIR:-results/critical-$(date +%Y%m%d-%H%M%S)-$$}"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out" || exit 2
out="$(realpath "$out")"
printf 'step\tstatus\tseconds\n' > "$out/status.tsv"
failed=0
step(){
  name="$1"; shift
  start="$SECONDS"; rc=0
  echo "=== $name ==="
  "$@" > >(tee "$out/$name.log") 2>&1 || rc=$?
  if ((rc)); then failed=1; printf '%s\tFAIL(%s)\t%s\n' "$name" "$rc" "$((SECONDS-start))" >> "$out/status.tsv"
  else printf '%s\tOK\t%s\n' "$name" "$((SECONDS-start))" >> "$out/status.tsv"; fi
  return "$rc"
}
archive(){
  rc=$?; trap - EXIT
  ((rc)) && failed=1
  printf '%s\n' "$failed" > "$out/exit-code.txt"
  tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1
  echo "Archive: $out.tar.gz"
  exit "$failed"
}
trap archive EXIT
trap 'exit 130' INT TERM
{ git rev-parse HEAD || true; rustc --version; cargo --version; python3 --version; } > "$out/environment.txt" 2>&1
step fixture-tests python3 -m unittest discover -s tools -p 'test_critical*.py' -v || exit 1
step rust-contract cargo test -p dwhforge-matching --no-default-features --test host_contract || exit 1
features=(--no-default-features)
if [[ ${CRITICAL_LOCAL_MODELS:-0} == 1 ]]; then features=(--features onnx); fi
if [[ ${CRITICAL_ATTRIBUTES:-0} == 1 ]]; then features=(--features onnx,gliner,gliclass); fi
step core-tests cargo test --workspace "${features[@]}" || exit 1
step build cargo build --release -p matching-test-cli "${features[@]}" || exit 1
methods=(--method deterministic --method fuzzy --method jw-with-constraints)
if [[ ${CRITICAL_LOCAL_MODELS:-0} == 1 ]]; then
  methods+=(--method frida --method fuzzy-case --method fuzzy-reranker)
fi
if [[ ${CRITICAL_ATTRIBUTES:-0} == 1 ]]; then
  methods+=(--method frida-gliner --method frida-gliclass --method frida-gliner-gliclass)
fi
compiler=(--compile-mode control)
[[ ${ASSISTED_COMPILE_MODE:-control} == both ]] && compiler+=(--compile-mode llm)
llm=()
[[ ${LLM_ONLY_REQUIRED:-0} == 1 ]] && llm+=(--require-llm)
step critical python3 -u tools/critical_bench.py "$out/benchmark" \
  --cli "$PWD/target/release/matching-test-cli" \
  "${methods[@]}" "${compiler[@]}" "${llm[@]}" "$@"
if [[ ${RUN_REAL:-0} == 1 ]]; then
  step real-data env RESULT_DIR="$out/real-data" bash run-real.sh
fi
if [[ ${RUN_CASE_STUDY:-0} == 1 ]]; then
  step case-study env RESULT_DIR="$out/case-study" bash run-case-study.sh
fi
exit "$failed"
