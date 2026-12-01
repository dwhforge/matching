#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export THREADS="${THREADS:-4}" OMP_NUM_THREADS="${THREADS:-4}" RAYON_NUM_THREADS="${THREADS:-4}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ASSISTED_LLM_RANK=0
out="${RESULT_DIR:-results/real-$(date +%Y%m%d-%H%M%S)-$$}"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"; out="$(realpath "$out")"
archive(){ local rc=$?; trap - EXIT; printf 'exit_code=%s\n' "$rc" > "$out/run-status.txt"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || exit 1; echo "Archive: $out.tar.gz"; exit "$rc"; }
trap archive EXIT
python3 -m unittest discover -s tools -p test_real_matching.py 2>&1 | tee "$out/python-tests.log"
features=(--no-default-features); methods=(--method deterministic --method fuzzy --method jw-with-constraints)
if [[ ${REAL_LOCAL_MODELS:-0} == 1 ]]; then
  features=(--features onnx)
  export QWEN_EMBED_DIR="${QWEN_EMBED_DIR:-models/qwen3-embedding-fp32}" QWEN_RERANKER_DIR="${QWEN_RERANKER_DIR:-models/qwen3-reranker}"
  methods+=(--method fuzzy-case --method fuzzy-case-condition --method fuzzy-reranker)
fi
modes=(--mode control); if [[ ${ASSISTED_COMPILE_MODE:-control} == both ]]; then modes+=(--mode llm); fi
{ git rev-parse HEAD; rustc --version; cargo --version; python3 --version; } > "$out/environment.txt" 2>&1
cargo test -p dwhforge-matching --no-default-features --test host_contract 2>&1 | tee "$out/rust-tests.log"
cargo build --release -p matching-test-cli "${features[@]}" 2>&1 | tee "$out/build.log"
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
rc=0
for c in A RU-A-GRADE RU-D; do
  python3 tools/real_matching.py run "$c" "fixtures/real/$c/left.jsonl" "fixtures/real/$c/right.jsonl" "$out/$c" --labels "fixtures/real/$c/labels.json" "${modes[@]}" "${methods[@]}" 2>&1 | tee "$out/$c.log" || rc=1
done
# Additional real snapshots supplied as normalized JSONL + metadata. Missing is explicit.
data="${REAL_DATA_DIR:-results/real-data}"
printf 'case\tstatus\n' > "$out/acquisition-status.tsv"
for c in C D RU-C RU-D RU-A A; do
  d="$data/$c"; if [[ ! -f "$d/left.jsonl" || ! -f "$d/right.jsonl" ]]; then
    printf '%s\tBLOCKED_MISSING_SNAPSHOT\n' "$c" >> "$out/acquisition-status.tsv"
    [[ ${REAL_REQUIRE_FULL:-0} != 1 ]] || rc=1
    continue
  fi
  extra=(); [[ ! -f "$d/labels.json" ]] || extra+=(--labels "$d/labels.json")
  if [[ -f "$d/use-oracle" ]]; then extra+=(--oracle); fi
  if python3 tools/real_matching.py run "$c" "$d/left.jsonl" "$d/right.jsonl" "$out/full-$c" --limit "${REAL_LEFT_LIMIT:-200}" "${extra[@]}" "${modes[@]}" "${methods[@]}" 2>&1 | tee "$out/full-$c.log"; then
    printf '%s\tEXECUTED_NOT_QUALIFIED\n' "$c" >> "$out/acquisition-status.tsv"
  else printf '%s\tFAILED\n' "$c" >> "$out/acquisition-status.tsv"; rc=1; fi
done
exit "$rc"
