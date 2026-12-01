#!/usr/bin/env bash
# One archive for the controlled matcher study. No implicit legacy cascade.
set -uo pipefail
ulimit -c 0 || true
cd "$(dirname "$0")"
root="$PWD"
out="${RESULT_DIR:-results/research-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ -e "$out" ]]; then echo "Refusing to overwrite $out; teacher cache is reused automatically" >&2; exit 2; fi
mkdir -p "$out" || exit 1
out="$(realpath "$out")"
export THREADS="${THREADS:-4}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export FRIDA_DIR="${FRIDA_DIR:-models/frida-onnx}" CROSS_DIR="${CROSS_DIR:-models/mmarco-cross}"
if [[ -s "${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static/model.safetensors" ]]; then static_default="${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static"; else static_default=models/static; fi
export MODEL2VEC_DIR="${MODEL2VEC_DIR:-$static_default}"
unset ENCODER ENCODER_ID MODEL_DIR LLM_MODEL SEMANTIC_BACKEND
status="$out/batch-status.tsv"
printf 'experiment\tstatus\tseconds\tlog\n' > "$status"
failed=0
step(){ local name="$1"; shift; local start=$SECONDS rc=0; echo "=== $name ==="; "$@" 2>&1 | tee "$out/$name.log" || rc=$?; if ((rc)); then failed=1; printf '%s\tFAIL(%s)\t%s\t%s.log\n' "$name" "$rc" "$((SECONDS-start))" "$name" >> "$status"; else printf '%s\tOK\t%s\t%s.log\n' "$name" "$((SECONDS-start))" "$name" >> "$status"; fi; return "$rc"; }
archive(){ local rc=$?; trap - EXIT; if ((rc)); then failed=1; fi; cat "$status"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1; printf 'Results: %s\nArchive: %s.tar.gz\n' "$out" "$out"; exit "$failed"; }
trap archive EXIT
trap 'failed=1; exit 130' INT TERM
{ rustc --version; cargo --version; python3 --version; uname -a; lscpu; free -b; printf 'THREADS=%s\n' "$THREADS"; git rev-parse HEAD 2>/dev/null || true; } > "$out/environment.txt" 2>&1
step python-tests python3 -m unittest discover -s tools -p 'test_research*.py' || exit 1
step core-tests cargo test --workspace || exit 1
features=()
[[ -s "$MODEL2VEC_DIR/model.safetensors" ]] && features+=(static-model)
if [[ -s "$FRIDA_DIR/model.onnx" || -s "$CROSS_DIR/onnx/model.onnx" ]]; then features+=(onnx); fi
joined=$(IFS=,; echo "${features[*]}")
args=(); [[ -z "$joined" ]] || args=(--features "$joined")
if step research-build cargo build --release -p matching-test-cli "${args[@]}"; then
    export RESEARCH_FEATURES="$joined"
    step feature-tests cargo test --workspace "${args[@]}" || true
else
    echo 'Combined build failed: continuing core-only; failures remain in batch status.'
    step core-build cargo build --release -p matching-test-cli || exit 1
    export RESEARCH_FEATURES=''
fi
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
step research-matrix python3 -u tools/research_bench.py "$out/research" --cli "$root/target/release/matching-test-cli" || true
# Optional historical comparison, disabled by default because it repeatedly executes the old cascade.
if [[ ${RUN_LEGACY:-0} == 1 ]]; then
    step legacy env RESULT_DIR="$out/legacy" bash run-intent-legacy.sh || true
    [[ ! -f "$out/legacy.tar.gz" ]] || rm -f "$out/legacy.tar.gz"
fi
exit "$failed"
