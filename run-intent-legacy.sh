#!/usr/bin/env bash
# One entry point: regression + intent-only compiler + all local runtimes.
set -uo pipefail
ulimit -c 0 || true
cd "$(dirname "$0")"
root="$PWD"
out="${RESULT_DIR:-results/batch-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ -e "$out" && ${RESUME:-0} != 1 ]]; then echo "Result directory already exists: $out (set RESUME=1 explicitly)" >&2; exit 2; fi
mkdir -p "$out" || exit 1
out="$(realpath "$out")"
export THREADS="${THREADS:-4}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$THREADS" RAYON_NUM_THREADS="$THREADS"
export GLINER_DIR="${GLINER_DIR:-models/gliner}" GLICLASS_DIR="${GLICLASS_DIR:-models/gliclass}"
export FRIDA_DIR="${FRIDA_DIR:-models/frida-onnx}"
if [[ -s "${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static/model.safetensors" ]]; then static_default="${V4_ROOT:-/app2/dwh/semantic-matching-v4}/models/static"; else static_default=models/static; fi
export MODEL2VEC_DIR="${MODEL2VEC_DIR:-$static_default}"
unset LLM_MODEL ENCODER ENCODER_ID MODEL_DIR SEMANTIC_BACKEND OPEN_COMPARATOR INTENT_PAIR_ONLY
status="$out/batch-status.tsv"
printf 'experiment\tstatus\tseconds\tlog\n' > "$status"
failed=0
step(){ local name="$1"; shift; local start=$SECONDS rc=0; echo "=== $name ==="; "$@" 2>&1 | tee "$out/$name.log" || rc=$?; if ((rc)); then failed=1; printf '%s\tFAIL(%s)\t%s\t%s.log\n' "$name" "$rc" "$((SECONDS-start))" "$name" >> "$status"; else printf '%s\tOK\t%s\t%s.log\n' "$name" "$((SECONDS-start))" "$name" >> "$status"; fi; return "$rc"; }
archive(){ local rc=$?; trap - EXIT; if ((rc)); then failed=1; fi; cat "$status"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1; printf 'Results: %s\nArchive: %s.tar.gz\n' "$out" "$out"; exit "$failed"; }
trap archive EXIT
trap 'failed=1; exit 130' INT TERM
{ rustc --version; cargo --version; python3 --version; uname -a; } > "$out/environment.txt" 2>&1
step intent-python-tests python3 -m unittest discover -s tools -p 'test_intent*.py' || true
if [[ ${RUN_REGRESSION:-1} == 1 ]]; then
    # Existing regression/feedback/scale tests are local and never use the old generative LLM.
    step regression env LEGACY_LLM_TESTS=0 RESULT_DIR="$out/regression" bash run-full.sh || true
    # One outer archive is the requested deliverable; retain extracted regression reports.
    [[ ! -f "$out/regression.tar.gz" ]] || rm -f "$out/regression.tar.gz"
fi
features="$(python3 tools/intent_bench.py --print-features)" || { printf 'intent-matrix\tBLOCKED\t0\tinvalid-backends\n' >> "$status"; exit 1; }
feature_args=(); [[ -z "$features" ]] || feature_args=(--features "$features")
if step intent-build cargo build --release -p matching-test-cli "${feature_args[@]}"; then
    export INTENT_BUILD_FEATURES="$features"
    if [[ ${RUN_REGRESSION:-1} != 1 ]]; then step intent-rust-tests cargo test --workspace "${feature_args[@]}" || true; fi
else
    echo 'Requested build failed; trying core-only build if optional features were requested.'
    if [[ -n "$features" ]] && step intent-core-build cargo build --release -p matching-test-cli; then export INTENT_BUILD_FEATURES=''; else
        printf 'intent-matrix\tBLOCKED\t0\tintent-build.log\n' >> "$status"; exit 1
    fi
    step intent-core-tests cargo test --workspace || true
fi
# Do not repeat compiler calls for each runtime. Python handles the frozen plan matrix and checkpoints.
step intent-matrix python3 -u tools/intent_bench.py "$out/intent" --cli "$root/target/release/matching-test-cli" || true
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
exit "$failed"
