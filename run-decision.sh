#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${THREADS:-4}"
out="${DECISION_OUT:-results/decision-$(date +%Y%m%d-%H%M%S)-$$}"
mkdir -p "$out"; out=$(realpath "$out")
printf 'experiment\tstatus\tseconds\tlog\n' > "$out/status.tsv"
failed=0
for backend in ${DECISION_BACKENDS:-rujev kev}; do
 start=$SECONDS; rc=0
 timeout "${DECISION_TIMEOUT:-2h}" "${DECISION_PYTHON:-python3}" tools/decision_bench.py --backend "$backend" --model "${RUJEV_DIR:-models/ru-jev}" --port "${KEV_PORT:-8009}" --threads "${THREADS:-4}" --limit "${DECISION_LIMIT:-0}" --out "$out/$backend" > "$out/$backend.log" 2>&1 || rc=$?
 status=OK; if ((rc)); then status="FAIL($rc)"; failed=1; tail -10 "$out/$backend.log"; fi
 printf '%s\t%s\t%s\t%s.log\n' "$backend" "$status" "$((SECONDS-start))" "$backend" >> "$out/status.tsv"
done
cat "$out/status.tsv"
tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || failed=1
printf 'Archive: %s.tar.gz\n' "$out"
exit "$failed"
