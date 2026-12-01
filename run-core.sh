#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cli=target/release/matching-test-cli
out="results/v03-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$out"
f=fixtures
# Core regression runs never call the optional LLM.
unset LLM_MODEL
if [[ -n "${MODEL_DIR:-}" && -z "${ENCODER:-}" ]]; then export ENCODER=model2vec; fi
"$cli" suite "$f/context-suite.json" > "$out/previous-contexts.json"
"$cli" suite "$f/v03/structured-suite.json" > "$out/structured.json"
"$cli" learn "$f/economic.json" "$out/simple-state.json" "$f/feedback.json" "$f/validation.json" "$f/v03/learning-config.json" > "$out/simple-learn.json"
"$cli" check "$out/simple-state.json" "$f/holdout.json" > "$out/simple-holdout.json"
"$cli" learn "$f/complex-context.json" "$out/state.json" "$f/complex-feedback-stage1.json" "$f/complex-validation.json" "$f/v03/learning-config.json" > "$out/stage1.json"
"$cli" check "$out/state.json" "$f/complex-holdout.json" > "$out/stage1-holdout.json"
"$cli" learn "$f/complex-context.json" "$out/state.json" "$f/complex-feedback-stage2.json" "$f/complex-validation.json" "$f/v03/learning-config.json" > "$out/stage2.json"
"$cli" check "$out/state.json" "$f/complex-holdout.json" > "$out/stage2-holdout.json"
"$cli" learn "$f/v03/learning-context.json" "$out/multifield-state.json" "$f/v03/feedback.json" "$f/v03/validation.json" "$f/v03/learning-config.json" > "$out/multifield-learn.json"
"$cli" check "$out/multifield-state.json" "$f/v03/holdout.json" > "$out/multifield-holdout.json"
cp "$out/state.json" "$out/rollback-state.json"
"$cli" rollback "$out/rollback-state.json"
"$cli" check "$out/rollback-state.json" "$f/complex-holdout.json" > "$out/rollback-holdout.json"
if [[ -n "${ENCODER:-}" ]]; then
 "$cli" learn "$f/economic.json" "$out/projection-state.json" "$f/ranking-feedback.json" "$f/ranking-validation.json" "$f/v03/projection-config.json" > "$out/projection.json"
 "$cli" projection-check "$out/projection-state.json" "$f/ranking-holdout.json" > "$out/projection-holdout.json"
 "$cli" search "$out/projection-state.json" "$f/ranking-left.json" "$f/ranking-right.json" 5 > "$out/projection-search.json"
fi
cat "$out/stage1.json" "$out/stage2.json" "$out/multifield-learn.json"
echo "Results: $out"
