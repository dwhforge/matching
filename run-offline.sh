#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${RESULT_DIR:-results/offline-$(date +%Y%m%d-%H%M%S)-$$}"
[[ ! -e "$out" ]] || { echo "Refusing to overwrite $out" >&2; exit 2; }
mkdir -p "$out"; out="$(realpath "$out")"
archive(){ local rc=$?; trap - EXIT; printf 'exit_code=%s\n' "$rc" > "$out/run-status.txt"; tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")" || exit 1; printf 'Archive: %s.tar.gz\n' "$out"; exit "$rc"; }
trap archive EXIT
export ASSISTED_COMPILE_MODE=control ASSISTED_APPROACHES=deterministic,fuzzy,jw-with-constraints ASSISTED_SCALE_APPROACHES=deterministic,fuzzy,jw-with-constraints
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ASSISTED_LLM_RANK=0
{ rustc --version; cargo --version; python3 --version; } > "$out/environment.txt" 2>&1
python3 -m unittest discover -s tools -p 'test_assisted_bench.py' 2>&1 | tee "$out/python-tests.log"
cargo test -p dwhforge-matching --no-default-features 2>&1 | tee "$out/rust-tests.log"
cargo build --release -p matching-test-cli --no-default-features 2>&1 | tee "$out/build.log"
[[ ! -f Cargo.lock ]] || cp Cargo.lock "$out/Cargo.lock"
python3 -u tools/assisted_bench.py "$out/assisted" --cli "$PWD/target/release/matching-test-cli" 2>&1 | tee "$out/assisted.log"
