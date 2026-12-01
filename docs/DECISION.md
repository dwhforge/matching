# 0.5 decision-model experiment (not a production release)

Run independently of the existing Rust full benchmark; old weights are untouched.

```bash
python3 -m venv .decision-venv
.decision-venv/bin/pip install torch 'transformers>=4.55' safetensors huggingface_hub
export DECISION_PYTHON="$PWD/.decision-venv/bin/python"
bash download_decision_weights.sh
DECISION_BACKENDS=rujev DECISION_LIMIT=20 THREADS=4 bash run-decision.sh
DECISION_BACKENDS=rujev THREADS=4 bash run-decision.sh
```

Kev uses the upstream local CPU server. Prepare separately (Python 3.12/3.13 and uv required):

```bash
git clone https://github.com/jaredpalmer/kev.git
cd kev
uv sync --extra serve
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b@v1.0 --device cpu --port 8009
```

First launch downloads adapter and base weights into HF cache. Once downloaded, restart with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and keep server bound to loopback. In matching root run `DECISION_BACKENDS='rujev kev' bash run-decision.sh`. Use a different local port via KEV_PORT. The benchmark sends data only to 127.0.0.1; no external API. RUJEV_REVISION can pin a specific HF commit (default main; record cache metadata for reproducibility). No cloud model or remote custom Python model code. Do not install the unrelated PyPI kev package.

* Ru-Jev loads the actual separate safetensors head and shipped temperature; not a stock classifier. Kev uses documented System One choice endpoint. No token generation in benchmark.
* Same 384 test pairs in blind and broad economic domain modes; separate 16 hand-authored multi-domain cases, six wrong-context controls. Ambiguous blind and wrong-context gold labels are conservative benchmark policy, not proven real-world identities.
* Compiler probe: same universal dimension menu for every dataset, plus manually nominated term hypotheses. Tests a verifier, not automatic hypothesis discovery or an ontology generator. Compiler samples and gold labels are separate from requests; no supplied gold answers. No model output is activated as a mapping. Reference corpus is existing synthetic corpus, not independent real-world validation.
* Reports full scores, per-mode/language/relation accuracy, Brier, coverage, unsafe equivalent suggestions, latency and Python client RSS. Kev server memory/load time not measured by client; do not compare client RSS to Ru-Jev model RSS. Thresholds are diagnostics, not production calibration. DECISION_LIMIT limits only reference test rows. Results archive retains partial failures.
* Rust `DecisionProvider` and `ProcessDecisionProvider` implement typed request/response and explicit abstention; use a persistent local worker, e.g. `python tools/decision_bench.py --backend rujev --worker --model models/ru-jev`. Host must supervise wall-clock timeouts before production use. No integration into MatchingContext/GLiNER/FRIDA pipeline yet; no claim of a native Rust model runtime. Existing matching engine unchanged.
* Plan-only: `python3 tools/decision_bench.py --backend plan --out /tmp/decision-plan`.
* Verified locally: Python unit tests and plan generation, shell syntax. Rust compilation and actual model inference were not available during preparation.
