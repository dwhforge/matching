# Intent-driven matching compiler — 0.7 experimental

**Compile without examples; execute with local models.** The strong compiler receives exactly three natural-language descriptions and physical field names. It never receives dataset records, statistics, feedback, holdout labels, examples, or reference-corpus contents. The Rust `MatchingIntent` and the Python adapter both enforce this input shape. The fields are obtained from the host, not typed by the user. The old 0.6 sample mode is removed from the batch and the legacy HTTP adapter refuses nonempty sample arrays.

```json
{
  "left_description": "Наименования подразделений предприятий",
  "right_description": "Корпоративный двуязычный справочник подразделений",
  "match_description": "Сопоставлять по назначению и региону, независимо от языка и сокращений",
  "left_schema": [{"name":"text"}],
  "right_schema": [{"name":"text"}]
}
```

## Single batch entry point

Set your **actual working** OpenAI-compatible URL and model (the script deliberately does not guess a LAN host or port):

```bash
export COMPILER_BASE_URL='http://YOUR_HOST:YOUR_PORT/v1'
export COMPILER_MODEL='ornith_35b'
# export COMPILER_API_KEY='...'  # only if required by your server
THREADS=4 ./run-batch.sh
```

`./run.sh` is an alias for this complete batch. It includes the existing local regression, feedback, projection, and scale tests (`run-full.sh`, with legacy small-LLM tests disabled), then the new intent matrix. `./run-compile.sh` runs just the new intent matrix. No new weights or Python dependencies are needed for the intent compiler (standard library only). The existing Model2Vec, FRIDA, GLiNER and GLiClass directories are reused. Ru-Jev, Kev and Qwen 2B are intentionally not part of the default batch; their earlier experiments remain available separately.

The new matrix has four domains (economic/energy, finance, futures, organization), four modes (`blind`, `domain_only`, `intent`, `expert`), and nine runtime configurations. The blind request is identical across the four domains, so at most **nine distinct strong-model requests** are needed on a cold cache: one blind, four domain-only, four three-line intent. Expert plans are authored controls and are never sent to the LLM. Every successful plan is reused for all runtime configurations and for the reference test; no runtime recompile occurs.

The compiler stores exact request and raw response, proposal, validated plan and timings. On cache hits the proposal is revalidated by Rust. Cache identity includes compiler URL, model, prompt, request and generation settings. If a server changes the weights behind the same model name, explicitly set `FORCE_RECOMPILE=1`. `REPLAY_ONLY=1` forbids model HTTP calls and requires existing cache entries under the original compiler configuration. `COMPILE_OFFLINE=1` runs expert controls only. `INTENT_CACHE_DIR` defaults to `results/intent-cache`.

## Runtime strategy

`IntentPlan` is a versioned, typed Rust artifact. It contains the original intent, validated semantic dimensions and field bindings, candidate budget, and a comparison rule per dimension:

| Rule | Runtime behavior |
|---|---|
| `closed` | GLiNER/GLiClass use a small set of descriptive classes, not a record-value dictionary. |
| `open_semantic` | GLiNER extracts open spans; the optional GLiClass comparator tests their relation in both directions. |
| `open_literal` | Compare normalized extracted singleton values literally, only when requested. |
| `exact_field` | Use the existing typed exact-field comparator, for a dedicated physical field. |
| `distinct_year_conflict` | Optional deterministic veto on distinct explicit four-digit years inside comparable open spans. |

Aliases are forbidden in generated intent plans. Closed dimensions have 2–32 descriptive categories; open dimensions have no concept list. The compiler can choose dimensions, extraction descriptions, field bindings, required/optional and equality/subset/ignore policies, comparison rules, and top-k within the allowed range. Runtime backend selection is deliberately controlled by the benchmark, not trusted to arbitrary LLM output, so the same plan is evaluated by different implementations.

`IntentPlan::evaluate` returns the existing conservative `Evaluation` plus a separate `IntentAssessment`. A resolved required singleton conflict can propose REJECT even if another dimension is unknown. Missing evidence must not become an automatic MATCH. The experimental open comparator uses fixed uncalibrated thresholds 0.85 score and 0.20 margin, and requires the same result when swapping LEFT and RIGHT. Its output is a suggestion, not authoritative evidence or a probability of identity. It is not a separately trained NLI model. All batch executions are counterfactual (`simulation_only=true`); they do not approve or activate plans in production. `IntentPlan::activate` requires an independently reviewed exact full-plan snapshot, including rules/top-k. Host approval is a trust boundary, not authentication. A host using new strategy rules must call `IntentPlan::evaluate`, not only legacy `MappingState::evaluate`.

## Test coverage and quality gate

117 synthetic/hand-authored contrast pairs in 39 candidate panels:

| Domain | Positive | Hard negative | Ambiguous / REVIEW |
|---|---:|---:|---:|
| Economic/energy | 19 | 32 | 4 |
| Finance | 7 | 14 | 2 |
| Futures | 5 | 12 | 2 |
| Organization | 6 | 12 | 2 |
| Total | 37 | 70 | 10 |

11 of the hard negatives are explicitly marked `sales_vs_production`; several retain the same product, year and/or region. Each negative panel has a corresponding positive control. The test checks the actual decision on each pair and the rank/filter outcome of a small candidate panel. A REVIEW is **not** counted as a successful rejection. The default quality gate for `intent/cascade-open` on each domain requires all marked critical negatives rejected, zero false MATCHes, zero false REJECTs, all ambiguous controls left REVIEW, at least 90% hard-negative rejection recall and at least 70% positive MATCH recall. These are provisional engineering acceptance targets, not achieved measurements. Diagnostic variants report quality separately; unsafe results are flagged for every variant. `QUALITY_FAIL`, `UNSAFE`, `FAIL`, and `BLOCKED` return a nonzero batch exit status after preserving all reports.

The existing 384-pair v4 test split is also run with the frozen economic plans in pair-only mode. EQUIVALENT maps to MATCH, CONFLICT to REJECT, broader/narrower/overlap/uncertain to REVIEW. This is a binary identity diagnostic, not proof of five-way relation accuracy. The original five-way reference diagnostic remains in legacy regression. Embedding-only variants are not duplicated in the pair-only reference matrix because they affect candidate retrieval, not pair decisions. Model2Vec and FRIDA use the existing full-scan CandidateIndex; this is not a new ANN or trained decision head. The new open comparator and generated-plan learning have not been empirically qualified; feedback/projection regression tests remain those from prior versions.

## Controls

| Variable | Default / meaning |
|---|---|
| `RUN_REGRESSION` | 1, include legacy local tests; 0 runs intent matrix only |
| `COMPILE_MODES` | `blind domain_only intent expert` |
| `INTENT_DOMAINS` | `economic finance futures organization` |
| `INTENT_BACKENDS` | `rust model2vec frida gliner gliclass cascade cascade-open model2vec-cascade-open frida-cascade-open` |
| `INTENT_REFERENCE` | 1, include 384 reference pairs; 0 skip |
| `COMPILER_TIMEOUT` | 900 seconds socket timeout; heartbeat every 15 seconds |
| `COMPILER_MAX_TOKENS` | 8192 |
| `COMPILER_JSON_MODE` | 1; set 0 only if endpoint does not support JSON mode |
| `COMPILER_EXTRA_JSON` | Optional generation controls, e.g. `{"reasoning_effort":"high"}`; provider-specific |
| `INTENT_RUNTIME_TIMEOUT` | 3600 seconds per runtime subprocess |
| `INTENT_STRICT_QUALITY` | 1, enforce target quality gate; 0 diagnostic-only (unsafe still flagged) |
| `INTENT_QUALITY_BACKEND` | `cascade-open` |
| `MIN_HARD_NEGATIVE_RECALL`, `MIN_POSITIVE_RECALL` | 0.90, 0.70 |
| `RESUME=1 RESULT_DIR=...` | Reuse complete intent runtime results whose plan, binary, holdout, model hashes and settings match. Legacy regression is rerun unless disabled. |

A minimal offline harness run on a machine with Rust but no optional weights:

```bash
RUN_REGRESSION=0 COMPILE_OFFLINE=1 INTENT_DOMAINS=economic \
INTENT_BACKENDS=rust INTENT_REFERENCE=0 ./run-batch.sh
```

One normal run produces one `results/batch-*.tar.gz`. Under `intent/`, `status.tsv` and `summary.json` contain per-stage execution and quality status, critical rejection counts, confusion matrix metrics, and paths to detailed reports. `plans/` contains frozen plans, request/response and compiler logs; `runtime/` contains reports and evidence per pair and per candidate panel. `regression/` contains existing test results. Missing models and API failures are explicit, not silently replaced by other models. No production state is modified by the benchmark.

## Single mapping outside the benchmark

```bash
# intent.json has the five permitted keys described above
python3 tools/compile_intent.py intent.json compiled/my-mapping
# Host independently reviews and saves an approved complete IntentPlan snapshot.
target/release/matching-test-cli activate-intent compiled/my-mapping/plan.json approved-plan.json mapping-state.json
```

Recompile only when intent, schema or compiler configuration changes or the user explicitly requests it. The host should persist the approved plan together with the mapping state. The Rust runtime has no HTTP dependency on the compiler. No new automatic promotion of uncalibrated model suggestions is implemented.
