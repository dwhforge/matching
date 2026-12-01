# Assisted matching — host contract 0.10 alpha.2

## Boundary and scope

`dwhforge-matching` owns the executable `AssistedPlan`, rule validation, reference snapshot, retrieval, ranking and evidence. DWHQuery and LCI own data acquisition, project representation, identity/output tuples, review/confirm/undo and publication. No changes to DWHQuery are included. Natural language compilation is optional; a validated structured plan is sufficient. Existing DWHQuery Rules must be adapted in its Rust host after library acceptance, not duplicated in another UI editor.

## Autonomous API

```rust
let plan = compile_host_plan(request, proposal)?;
let matcher = PreparedMatcher::prepare(plan, right, snapshot, None)?;
let options = SearchOptions::default();
let shortlist = matcher.retrieve(&left, options, None)?;
let result = matcher.rank(&shortlist, options, None)?;
```

The result includes stable `left_id`, a ranked `candidates` vector, `right_id`, `rank`, `score`, `local_score`, per-rule evidence including original typed values, rule definition, canonical IDs and as-of date, and the retrieval evidence. Missing/NULL fields are distinguished in evidence. `reference_revision`, `right_total`, `compatible_count`, `hard_excluded_count` and `complete_candidate_search` describe the acquired snapshot. The latter means all compatible candidates were retained, not proof that an external data source is complete. The host retains source snapshot identity and output values, and must verify them before saving. Scores are relative ranking signals, not calibrated probabilities. A deterministic match precedes soft scores.

A local encoder can be supplied to `prepare` and `retrieve`, and a local `ContextScorer` to `rank`; no large model, network or credentials are necessary. Existing exact/structural/canonical predicates and relation facts are independent of LLM availability.

## Optional large model

`HostContextCompiler` accepts a closure that compiles metadata only. The host may reuse its configured model, credentials and transport. `compile_context_plan` calls the compiler once and validates the returned plan. Save that plan; `PreparedMatcher::prepare`, `retrieve` and `rank` require no compiler or external transport. The host owns disclosure permission, timeouts and cancellation. DWHQuery may reuse its existing LLM configuration; no DWHQ changes are part of this patch.

The earlier experimental `LlmProvider` / `rank_enhanced` API is retained for source compatibility and regression tests only. It is not the integration contract for 0.10; the assisted test CLI no longer invokes it. Use `rank` for all production evaluation. No candidate-dependent large-LLM calls.


## Reproducible runs

- `bash run-offline.sh`: no weight files, no LLM compiler, no LLM ranking; Rust core and host contract tests, deterministic/fuzzy/Jaro–Winkler ablation for all assisted fixtures, archive. Cargo may need to fetch build dependencies on first use; no runtime external inference.
- `THREADS=4 ./run.sh`: previous regressions plus local models, host plans, same result shape. Existing weights required (or `DOWNLOAD_WEIGHTS=1`). LLM settings alone do not trigger calls.
- `ASSISTED_COMPILE_MODE=both THREADS=4 ./run.sh`: optional one-shot metadata compiler; uses `COMPILER_BASE_URL`, `COMPILER_MODEL`, optional `COMPILER_API_KEY`. Runtime ranking is local only.

Reports contain actual plan, source records, gold labels, per-candidate evidence for first three candidates, metrics, local model deltas, compilation metadata, zero runtime LLM calls, and all detailed JSON. `jw-with-constraints` is a controlled Rust Jaro–Winkler ablation with shared hard constraints, **not** exact DWHQuery SQL equivalence. An actual comparison against DWHQ remains an acceptance requirement. No new model weights are introduced.

## Qualification status

Alpha.2 is an implementation increment, not a release qualification. The standalone diagnostic data and mocked provider tests do not prove model accuracy, safety, or production coverage. Rust compilation, real inference, a sealed holdout, more realistic scale distributions and measured added value remain mandatory. Current retrieval scans the acquired RIGHT snapshot; 100k fixtures are not a claim of sublinear search. Conservative Green remains based on unique deterministic evidence. Thresholds for semantic bulk proposals are not calibrated. Missing external reference evidence must not be inferred as fact. The report generator is deterministic and no LLM is required to produce it.
