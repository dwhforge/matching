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

`HostContextCompiler` accepts a closure that compiles metadata only. The host may reuse its own configured model. The core neither reads environment variables nor stores API keys. For optional data-dependent ranking, the separate `LlmProvider` trait is injected:

```rust
let mut session = LlmEnhancementSession::new(LlmEnhancementPolicy {
    allow_record_disclosure: host_explicitly_permits_data_send,
    max_calls: 20,
    ..Default::default()
})?;
// Reuse session for all LEFT keys in the run.
let result = matcher.rank_enhanced(&shortlist, options, local_scorer,
    &mut session, host_provider)?;
```

The host owns credentials, endpoint, permission policy, timeout/cancellation, transport and public model identity. A future DWHQ adapter may call the existing `dwh-host::llm::complete_chat` using its own `LlmSettings`. This adapter is intentionally not implemented in DWHQ yet. `LlmProvider` sends only fields referenced by the plan and request-local candidate tokens, never host IDs or gold labels. User-provided rules/descriptions themselves may contain sensitive information and must be covered by host policy too. The optional compiler's metadata disclosure likewise remains host-controlled.

Default enhancement policy is **deny disclosure**, 20 calls/session, 30 candidates, 8192 request JSON bytes, 0.5 blend weight. A run uses one budget across its LEFT keys. Calls only for unresolved semantic/relational shortlists, skip fully established matches. If shortlist exceeds cap the entire enhancement is skipped (no arbitrary prefix comparison). A response must assess every allowed token exactly once, with finite score in [0,1] and a nonempty bounded explanation. No new ID, facts, or hard-constraint override. Any provider failure/invalid result keeps all local candidates unchanged and consumes the call budget. `enhancement` reports the outcome, and `llm_evidence` records provider/weight/score/rationale separately from local evidence. Model text is unverified. No promotion to Green; changed winner or close/weak score forces Red. Host can render and review all surviving candidates, including Red. No Match/Confirm/Save mutation API.

## Reproducible runs

- `bash run-offline.sh`: no weight files, no LLM compiler, no LLM ranking; Rust core and host contract tests, deterministic/fuzzy/Jaro–Winkler ablation for all assisted fixtures, archive. Cargo may need to fetch build dependencies on first use; no runtime external inference.
- `THREADS=4 ./run.sh`: previous regressions plus local models, host plans, same result shape. Existing weights required (or `DOWNLOAD_WEIGHTS=1`). LLM settings alone do not trigger calls.
- `ASSISTED_LLM_RANK=1 THREADS=4 ./run.sh`: explicit synthetic fixture disclosure; compares `fuzzy` with `fuzzy-llm`, `frida-reranker` with `frida-reranker-llm`. Uses `COMPILER_BASE_URL`, `COMPILER_MODEL`, optional `COMPILER_API_KEY`, existing `COMPILER_EXTRA_JSON`. Python transport is **benchmark-only**, never a library dependency. Optional compiler testing remains `ASSISTED_COMPILE_MODE=both`. Scale runs do not enable LLM by default. `ASSISTED_LLM_MAX_CALLS` sets budget per approach/group run, not a global budget across the entire benchmark. `ASSISTED_LLM_TIMEOUT` controls HTTP timeout. The default LLM run may issue multiple calls per group; provider limits apply.

Reports contain actual plan, source records, gold labels, per-candidate evidence for first three candidates, metrics, local/enhanced deltas, LLM call counts/status, and all detailed JSON. Failures preserve local ranking and mark the experiment DEGRADED. `jw-with-constraints` is a controlled Rust Jaro–Winkler ablation with shared hard constraints, **not** exact DWHQuery SQL equivalence. An actual comparison against DWHQ remains an acceptance requirement. No new model weights are introduced.

## Qualification status

Alpha.2 is an implementation increment, not a release qualification. The standalone diagnostic data and mocked provider tests do not prove model accuracy, safety, or production coverage. Rust compilation, real inference, a sealed holdout, more realistic scale distributions and measured added value remain mandatory. Current retrieval scans the acquired RIGHT snapshot; 100k fixtures are not a claim of sublinear search. Conservative Green remains based on unique deterministic evidence. Thresholds for semantic bulk proposals are not calibrated. Missing external reference evidence must not be inferred as fact. The report generator is deterministic and no LLM is required to produce it.
