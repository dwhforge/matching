# Assisted Matching 0.10 — acceptance candidate (alpha.1)

## Scope

A host-neutral Rust candidate generator/ranker for LCI and DWHQuery. No UI, database driver, mapping publication, new neural model or automatic KeyMap writes. The three descriptions and field names, with optional registered catalog metadata, are the only compile-time request. Real records, reference values and gold labels stay local. A validated plan is serializable and reusable. Existing research APIs remain for regression; new consumers should use the assisted facade only. This is an incremental implementation, not a qualified release.

## Public API and integration contract

```rust
use dwhforge_matching::*;
// Host obtains data, supplies stable IDs, and holds the approved plan.
// request: CompileRequest; compiler: &mut dyn ContextCompiler
let plan = compile_context_plan(request, compiler)?;
// right: Vec<Record>; snapshot: ReferenceSnapshot
let prepared = PreparedMatcher::prepare(plan, right, snapshot, None)?;
let options = SearchOptions::default();
// left: Record with host-stable identity (e.g. encoded composite mapping key).
let shortlist = prepared.retrieve(&left, options, None)?;
let retrieval = shortlist.result(); // raw shortlist, right universe and exclusions
let ranked = prepared.rank(&shortlist, options, None)?;
// ranked.candidates[].right_id identifies a real registered RIGHT row.
// Host resolves output columns, confirms individually or in bulk, undoes, saves.
```

`ContextCompiler` can be implemented by either host or an application-level LLM adapter. The CLI uses an OpenAI-compatible endpoint during compilation only. `AssistedPlan::compile` validates field bindings and catalog namespaces. It does not prove that the LLM interpreted the business task correctly. Rules are conjunctions of typed equality, canonical equality, strict literal/calendar identity, explicit quantity comparison, conditional similarity, or directed relations. No arbitrary code or data dictionary is accepted. The initial strict-identity parser recognizes RU/EN month/year syntax and preserves other tokens; it is not a general learned structural discovery engine. The rule is inappropriate for translation-tolerant names. Explicit short-year century is required for that normalization.

`PreparedMatcher` binds an immutable RIGHT dataset and reference snapshot. `Shortlist` borrows its owner, is not deserializable, and cannot be replayed against another preparation or different options. No assumption that top-k exhausts the compatible universe. Missing/ambiguous reference values remain candidates; known mandatory conflicts exclude them. Stable IDs are unique; duplicate names with distinct IDs remain distinct. Optional `Embedder` builds the dense index once in batches, with identical encoder identity at retrieval. This implementation scans all acquired RIGHT rows, then sorts; no ANN or SQL pushdown yet. Scope and snapshot consistency must be established by host. The host should not use unstable row numbers as persistent IDs, nor mix rows sharing one mapping key but contradictory context. Source key construction and duplicate-key evidence reconciliation stay with host (as in DWHQuery). Reference revision identifies the supplied snapshot, not an automatically verified external transaction. Rebuild on plan, data, catalog or fact changes.

`ContextScorer` is a model-agnostic optional adapter, accepting selected comparison text, condition and direction. Scores are in [0,1], not calibrated probabilities. CASE cosine is linearly scaled; Qwen reranker uses its existing score. FRIDA configuration isolates the retrieval effect (same lexical ranker as fuzzy); CASE/reranker configurations preserve FRIDA retrieval and change ranker. Optional existing GLiNER/GLiClass adapters yield soft score only, abstain at 0.5 if evidence is incomplete; no new models. Missing model files and compiler errors are explicit failures. `Green` is intentionally conservative (one fully deterministic match and no other compatible candidate); yellow/red are suggestions, including ambiguous or weak candidates. No automatic decisions. The product precision/coverage tradeoff requires independent calibration; 70% green is a research target, not a property of alpha.1.

## External catalogs / SCD2

Host projects its own tables, CSV, dbt seeds/models or other source to `CatalogRow` with namespace, alias, stable canonical_id and `Validity {from,to}`. Intervals are half-open `[from,to)` with open ends allowed. Codes from distinct namespaces are never compared directly; alias normalization is case/space only. Overlap mapping to different IDs is ambiguous. Missing date for temporal aliases remains unresolved. Dates are validated ISO YYYY-MM-DD. `HostFact` provides versioned directed relations bound to a rule index, stable LEFT ID, stable RIGHT ID and validity. The host owns confirmation, correction and revocation; replace the reference snapshot to apply feedback. Ensure left_id encodes the complete mapping key including region when required. An exclusive fact may refer to a RIGHT outside current scope; no substitute owner is inferred. No model can manufacture a fact. This is an in-memory snapshot contract, not dbt or PostgreSQL integration.

## DWHQuery consumer boundary

- `Record.id` is opaque. Use serialized full LEFT tuple as stable source ID, and a stable target identity (or reversible snapshot-local identity with a host mapping to target tuple).
- DWHQuery retains current `MatchingPlan`/KeyMap review/publication owners. Adapt on the Rust side after qualification, not by adding another workspace. Outputs are materialized from the host's registered RIGHT row, never generated by the model.
- `host_contract.rs` contains consumer-contract unit/integration tests using DWHQ-like tuples and LCI compiler ports, not a linked build of DWHQuery. The actual adapter and cross-repo E2E are out of scope until acceptance.

## Running

From this root (existing 0.9.1 model directories can be reused):

```bash
cargo test -p dwhforge-matching --test host_contract
THREADS=4 ./run.sh
```

Without `COMPILER_BASE_URL` and `COMPILER_MODEL`, the run is explicitly expert-control only. To evaluate actual compilation, configure your real existing OpenAI-compatible endpoint and model, then:

```bash
ASSISTED_COMPILE_MODE=both THREADS=4 ./run.sh
```

The compiler can use `COMPILER_API_KEY`, `COMPILER_EXTRA_JSON`, `COMPILER_TIMEOUT`, `COMPILER_MAX_TOKENS`, `FORCE_RECOMPILE`; credentials are not included in the saved API request or passed to the assisted Rust CLI. No invented endpoint defaults. Successful LLM plans are cached by request, prompt and compiler config. Control and LLM runs are separated. For a fast deterministic-only smoke matrix (legacy conditional/composite still run with their selected methods):

```bash
ASSISTED_COMPILE_MODE=control ASSISTED_APPROACHES=deterministic,fuzzy \
ASSISTED_SCALE_APPROACHES=deterministic,fuzzy \
CONDITIONAL_APPROACHES=fuzzy COMPOSITE_APPROACHES=fuzzy THREADS=4 ./run.sh
```

Full new matrix defaults to `deterministic,fuzzy,jw-with-constraints,frida,fuzzy-case,frida-case,frida-reranker`; scaling defaults to `deterministic,fuzzy,frida`. Optional `frida-gliner`, `frida-gliclass`, `frida-gliner-gliclass` in `ASSISTED_APPROACHES` use the existing GLINER_DIR/GLICLASS_DIR (build flags inferred). They are not defaults. On CPU encoding 100k RIGHT with FRIDA can be expensive; the run measures actual build and retrieval costs. Old regression matrix is retained. Run output: `results/conditional-*.tar.gz` including `assisted/README.md`, per-group control/LLM `report.md`, exact `suite.json`, compiler prompt/request/plan, per-method predictions with evidence, metrics, resources and model hashes. Legacy documents remain in `documents/`. No generated data is fed to compiler.

## Acceptance state

| Requirement | Implementation / remaining work |
|---|---|
| Context Compiler | Rust validated compiler port + actual HTTP compile-time runner; LLM semantic correctness needs measured run |
| Retrieval separately from ranking | API and metrics implemented; full scan and dense fusion, performance unmeasured |
| RU/EN, unknown identifier, no match, composite/temporal | 12 diagnostic groups, 92 queries incl. 60 scale queries; prior pair suites retained |
| User catalogs / historical relations | In-memory, host-projected, per-record date; tests provided |
| DWHQ/LCI API | Host-contract tests; actual cross-repo adapter deliberately absent |
| General structural discovery | Not complete; conservative calendar/literal identity only |
| Evidence for neural value | Methods and ablations executable in harness; no measured results yet |
| Acceptance thresholds | Not qualified: independent holdout, corridor calibration, robust scale and model results pending |
| Documentation | Deterministic generated report per group; errors recorded |
| Rust build and runtime | Must be run on target host; no Cargo or model weights in packaging environment |

Do not label this alpha a completed 0.10 acceptance release. `qualification.json` deliberately reports NOT_QUALIFIED even if all diagnostic runs execute. No promotion to DWHQuery until acceptance is verified on independent representative data. Neither a mocked consumer test nor a diagnostic synthetic scale test proves production quality.

For the compile-only external LLM boundary and controlled CASE experiments, see [CASE-STUDY.md](CASE-STUDY.md).
