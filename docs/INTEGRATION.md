# LCI / DWHQ integration

Both hosts depend on the same Rust library. No dependency on DWHQ's SQL engine, UI, project model or storage. Reuse of a low-level engine crate remains optional until a concrete benefit is established. The test CLI consumes the public API.

```rust
use dwhforge_matching::{CandidateIndex, LearningServices, MappingState};

// Context and records are constructed by the host from its mapping definition.
let mut state = MappingState::new(context)?;
let index = CandidateIndex::build(right_records, None)?;
let candidates = index.search(&state, &left_record, 10, None, None)?;
state.record_batch(user_feedback)?;
let report = state.retrain(&learning_config, &validation, LearningServices::default())?;
// The host commits state atomically and applies its own mapping workflow.
let bytes = serde_json::to_vec(&state)?;
```

Use `Some((encoder_id, &mut encoder))` at index construction and query, and the same identity in ProjectionConfig. Model identity must represent exact weights/tokenizer/preprocessing; the full runner hashes encoder artifacts. A model may be shared across mappings by its host, but each MappingState owns independent learned knowledge. A model change requires retraining/rebuilding the relevant index. `k` is a budget per retrieval source, not a hard output count. Exact decisions in the RIGHT catalog are included. Search is exhaustive; large-catalog latency and memory are not yet qualified.

`MatchingContext` includes side schemas, dimension policy, semantic dictionary and field bindings. Exact dimensions bind one typed field per side. Multiple fields are represented by multiple dimensions; semantic dimensions may bind several fields. Null/missing values leave incomplete evidence. Unbound fields affect retrieval text only. An open-vocabulary dimension can use provisional extracted evidence, but unknown relationships are not auto-matched.

`MappingState::evaluate` returns active `decision` and optional separate `model_assessment`. Model-only suggestions can reorder REVIEW candidates but cannot override an active decision. `evaluate_raw` excludes decision memory for quality assessment. Confirmed feedback remains authoritative even if the semantic policy disagrees; the host must decide whether such overrides are allowed in its mapping workflow. `record_batch` and `undo` are explicit host actions. An undo revokes aliases that lose evidence and invalidates a projection trained on removed decisions; unrelated accepted aliases survive. Rollback affects learned state, not user decisions.

`retrain` uses candidate state; alias admission requires multiple independent support groups, strict gain on validation, and no protected correctness regression/new false MATCH. Contrastive projection learns a low-rank residual metric over frozen embeddings and has a separate ordering gate. No base-model weight fine-tuning. Gate protection is measured on provided examples, not a guarantee on unseen data. If validation is empty, a stable group split selects validation from feedback; host-provided group IDs must correspond to genuine clusters. Too little evidence returns an explicit no-update status. Existing concept definitions are not automatically expanded or policy-altered by learning.

`LearningServices` accepts optional native model references. LLM proposes context or aliases; the context is a draft validated by `compile_context`, not a verified ontology. A host must review/approve generated context and decide which data to expose. Current providers are local CPU only. The combined test turns off models after persisting knowledge; offline predictions are authoritative, model suggestions are no longer available.

Host owns user/session authorization, atomic writes, trusted state bytes, schema lifecycle, concurrency and mapping cardinality. State serialization is not a security boundary. No external HTTP provider or Python runtime. No integration changes have been made to either LCI or DWHQ.

## 0.4 provider boundary

`IsolatedKnowledgeProvider::new(executable, args, timeout)` implements the same KnowledgeProvider trait without loading llama.cpp into the host. The worker reads one `KnowledgeRequest` JSON from stdin, invokes `serve_knowledge_request`, and returns one typed JSON response on stdout. For production packaging, expose a private worker command in the host binary or package a separate executable; the test CLI demonstrates the first pattern. Configure stderr capture and avoid raw diagnostics for sensitive records. A native crash or timeout is returned as a provider error; context compilation fails explicitly, while alias learning can proceed using deterministic evidence and records the provider error in LearningReport. The current worker is one-shot, not a persistent pool.

`MappingState::pending_aliases()` exposes repeated but not independently validated terminology. `Evaluation.feedback_assessment` and `Evaluation::suggested_decision()` expose suggestions independently of the authoritative decision. Conflicting model and feedback hypotheses resolve to REVIEW. Pending knowledge is never used by `evaluate_raw`, the promotion gate or projection training. Recompute it after changing feedback. Consumers must still treat all non-authoritative suggestions as requiring review.
