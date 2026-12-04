# Matching 0.10 — critical acceptance matrix (standalone)

**Repository baseline:** `dwhforge/matching@494a5381e83dda06dcc5e4b4be054d6c3129e996`.
No DWHQuery dependency. No new model families; optional existing FRIDA/CASE/reranker.
All fixtures are synthetic diagnostics, **not blinded production-quality holdout**.

## Scope

`tools/critical_fixtures.py` defines independently runnable panels: 117 RU/EN
energy-and-commodity-operation queries, each with nine dangerous contrasts;
a separate broad natural-gas industry multi-match case; the **same LEFT and
RIGHT with opposite criteria** (product only vs operation only); same-entity
vs parent vs subsidiary (in a named region); company + region + function;
unknown owner and absent region (review); SCD2 as-of boundary; four mandatory
dimensions with one conflict; Russian-only gas operations; the Tomsk organization
contrast; futures/basis/option/benchmark distinctions; and 100,000 RIGHT with
close-name competitors.

In a small industry-only panel every correct candidate fits within 30, so
`Recall@30` does not prove retrieval works at scale. The 100k panel is
synthetic and mostly simple filler, NOT representative production difficulty.

The original `fixtures/real/A`, `RU-A-GRADE`, `RU-D`, and optional full C/D/RU-C
remain in `run-real.sh`. They **must** be run separately or via the optional
`RUN_REAL=1` switch, and their acquisition/label gaps must be recorded.

## Execute from the matching repository

```bash
# No model weights: deterministic Rust vs fuzzy/Jaro; Python and Rust tests
THREADS=4 ./run-critical.sh

# Existing FRIDA/CASE/reranker weights, if installed:
CRITICAL_LOCAL_MODELS=1 THREADS=4 ./run-critical.sh

# Actual independent LLM-only comparison. One OpenAI-compatible Chat Completions endpoint.
# This is a direct model matching baseline, NOT ASSISTED_COMPILE_MODE=llm.
LLM_ONLY_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_ONLY_MODEL=YOUR_MODEL LLM_ONLY_REQUIRED=1 THREADS=4 ./run-critical.sh

# Focus one panel before paying for 117 * (LLM requests):
LLM_ONLY_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_ONLY_MODEL=YOUR_MODEL LLM_ONLY_REQUIRED=1 ./run-critical.sh --panel critical-trading-instruments

# Optional additional compile-time LLM, on the SAME critical panels:
ASSISTED_COMPILE_MODE=both COMPILER_BASE_URL=http://127.0.0.1:8000/v1 \
COMPILER_MODEL=YOUR_MODEL ./run-critical.sh --panel critical-org-unit-region

# Separately, existing real-data diagnostic and full-snapshot acquisition:
THREADS=4 ./run-real.sh
```

Set `LLM_ONLY_API_KEY` when required. `--llm-chunk 200` / `--llm-max-calls
1000` configure exhaustive chunk scanning and its cost budget. For 100k
RIGHT this means ~500 chunk calls **per LEFT** and an optional final re-rank,
so measure resources and budget before attempting. This is LLM-only orchestration
and explicitly **does not** use lexical or embedding retrieval from Matching.
If budget or context is exhausted the result is `INCOMPLETE`, never a pass.

## Fairness and interpretation

- Compile-time LLM sees task descriptions, schema and registered catalog
  metadata only — no source examples, domain value lists or labels.
- LLM-only sees the **same task**, raw LEFT and all RIGHT records (chunked when
  necessary), registered catalog metadata and authorized snapshot facts.
  It never gets gold, wrong labels, expert control rules or a Rust shortlist.
- Opaque candidate IDs prevent a leak from synthetic fixture labels.
- LLM-only returns ranked IDs, `match/review/no_match`, and short reasons.
  Outputs referencing nonexistent IDs fail; timeouts/budget failures are
  recorded as failures/blocked, not scored as abstentions.
- Deterministic, fuzzy and FRIDA methods run through the same Rust CLI.
  Each Rust query logs retrieval and ranking separately. `llm_calls==0` for
  Matching runtime. Compile-time LLM, if enabled, is a distinct comparison.
- **Independent LLM-only has no retrieval stage.** Its Hit@30 must **not** be
  presented as retrieval recall; models inspect the whole catalog in chunks,
  then potentially return only a sparse list. Compare final answer metrics,
  time/tokens/cost, and monitor missed correct records.
- Some queries contain multiple acceptable gold IDs or intentionally have no
  independently proven positive. `no expected_ids` is **not** a certified
  negative; review/rejection performance needs independent adjudication.
- Parent/child scenarios use synthetic snapshot facts. Model must not infer
  these legal relationships without supporting facts. All facts presented to
  LLM-only are the same registered host facts available to Matching.
- This is diagnostic, not a calibration set. Never tune thresholds against
  these cases and then claim sealed-holdout performance.

## Qualification gates

Do **not** declare Matching production-ready on this suite. This suite is the
first executable acceptance stage. Required further gates: independent sealed
labels (including no-match and dangerous false positives), several real-data
snapshots, scale with hard distractors, model identities/hashes, memory and time,
reliability over repeated runs, `Recall@30` and ranking tracked separately,
false-green rate and uncertainty calibration, and comparison with direct LLM.

`status.json`, `summary.json` and per-panel `control/*.json` retain statuses,
full ranking explanations, source records, elapsed resources and outcomes.
`llm-only-raw.json` stores responses, counts and timings. Environment file
records versions and configured model names, not credentials.

## Known limitations, deliberately explicit

- Not yet integrated as the default `run.sh`; use `run-critical.sh`.
- No live FERC/EIS/FNS acquisition performed by this patch. `run-real.sh`
  already documents acquisition and can separately run those snapshots.
- The benchmark does **not** add Splink or Dedupe yet.
- E2E through LCI/DWHQuery is excluded deliberately from this round.
- Local models/CLI were not executed in the preparation environment because a
  complete matching repository checkout and model weights were unavailable.

## Energy-only acceptance suite (December 2026)

The earlier CPU/microprocessors fixture has been deliberately **removed**. The 117
contrast queries now cover 13 different energy and commodity value-chain
operations, nine Russian/English variants per operation. Gold is **same business
operation**, not broad energy-sector membership; ambiguous umbrella classifications
are evaluated separately in `critical-broad-gas-industry` (multi-positive gold).

The additional mandatory panels are:

- `critical-ru-tomsk-legal`: `Газпром трансгаз Томск` vs `Газпром добыча Томск` as a dangerous same-place, similar-company-name negative. `ООО ГТТ` is *unadjudicated*: never pretend its exact identity has been verified.
- `critical-ru-tomsk-operation`: extraction vs mainline transportation; region overlap is not legal identity.
- `critical-ru-gas-operation`: Russian-only distinctions among extraction, transport, distribution, processing, preparation and underground storage.
- `critical-trading-instruments`: exchange product type, benchmark and delivery month; no hardcoded symbol dictionary.

Synthetic labels for real-sounding organizations are *diagnostic hypotheses*,
not legally verified evidence of their registration, ownership, aliases or changes
through time. For real-world corporate gold, obtain historical registry facts and
reconcile at a stated date before sealing any holdout. The benchmark does not
provide those facts to the model implicitly.

The LLM-only implementation is an **exhaustive chunked** comparison. It is not
an agent with independent retrieval tools. Very large RIGHT requires a high
explicit request budget and can be costly; shortfalls are reported INCOMPLETE.
Unconfigured LLM endpoints are BLOCKED, not evidence of superiority.
