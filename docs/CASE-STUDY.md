# CASE: controlled diagnostic study (alpha.3 increment)

Base: `dwhforge/matching` main, `dd6b4585bb98e196e406934aed6ee26b0b34b1db`.

## Objective

Determine whether CASE can respect an individual required aspect, whether combining
independent conditions masks conflicts, and whether exact, explicitly requested
quantity comparison improves ranking. No new model weights, domain identifier
vocabulary, training, or DWHQuery changes. CASE is an experimental ranking signal,
not a proof of equivalence. No thresholds are fitted on this suite.

## Run

```bash
THREADS=4 ./run-case-study.sh
# deterministic control, no weights:
CASE_OFFLINE=1 ./run-case-study.sh
# optional compiler using the same existing endpoint configuration:
ASSISTED_COMPILE_MODE=both THREADS=4 ./run-case-study.sh
```

If models are elsewhere, set `QWEN_EMBED_DIR` and `QWEN_RERANKER_DIR` to the
existing directories. They are the same weights as alpha.2. No auto-download.
`ASSISTED_COMPILE_MODE=both` requires `COMPILER_BASE_URL` and `COMPILER_MODEL`,
optional `COMPILER_API_KEY`. Each task is compiled once (or loaded from cache),
then the saved plan is executed by Rust across every requested approach. The
compiler receives only descriptions, schema and catalog metadata; no labels,
examples or RIGHT/LEFT rows. Runtime LLM ranking is rejected by the assisted CLI.
`RUN_CASE_STUDY=1 ./run.sh` adds the study to the full regression suite. The
legacy experimental `rank_enhanced` method is retained for regression only,
not the intended consumer contract. DWHQ and LCI should call `rank`.

## Methodology

- Joint instruction: plain Qwen, instruction-aware Qwen, both CASE prompt orders,
  Qwen reranker and lexical baselines. CASE uses the existing raw residual
  implementation, cosine rescaled `(cosine+1)/2`; no inference changes.
- Split: independent type/material/quantity instructions; mean vs minimum of
  per-rule scores (minimum is an ablation, not a hard semantic reject).
- Aspect-only: isolate volume, mass or length instruction.
- Quantity: select an explicit dimension, exact deterministic normalization of
  one unit-qualified decimal, then apply remaining semantic rules.
- Strict switching: identical LEFT and RIGHT under two different criteria, with
  different unique preferred candidates and no universal winner. Both score
  differences must be strictly positive in their respective directions.
- Paraphrase: same criterion, different wording, inspect winner and score gaps.
- Missing and ambiguous quantities stay REVIEW. A preferred candidate is not
  necessarily a fully proven identity (especially the original pipette example
  with unspecified LEFT material).

The panels are intentionally small (all compatible candidates fit TOP-30), so
failure cannot be blamed on shortlist truncation. The full assisted benchmark
now also compares fuzzy retrieval + CASE with FRIDA + CASE. This is a separate
retrieval ablation, not a proof of quality on a real 100k-record corpus.

## Quantity rule (experimental)

```json
{"kind":"quantity","left":"item","right":"label","dimension":"volume"}
```

Recognizes a bounded RU/EN set of SI unit spellings for volume, mass and length.
E.g. `100 µL`, `100 мкл`, `0.1 mL` and `0,1 мл` normalize exactly (decimal
coefficient and exponent, no binary floating point). Only a known unequal
quantity in the selected dimension is a hard conflict. Missing units, ranges,
multiple quantities in the same dimension, compound expressions, ambiguous
thousands separators and unsupported syntax do not prove a conflict. Different
dimensions are unresolved for this operator: a mass value alone does not tell
us the volume. An explicit quantity rule is required; ignoring capacity means
omitting that rule. The operator assumes the sole extracted quantity of the
selected dimension actually represents the intended attribute; it does not
resolve arbitrary natural language, packaging hierarchies or units of count.
For unstructured fields where that assumption is not valid, use a semantic rule
or a dedicated typed attribute supplied by the host. No universal extraction
or production suitability is claimed.

## Artifacts and acceptance

One `results/case-study-*.tar.gz` with per-panel reports, raw outputs and plans,
compiler metadata, exact model identity, ranking/retrieval counters, timing,
resources, switch metrics and qualification status. `status.json` includes
FAILED/BLOCKED outcomes; an incomplete run exits nonzero. The reports show every
candidate's rule evidence and explicitly excluded IDs on these complete panels.
The report's gold IDs are preferred proposals; review IDs are not hard negatives.
Compare accuracy and dangerous top-1 on the same panel and same method before
and after each intervention. No Green promotion or threshold tuning is included.
The suite is diagnostic, not a closed holdout. Production qualification,
calibration, realistic large-scale retrieval and DWHQ integration remain open.
