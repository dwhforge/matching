# Real-source benchmark — 0.10 alpha.2 increment

No Ozon. This increment adds a **host-side** acquisition/benchmark harness, not another matcher. It uses `compile-assisted` and `assisted` from the existing Rust CLI (`PreparedMatcher`). No changes to the Rust library, no external runtime LLM, no new model weights. The expert baseline is a semantic rule over the selected fields; optional one-shot compilation is a separate comparison, not a requirement. Do not interpret the semantic rule as deterministic validation of delivery conditions or legal identity.

## 1. First run

```bash
THREADS=4 bash run-real.sh
# With previously downloaded Qwen embeddings / reranker:
REAL_LOCAL_MODELS=1 THREADS=4 bash run-real.sh
# Optional metadata-only compiler:
ASSISTED_COMPILE_MODE=both COMPILER_BASE_URL=http://HOST:PORT/v1 \
  COMPILER_MODEL=YOUR_MODEL REAL_LOCAL_MODELS=1 bash run-real.sh
```

Three committed, manually transcribed public-source **diagnostic** panels are ready for execution:

| Panel | LEFT | RIGHT | Gold scope |
|---|---:|---:|---|
| A | 1 | 5 | Cheniere 2025 disclosed pricing formula (not individual SPA), outright Henry Hub reference vs basis/other indices |
| RU-A-GRADE | 2 | 8 | actual EIS notice titles via mirrors, historical SPIMEX specifications, same grade and K5 only |
| RU-D | 3 | 4 | actual Russian bank names in published different name views, linked by OGRN |

Each record carries a source URL; `*.meta.json` carries content hashes. The RU-A-GRADE panel uses a historical exchange specification (document mirror, p. 7), **not** verified currently tradable instruments. Neither grade equivalence nor a shared benchmark establishes commercial compatibility or a complete hedge. RU-D is a small controlled same-entity diagnostic, not a representative independent cross-registry benchmark. Labels are expert diagnostic labels, not blinded. No synthetic distractors are added.

Runner produces an archive, `metrics.json`, detailed output per method, timing, `review.json`, input manifest, compile request/plan, and explicit status for unavailable full snapshots. Default exits zero if the ready tests finish even if external acquisitions are missing. Set `REAL_REQUIRE_FULL=1` to make missing full cases a failed run. The acquisition status for full cases is separate from seed runs. `REAL_DATA_DIR` defaults to `results/real-data`.

## 2. Source acquisition and exact execution

Save raw exports locally (including date and filter). The machine running acquisition needs network access; the matching runner can be offline. The Python importer expects actual column names, never guesses that internal IDs have common semantics. `columns` prints available columns; `--field label=...` selects exact source columns. Other `--field` arguments add actual matcher-visible fields (do **not** include oracle identifiers). `--key-column` can be repeated for a stable source-specific key. Without key columns, identical selected field tuples deduplicate; conflicting duplicate keys fail. `--encoding cp1251` / `--delimiter ';'` are supported. Use one fixed input snapshot, and preserve raw sources separately.

### C — FERC 549B / 552

- [549B quarterly filings](https://data.ferc.gov/ferc-form-549b-index-of-customers/index-of-customer-quarterly-filings/): export CSV for one year/quarter (e.g. 2025 Q3). Portal/API dataset 34; API requires key.
- [552 master table](https://data.ferc.gov/form-no.-552-download-data/form-552-master-table/): export same reporting year (dataset 0 at time checked). Optionally page 3 for reporting company scope, separately. API requires key.
- Select shipper legal name from **detail** records, not pipeline or agent name. RIGHT respondent legal name; do not combine respondent and agent. Retain raw IDs/contract evidence for adjudication. The internal shipper ID is not assumed to be an FERC CID. Do not use string equality as gold. A 552 reporting threshold means some shippers may not be represented.

```bash
python3 tools/real_matching.py columns raw/549b.csv
python3 tools/real_matching.py columns raw/552.csv
# Replace COLUMN_* with printed headers; these are not asserted actual column names.
python3 tools/real_matching.py import-csv raw/549b.csv results/real-data/C/left.jsonl \
  --source ferc549b --source-url https://data.ferc.gov/ferc-form-549b-index-of-customers/index-of-customer-quarterly-filings/ \
  --field 'label=COLUMN_SHIPPER_NAME'
python3 tools/real_matching.py import-csv raw/552.csv results/real-data/C/right.jsonl \
  --source ferc552 --source-url https://data.ferc.gov/form-no.-552-download-data/form-552-master-table/ \
  --field 'label=COLUMN_RESPONDENT_NAME'
```

For a more granular C panel, import pipeline-local ID and pipeline as key columns only if rows are unique for the chosen unit of analysis; include verified disambiguating fields as separate fields if desired. Source exports not downloaded or schema-tested in the preparation environment.

### D — FERC EQR / CID or GLEIF

PUDL documents public quarterly Parquet: [data access](https://docs.catalyst.coop/pudl/en/v2026.10.0/data_access.html#ferc-eqr-form-920). Start with contracts or choose actual transactions. DuckDB pushes down the projection; buyer names are aggregated exactly, retaining counts, no fuzzy normalization. `--column` can select the actual buyer field if naming differs. Never substitute the seller CID for buyer identity.

```bash
python3 -m pip install duckdb
python3 tools/real_matching.py eqr 2025q3 results/real-data/D/left.jsonl --table transactions
# For a downloaded parquet, pass --local raw/2025q3.parquet.
# RIGHT option 1: export FERC Company Identifier Listing CSV (dataset 26).
python3 tools/real_matching.py columns raw/ferc-cid.csv
python3 tools/real_matching.py import-csv raw/ferc-cid.csv results/real-data/D/right.jsonl \
  --source ferc-cid --source-url https://data.ferc.gov/company-registration/ferc-company-identifier-listing/ \
  --field 'label=COLUMN_COMPANY_NAME' --key-column 'COLUMN_CID'
# RIGHT option 2 (instead of CID; separate output directory for a separate run):
# python3 tools/real_matching.py gleif raw/gleif-level1.csv.zip results/real-data/D/right.jsonl --country US
```

Use GLEIF [Level 1 Golden Copy CSV ZIP](https://www.gleif.org/en/lei-data/gleif-golden-copy/download-the-golden-copy/) for identity, not parent/child links. The importer filters legal-address country, not nationality or jurisdiction, and preserves all statuses. For international counterparties add countries or use a different RIGHT snapshot. Missing LEI is not no-match proof. Corporate-group matching is a separate future relation and requires Level 2 links plus validity/coverage rules. The PUDL quarterly remote object may be updated; freeze local Parquet or retain normalized snapshot and hashes. The remote extraction path and actual schemas have not been executed here.

### RU-C — EIS supplier names / FNS reference

Export supplier legal entities (not individual entrepreneurs) from [EIS](https://zakupki.gov.ru/); export name and INN from a verified FNS legal-entity reference. A full EGRUL bulk integration is not assumed freely downloadable: [FNS access procedure](https://www.nalog.gov.ru/rn77/service/egrip2/). One public partial reference candidate is [FNS staffing data](https://www.nalog.gov.ru/opendata/7707329152-sshr2019/); archive XML needs extraction to CSV with verified schema and scope. Not all legal entities occur in that dataset. EIS export availability/coverage must be checked in the target environment; no scraping bypass.

```bash
# Expected input CSVs with EXPLICITLY normalized headers from actual exports:
# supplier_id,name,inn (EIS); inn,name (FNS). Only Russian legal entity INNs.
python3 tools/real_matching.py import-csv raw/eis-suppliers.csv results/real-data/RU-C/left.jsonl \
  --source eis --source-url https://zakupki.gov.ru/ --field label=name --key-column supplier_id \
  --oracle-column inn --oracle-namespace RU:INN:LEGAL_ENTITY
python3 tools/real_matching.py import-csv raw/fns-entities.csv results/real-data/RU-C/right.jsonl \
  --source fns --source-url https://www.nalog.gov.ru/opendata/7707329152-sshr2019/ --field label=name --key-column inn \
  --oracle-column inn --oracle-namespace RU:INN:LEGAL_ENTITY
touch results/real-data/RU-C/use-oracle
```

Before declaring an oracle namespace, check identifiers, legal entity type, date, source and uniqueness. INN is not KPP, and branches are not necessarily separate legal entities. Nonintersection is unlabelled, not negative. The code does not validate all national identifiers; that belongs in source-specific import/validation.

### RU-D — scalable Russian-language alternative: CBR / GLEIF

This is a concrete financial-sector alternative to industrial counterparty master; not a replacement for EIS or FERC. CBR publishes its credit institution registry with OGRN. GLEIF Level 1 can contain the FNS/EGRUL registration identifier (`RA000499`), which is kept outside the matcher. No cross-authority ID equality. Start with both current snapshots and filter/review historic status if necessary.

```bash
python3 tools/real_matching.py cbr results/real-data/RU-D/left.jsonl
# Reproducible alternative: --input raw/cbr-fullcolist.html
python3 tools/real_matching.py gleif raw/gleif-level1.csv.zip results/real-data/RU-D/right.jsonl --country RU
touch results/real-data/RU-D/use-oracle
```

The overlap is measured, not assumed. There is no negative gold for companies missing from GLEIF. Matching sees names only; oracle identifiers are never in fields or compiler request. Names can be Cyrillic or transliterated. The full CBR and GLEIF sources have not been executed in preparation; adapters have isolated parser tests. Industry alternative: a verified OREM participants export joined to a suitable legal-entity registry; use the same CSV importer, no assumed downloadable source.

### RU-A — fuel procurement vs exchange

Seed is runnable with `RU-A-GRADE`, a deliberately narrower condition. Full `RU-A` needs separately acquired actual line items (not whole notice titles) and product specifications including delivery terms, standard, grade, season, ecological class, dates. Export line descriptions from EIS and actual exchange specifications from [SPIMEX](https://spimex.com/). Split lots into actual items; do not invent a season or delivery point from product name. Use CSV import as in C with `--field label=... --field delivery=... --field standard=...` etc. The historical seed document is from a public mirror; do not mix dates and assert a current price or current tradability. For full compatibility a human may mark only explicitly inconsistent pairs as dangerous, leaving the rest unjudged.

### A full / B optional

A: obtain individual contracts from [DOE LNG contract archive](https://www.energy.gov/hgeo/articles/document-center-lng-contracts) and record the exact source, effective date, benchmark formula and extracted clauses before comparison. RIGHT: [ICE Product Codes CSV](https://www.ice.com/api/productguide/info/codes/all/csv), enrich with specs; CME catalogue export may require login. Catalog labels alone are insufficient to infer settlement/exposure. Keep extraction a distinct data-preparation stage. B was not selected for initial runs; optional `run B` supports equivalent-instrument criterion after real ICE/CME exports and labels. Neither full A nor B are acquired/qualified.

## 3. Gold and metrics

Input records are JSONL with `id`, `fields` (strings or null; must include `label`), `source`, optional `oracle_id`. The importer saves adjacent `.meta.json` with checksum. Files are immutable by convention and validated on read. Use `--limit` / `REAL_LEFT_LIMIT` for deterministic hash sample, not first N alphabetic rows; all RIGHT remains in memory (the current Rust engine full-scans; plan memory/time accordingly). `review.json` pools candidate IDs for unjudged LEFT across methods, not exhaustive negatives. To measure retrieval misses, independently look outside the candidate pool. Sample selection must not be based only on found gold. A separate blinded holdout is needed for acceptance.

`labels.json` maps LEFT IDs to an object, for example:

```json
{"left-id":{"expected_ids":["right-id"],"dangerous_ids":["wrong-id"],"evidence":"registry/contract reference and review rationale","complete":false}}
```

`complete=true` requires exhaustive adjudication against the actual RIGHT snapshot for that query. An absent label is unknown; an empty positive list with `complete=false` is not a true no-match. `--oracle` needs matching declared namespaces. Gold IDs are not included in plan compilation, and oracle values are not in matcher fields. The CLI carries expected/dangerous IDs for reporting, not ranking. Metrics separate positive hit@1/5, any/all-known-pair retrieval coverage counts, known wrong top1, known correct/incorrect/unknown Green, and time. Unjudged Green is not counted as correct or incorrect. No accuracy/qualification claim for unlabelled data or small seeds.

Run a specific acquired case:

```bash
python3 tools/real_matching.py run D results/real-data/D/left.jsonl results/real-data/D/right.jsonl results/real-d-review --limit 200
# after independently adjudicating a fixed sample, rerun into new directory:
python3 tools/real_matching.py run D results/real-data/D/left.jsonl results/real-data/D/right.jsonl results/real-d-labeled --limit 200 --labels raw/d-labels.json
```

For a full benchmark, run `REAL_REQUIRE_FULL=1 bash run-real.sh` after preparing all six full case directories; full B is intentionally optional. Data adapters and Python tests only were executed in preparation, no cargo/network/matching models available. Do not treat shell/parse success as a Rust/model benchmark result.
