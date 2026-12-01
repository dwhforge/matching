# dwhforge-matching 0.7.0 — intent-only matching compiler test candidate

Rust workspace для LCI и DWHQ. Два crate: `dwhforge-matching` (библиотека) и `matching-test-cli` (тестовый потребитель). Единственная модель структурированной записи, никакого отдельного текстового движка и compatibility layer.

**Статус:** исходники полного тестового кандидата; Rust-сборка и реальная работа нейросетевых моделей в среде подготовки не подтверждены (нет rustc/cargo). Запуск ниже предназначен для первого интегрального испытания на машине с Rust. Не production release.

## Один консолидированный прогон (0.7)

```bash
# Использовать фактически работающий адрес своего OpenAI-compatible сервера.
export COMPILER_BASE_URL='http://YOUR_HOST:YOUR_PORT/v1'
export COMPILER_MODEL='ornith_35b'
THREADS=4 ./run-batch.sh
```

`run.sh` — alias полного batch. Старые regression/feedback/scale тесты и новая intent matrix выполняются одним запуском; один архив `results/batch-*.tar.gz`. Компилятор получает только три текстовых описания и физические имена полей, **без примеров данных**. Планы кешируются и переиспользуются всеми runtime-конфигурациями. Существующие веса переиспользуются; при их наличии скачивать заново не нужно. См. [docs/COMPILE.md](docs/COMPILE.md) для режимов offline/replay/resume, критериев hard-negative quality gate и подробного контракта.

Если нужна только прежняя регрессия: `./run-full.sh`. Если нужна только новая матрица: `./run-compile.sh`. Старые Qwen2B/Ru-Jev/Kev эксперименты не входят в стандартный 0.7 batch. Для первой сборки Rust/Cargo могут потребоваться сеть и зависимости toolchain; при исполнении Rust использует локальные веса, а сильная LLM вызывается исключительно на Compile Time.

Существующие веса можно указать переменными:

| Переменная | По умолчанию |
|---|---|
| `V4_ROOT` | `/app2/dwh/semantic-matching-v4` |
| `MODEL2VEC_DIR` | `$V4_ROOT/models/static`, если существует; иначе `models/static` |
| `FRIDA_CHECKPOINT` | `$V4_ROOT/models/frida` при наличии; иначе локальный download |
| `FRIDA_DIR` | `models/frida-onnx` (экспорт с manifest, не исходные веса) |
| `GLINER_DIR` | `models/gliner` (`fastino/gliner2.5-multi-v1`) |
| `GLICLASS_DIR` | `models/gliclass` (`knowledgator/gliclass-modern-base-v3.0`) |
| `LLM_MODEL` | `models/qwen/Qwen3.5-2B-Q4_K_M.gguf` |
| `DOWNLOAD_SMALL_LLM=1` | Дополнительный Qwen3.5-0.8B; `LLM_SMALL_MODEL` переопределяет путь |
| `THREADS`, `LLM_CONTEXT`, `LLM_MAX_OUTPUT` | 4, 16384, 2048 |
| `THINKING_PREFILL` | 1 (Qwen3.5 non-thinking ChatML) |

`run-full.sh` (исторический regression runner) сначала проверяет ядро, затем все features вместе. При проблеме общей сборки пытается собрать доступные backend'ы по отдельности. Самостоятельный legacy запуск создаёт `results/full-*.tar.gz`. Runtime использует локальные веса; сетевые запросы к LLM/HF в библиотеке не нужны. Для строгой изоляции после подготовки и сборки запускайте CLI под сетевыми ограничениями ОС.

### Что измеряет прогон

- Старые контексты и сценарий двух последовательных адаптаций 0.2, включая откат; 48 многополевых и типизированных проверок, RU/EN/межъязыковые записи, смена контекста legal identity / corporate group.
- Baseline без моделей, автоматическое разделение feedback по группам, сравнение Model2Vec и FRIDA (отдельные индексы), контрастивная проекция на двуязычном наборе и старом ranking-наборе.
- GLiNER, GLiClass и их каскад: извлечение из полей по заданной схеме, влияние гипотез на ранжирование, попытка допуска гипотез в приобретаемые алиасы.
- LLM: создание контекста по цели/схемам/неразмеченным примерам, предложения алиасов из feedback в заданном и сгенерированном контекстах. Combined: FRIDA + GLiNER + GLiClass + LLM + два цикла нативного обучения.
- Независимые контрольные пары до и после каждого цикла, retrieval hit@1/5, отдельное качество предложений модели, качество активных решений по языкам, save/reload, повторное сопоставление после выгрузки моделей, rollback при наличии активированного обновления.

`status.tsv` — статус **исполнения**, а не качество. `OK` означает завершённый сценарий, включая корректно отклонённую адаптацию; `summary.json` и `stage-*-training.json` содержат качество, принятые/отклонённые гипотезы. `FAIL` и `BLOCKED` не скрываются; общий exit code ненулевой. Строгие старые сценарии требуют совпадения с эталоном. Для ML нет фиктивного требования 100%: оцениваются реальные результаты, включая отсутствие прироста. `*.log` сохраняют ошибки сборки и выполнения. `Cargo.lock` копируется в результаты после resolution для воспроизводимости.

## Архитектура

- `Record`, `FieldValue`, `MatchingContext`: N→M полей, типы значений, независимые привязки физических полей к семантическим измерениям. Exact измерения для кодов, дат, десятичных значений; семантические измерения для словаря и моделей.
- `MappingState`: одна активная конфигурация, история feedback, защищённая validation, принятые алиасы с происхождением, обученная проекция. Решения пользователя не изменяются от обучения.
- `LearningServices`: опциональные `Embedder`, `SemanticProvider`, `KnowledgeProvider`. Один `retrain` для всех способов адаптации. Непроверенные гипотезы не получают права изменить итоговый MATCH.
- `CandidateIndex`: кэш RIGHT embeddings, fuzzy/semantic/adaptive RRF; поиск пока полный scan. Не ANN. Модели переиспользуются в одном процессе; кэш извлечения ограничен.
- `KnowledgeProvider`: компиляция контекста с точным сохранением схем/цели; проверка сгенерированной конфигурации. Host должен подтвердить семантику перед использованием. Не предполагается, что модель знает реальные корпоративные связи.

Подробности: `docs/INTEGRATION.md`, `docs/VERIFICATION.md`.

### Отдельные диагностические команды

```bash
cargo test --workspace
cargo build --release -p matching-test-cli --features static-model
bash run-core.sh
# Полный тестовый сценарий (выбор моделей через env):
target/release/matching-test-cli experiment fixtures/v03/bilingual-baseline.json results/manual
```

Тестовые наборы содержат реальные наименования как примеры строк и **условные эталонные записи каталога**, не актуальную выписку из реестра юридических лиц. Двуязычная обучающая выборка небольшая; выводы о промышленной точности и масштабируемости делать рано.

## 0.4: следующий тестовый инкремент

Веса и их пути не изменены. Для повторного запуска поверх существующего каталога моделей скачивание не требуется.

- LLM: ограниченные схемы GBNF, отдельные контракты context/aliases, сборка контекста в Rust, единственный accept, остановка на полном JSON, лимиты и диагностика.
- LLM worker: отдельный процесс CLI; `LLM_WORKER_TIMEOUT` (секунды, 300 по умолчанию), `LLM_DEBUG_RAW=1` сохраняет сырой вывод в stderr. Full runner включает raw diagnostics; для конфиденциальных данных установите `LLM_DEBUG_RAW=0`. Один процесс на запрос, модель загружается заново.
- Automatic learning: подтвержденные решения применяются сразу, повторяемые алиасы без независимой проверки дают только REVIEW-подсказки, проверенные алиасы — активное знание. Pending сохраняется, но очищается при изменении feedback/rollback; повторный retrain восстанавливает актуальные подсказки.
- Cascade: сохраняет также прямые concept-level spans GLiNER; конфликтующие гипотезы обрабатываются существующим фильтром, оценки разных моделей не усредняются.
- Projection: независимый нормализованный margin в дополнение к правильности порядка, без инверсии ранее правильных пар.
- Benchmark: coverage, selective accuracy, unsafe suggestions, MRR по возвращённому списку; отдельная диагностика relation на v4 test split и synthetic scale probe 1k/10k/100k. Это не новый независимый ML holdout и не измерение всех моделей на больших объёмах.

```bash
THREADS=4 BENCH_TIMEOUT=30m LLM_WORKER_TIMEOUT=300 LEGACY_LLM_TESTS=1 bash run-full.sh
```

Для узкого прогона LLM:

```bash
cargo build --release -p matching-test-cli --features llm
export LLM_MODEL=models/qwen/Qwen3.5-2B-Q4_K_M.gguf
export THREADS=4 THINKING_PREFILL=1 LLM_DEBUG_RAW=1
for name in bilingual-llm-only bilingual-baseline; do
  target/release/matching-test-cli experiment "fixtures/v03/$name.json" "results/04-$name"
done
```

Ошибка компиляции контекста остается ошибкой (нет безопасного fallback для неизвестной схемы). Ошибка LLM при обучении сохраняется в provider_errors; остальные операции продолжаются, итог benchmark помечен degraded и возвращает ненулевой код. В текущей среде подготовки отсутствуют rustc/cargo и веса; проверены только shell syntax, структуру патча и JSON fixtures. Нативный inference и новые Rust tests необходимо выполнить на целевой машине.

## 0.5 decision-model experiment

See [docs/DECISION.md](docs/DECISION.md) for independent local Ru-Jev/Kev benchmarks and setup. Existing 0.4 runner remains unchanged.

## 0.7 intent-only compiler

See [docs/COMPILE.md](docs/COMPILE.md) and `run-batch.sh`. The old sample-based 0.6 benchmark has been replaced.

## 0.8 research matrix

`./run-batch.sh` now runs the instrumented compact-matcher study, with a single archive. See [docs/RESEARCH-0.8.md](docs/RESEARCH-0.8.md) for algorithms, counters, limits, and run settings. The historical 0.7 intent/cascade matrix is available through `RUN_LEGACY=1` or `run-intent-legacy.sh`.

## 0.9 — Conditional similarity research (P0)

`DOWNLOAD_WEIGHTS=1 THREADS=4 ./run.sh` starts the new training-free conditional study; see [docs/RESEARCH-0.9.md](docs/RESEARCH-0.9.md). Use `./run-batch.sh` for the previous 0.8 synthetic-supervision matrix. No compiler API is needed for the new study. This is an experimental increment, not a qualified production matcher.

### Composite matching (0.9.1)

`./run.sh` additionally executes the field-aware suite; see [RESEARCH-0.9.1-COMPOSITE](docs/RESEARCH-0.9.1-COMPOSITE.md). Existing models are reused.

### Human-readable benchmark reports

Each conditional/composite run also generates `documents/README.md` and one Markdown report per test group, with inputs, exact matching plans/conditions, models, thresholds, actual outputs, quality and resource measurements. Reports can be regenerated offline with `python3 tools/document_results.py <result_dir>`. See [reporting contract](docs/RESULT-DOCUMENTATION.md).

### Assisted Matching 0.10 (alpha.1)

New host-facing `CompileRequest` / `AssistedPlan` / `PreparedMatcher` API separates retrieval, ranking and host-owned mapping review. `cargo test -p dwhforge-matching --test host_contract` runs the LCI/DWHQuery consumer contract tests. `./run.sh` includes the assisted matrix, with per-group reports, in addition to 0.9.1 regression tests. Set `ASSISTED_COMPILE_MODE=both` with your actual compiler endpoint/model for LLM vs control; without endpoint the run uses expert control only. See [API, execution and acceptance status](docs/ASSISTED-0.10.md). This is a testable alpha, not yet accepted or integrated in DWHQuery.

## 0.10.0-alpha.2 — host integration contract

See [Host integration contract](docs/HOST-INTEGRATION-0.10.md). `bash run-offline.sh` runs the deterministic public API and candidate benchmark without model weights or large LLM settings. `THREADS=4 ./run.sh` adds local model ablations; large LLM use is compile-time only via `ASSISTED_COMPILE_MODE=both` (runtime LLM ranking is disabled in the benchmark). A configured endpoint alone never enables an external data send. DWHQ remains unchanged. The library is not yet qualified.

### Controlled CASE study

See [CASE ablations](docs/CASE-STUDY.md). Run `THREADS=4 ./run-case-study.sh` with existing Qwen weights; use `CASE_OFFLINE=1` for the deterministic control or `ASSISTED_COMPILE_MODE=both` for optional one-shot compilation.
