# Conditional matching 0.9 — P0 research increment

## Scope and hypothesis

The 0.8 synthetic teacher was not a reliable source of supervision. Here the question is whether a pretrained compact model can compare the **same records under different conditions** without examples, a generated vocabulary, or additional training. No teacher API is called. The benchmark provides fixed natural-language conditions directly to the small models; the legacy domain conditions are the unchanged MATCH descriptions. This isolates runtime capability before investing in another intent compiler. The benchmark fixtures are evaluation data only. This is a research experiment, not a production identity decision system.

## Methods implemented

| ID | CLI approach | Algorithm |
|---|---|---|
| C00 | fuzzy | existing trigram baseline |
| C01 | model2vec | existing cosine baseline |
| C02 | frida | existing cosine baseline |
| C03 | qwen-plain | raw Qwen embedding, cosine, no instruction |
| C04 | qwen-instruct | symmetric aspect instruction, raw Qwen embedding cosine |
| C05a | case-sentence | CASE sentence-oriented prompt, raw pooled condition subtraction |
| C05b | case-condition | CASE condition-oriented prompt, raw pooled condition subtraction |
| C10 | qwen-reranker | Qwen yes/no last-position logits, minimum of both directions |

CASE source: https://github.com/LivNLP/CASE/blob/main/llm_encoders.py (get_detailed_instruct, last_token_pool, test). The example in the original code uses Qwen3-8B; our version applies its algorithm to Qwen3-Embedding-0.6B, also supported in that code. Both author prompt orientations are tested; C04 is our own generic aspect baseline, not an author reproduction. For CASE, use **unnormalized last-token hidden states**, subtract the condition-only embedding, then compute cosine. Subtracting individually normalized vectors is not the same algorithm. No learned FFN/LoRA in this increment. Reference: https://arxiv.org/abs/2503.17279.

Reranker prompt/yes-no recipe: https://github.com/QwenLM/Qwen3-Embedding . The conditional identity instruction and bidirectional minimum are our experimental adaptation, not a published identity classifier. The binary score is not a calibrated probability of entity identity or of missing evidence. We retain REVIEW through conservative score thresholds.

PonTE https://arxiv.org/abs/2504.16411 and SCS https://github.com/zifengcheng/SCS remain separate planned experiments, not aliases for CASE. SCS modifies internal attention/positions; a standard embedding ONNX call is insufficient. Giga/E5, trained CASE projection, CCL, feedback learning, and new full-catalog scaling are not implemented in P0. The previous 0.8 commands, retrieval and learning experiments remain callable via `run-batch.sh`; `run.sh` now invokes the conditional study. No old results are relabelled as 0.9.

## Weights

- Qdrant Qwen3-Embedding-0.6B-onnx, revision `af95f2c`, raw fp32 graph plus external data, approximately 2.38 GB. https://huggingface.co/Qdrant/Qwen3-Embedding-0.6B-onnx
- shawnw3i Qwen3-Reranker-0.6B-ONNX, revision `21fb0d0`, approximately 1.19 GB. https://huggingface.co/shawnw3i/Qwen3-Reranker-0.6B-ONNX . This third-party conversion has a documented position_ids input and logits output; CPU compatibility and numerical parity still require actual execution. The adapter accepts f32 or f16 outputs. Graphs with KV-cache inputs are deliberately rejected. Both conversions identify Apache-2.0 licensing.
- Existing Model2Vec and FRIDA weights unchanged. Use MODEL2VEC_DIR and FRIDA_DIR to reference the existing 0.8 directories. Downloads are explicit, atomic on successful curl, no pip or system-wide installation. Local weight file hashes recorded in report; existing files are not silently replaced. First build may download Cargo dependencies and ONNX Runtime as before.

## Run

From the patched existing checkout (so models remain available):

```bash
DOWNLOAD_WEIGHTS=1 THREADS=4 ./run.sh
```

Next runs: `THREADS=4 ./run.sh`. If using a clean extracted archive, export `MODEL2VEC_DIR` and `FRIDA_DIR` to the absolute old model directories. `CONDITIONAL_APPROACHES=qwen-plain,qwen-instruct,case-sentence,case-condition` selects the vector-only subset. `RUN_REFERENCE=1` adds 384 prior reference cases. Default is the eight approaches, including reranker, which may be slow on CPU. `CONDITIONAL_TIMEOUT` is seconds per subprocess (default 7200). `RESULT_DIR` sets a new output path. Failed or missing selected models are explicitly FAIL/BLOCKED and cause nonzero exit; they are never reported as success. An archive is created even on a failing test/build. No online LLM credentials required.

## Evaluation

- 28 validation rows: 12 opposite-condition pairs (24 rows) plus four ambiguity rows. Calibrate global per-method MATCH/REJECT thresholds using validation only: no incorrect resolved decisions permitted on validation. If no threshold is supportable, leave it disabled. No fitting of weights. Conditions not present in calibration (e.g. implicit sector inference) test transfer, not calibrated production use.
- 183 test rows: 30 opposite-condition pairs (60 rows), six ambiguity rows, 117 previous economic/finance/futures/organization contrasts, including the 11 sales-vs-production negatives. 8 pairs probe inferred industry. RU/RU, EN/EN, RU/EN and EN/RU represented; reported language grouping follows 0.8. Exact normalized unordered pair and group isolation checked across validation/test. Legacy conditions use original Russian instructions; new condition prompts use English consistently. These are developer-authored diagnostics and reused legacy cases, not an externally curated sealed holdout. Industry taxonomy is deliberately broad for implicit examples, not a specific official classification. Verify against a domain-specific taxonomy before deployment.
- Switching ranking: count score(MATCH condition) > score(REJECT condition), tolerance 1e-7. Ties are failures. Switching decision: both decisions must be correct for the same pair. Ranking and decisions are separately reported. Missing evidence cannot be inferred reliably from scalar similarity. Hard-negative REVIEW does not earn REJECT credit. Report language/domain/slice quality and legacy labelled-panel ranking (not catalog retrieval).
- Diagnostic gate: rank >=90%, switch decisions >=70%, legacy negative recall >=90%, legacy positive recall >=70%, 11/11 critical rejected, zero false matches, false rejects and REVIEW rejected. Passing does not confer production readiness. No cutoffs are changed using test labels.
- Counters: model load, validation, cold/warm end-to-end pair latency, cache hits/misses, actual native forward count (unknown for Model2Vec), per-stage counts/times, cache vector payload (excludes allocator/key overhead), process CPU and peak RSS. Cold means empty application cache after model load and validation, not a cold OS process. RSS/CPU are whole-process, not per-phase. Exact model hashes and Cargo.lock preserved. Cold/warm score and decision parity checked. Cache bounded to 20k entries, flushed as a unit on capacity; research scope, not production cache design. No benchmarking of 100k conditional index or candidate retrieval in this increment; legacy panel ranking is only local ranking quality.

## Output

`results/conditional-*.tar.gz` contains environment, build/test logs, batch status, suite, model identities, per-approach predictions and summaries, thresholds, resources, panel ranking, quality.csv, performance.csv, status.csv, predictions.jsonl and qualification.json.

## Verification status

Python fixture/metrics tests and shell syntax can run without weights. Rust compile, real model inference, and parity with the original Torch implementation are mandatory next validation on the target machine; this delivery environment has no Cargo/Rust toolchain or weight files. No measured quality or latency is claimed. A failed model load should be investigated using the archived stderr, not treated as a negative research result. The previous 0.8 experiments are retained as independent controls.
