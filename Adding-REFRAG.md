# Issue: Add **REFRAG-style** Context Compression & Packing Stage (post-rerank) to `qdrant/qdrant-rag-eval`

---
## TL;DR
Implement an **optional compression + packing stage** that runs **after retrieval + reranking** and **before the LLM call**. The stage should:

1) **Surgically trim** each top-k chunk to only the query-relevant spans; 2) **Pack** the trimmed spans from multiple documents into a single prompt **under a configurable token budget**; 3) **Reorder** packed spans to mitigate lost-in-the-middle and maximize answerability; 4) **Log** token savings, TTFT/latency deltas, and effects on RAG eval metrics.

The feature must be **toggable** and **self-contained**, work with existing runners in this repo, and ship with a **reproducible POC** (notebook + CLI) that compares **Baseline vs Baseline+REFRAG** on the repo’s example datasets.

---
## Background & Motivation (Context)
Many users ask for “bigger context windows,” but simply sending more tokens increases cost/latency and can **hurt** answer quality due to position bias. A practical alternative is **context compression & packing** outside the LLM call: cut irrelevant text, keep salient spans, and pack them tightly within a strict budget. This issue adds that capability to the Qdrant RAG eval playground so we can **quantify** impact on correctness, grounding, retrieval quality, cost, and latency.

---
## Goals (What we will deliver)
- A pluggable **CompressionPipeline** that runs **after reranking** and **before generation**.
- Two compressor implementations:
  1. **Heuristic Extractive Packer** (fast, no extra LLM): sentence/paragraph-level selection based on a relevance score and a token **budget**; merges ranked spans from multiple docs; optional **MMR-style** de-duplication; optional **document reordering**.
  2. **LLM-Lite Compressor** (optional): wrapper for existing prompt-compression libraries (e.g., LongLLMLingua-style) to test a question-aware, coarse→fine compression with **dynamic per-doc ratios**. Must be off by default and easy to disable if the environment/GPU isn’t available.
- A **budget-aware packer** that ensures final context ≤ configured token limit while preserving cross-doc evidence.
- **CLI + notebook** to run side-by-side **Baseline vs +REFRAG** experiments with the repo’s evaluation flows (RAGAS/DeepEval/Phoenix where available).
- **Instrumentation**: token counts, compression ratio, TTFT, end-to-end latency, and per-metric deltas (faithfulness, answer relevancy, context precision/recall, retrieval precision@k).
- **Docs**: README with rationale, diagrams, configuration examples, metrics definitions, and troubleshooting.

### Non-Goals
- Replacing upstream retrieval/reranking components.
- Changing LLM providers or model routing beyond minor config wiring.
- Custom training/fine-tuning of rerankers or compressors.

---
## Deliverables
1. **New module**: `refrag/` (Python package) with:
   - `compression_pipeline.py` — Orchestrates post-rerank compression & packing.
   - `heuristic_packer.py` — Extractive compressor with scoring + budget packer.
   - `llm_lingua_compressor.py` — Optional LongLLMLingua-style wrapper (graceful no-op if lib unavailable).
   - `packing_policies.py` — Ordering policies: score-descending, interleave-by-source, and middle-boost.
   - `token_utils.py` — Tokenization, budgets, and token accounting helpers.
   - `schema.py` — `Chunk`, `Span`, `PackedContext`, `CompressionReport` dataclasses.
   - `metrics_logger.py` — Structured logs (CSV/JSON) + console summary.
2. **Notebook**: `workshop-rag-eval-qdrant-refrag/notebook/refrag_eval.ipynb` (run-through baseline vs +REFRAG, charts, tables).
3. **CLI runner**: `workshop-rag-eval-qdrant-refrag/run_refrag_eval.py` with flags to toggle compressors and budgets.
4. **Config examples**: `workshop-rag-eval-qdrant-refrag/configs/*.yaml` for common setups (fast/cheap vs thorough).
5. **README**: in `workshop-rag-eval-qdrant-refrag/README.md` explaining setup, commands, outputs, and interpretation.

---
## Integration Points in This Repo
Use the existing evaluation flows (e.g., RAGAS, DeepEval, Phoenix) already present in `workshop-rag-eval-*` directories. The new runner must:
- Accept the **retriever + reranker output** in the same structure currently passed to the generator step (list of top-k `Chunk`s).
- Insert `CompressionPipeline` right before the prompt formatting.
- Emit **both** raw (pre-compression) and compressed context for
  - auditable diffs, and
  - evals that need the **retrieval_context** array.

---
## Data Model & Interfaces
```python
# schema.py
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class Chunk:
    doc_id: str
    text: str
    score: float          # reranker or vector score (higher is better)
    metadata: Dict[str, Any]

@dataclass
class Span:
    doc_id: str
    text: str
    start_char: int
    end_char: int
    score: float          # span-level relevance

@dataclass
class PackedContext:
    text: str             # final concatenated context for the LLM
    spans: List[Span]     # record of which bits made it in
    token_count: int

@dataclass
class CompressionReport:
    query: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    dropped_docs: int
    kept_spans: int
    ordering_policy: str
    notes: Dict[str, Any]
```

### CompressionPipeline Interface
```python
class CompressionPipeline:
    def __init__(self, compressor, pack_policy, budget_tokens:int, tokenizer_name:str):
        ...
    def compress_and_pack(self, query:str, chunks:list[Chunk]) -> tuple[PackedContext, CompressionReport]:
        ...
```

### Compressor Implementations
- **Heuristic Extractive Packer**
  - Steps: (1) split chunk→sentences (NLTK/regex fallback), (2) score each sentence for query relevance (e.g., cosine sim w/ embeddings or BM25-lite; optional boost with reranker score), (3) greedily add top sentences across docs until `budget_tokens`, (4) optional **MMR** for diversity, (5) **pack** spans with separators + provenance labels.
  - Config:
    - `scorer: ["bm25lite"|"embed_sim"]`
    - `doc_weight: float` (combine doc rerank score)
    - `min_sentence_len: int`, `max_sentence_len: int`
    - `mmr_lambda: float` (0..1), `dedupe_ngram: int`
    - `budget_tokens: int`, `pre_reserve_answer_tokens: int`
- **LLM-Lite Compressor (optional)**
  - Wrapper class with a `compress(doc_text, query, context_budget)` call.
  - Expose common params: `rate`, `dynamic_ratio`, `reorder_context`, `condition_in_question`.
  - Must gracefully no-op if lib not installed (feature flag > emits warning and returns original text).

### Packing Policies
- `score_desc`: highest span score first.
- `round_robin_per_doc`: interleave top spans per document to maintain cross-evidence.
- `middle_boost`: place the most critical span near the start AND a repeat near the middle to hedge positional bias (configurable duplication is allowed but tracked).

---
## Token Budgeting & Prompt Formatting
- `budget_tokens` applies to **context only**; the pipeline should also support `pre_reserve_answer_tokens` to leave room for the model’s completion.
- Provide `token_utils.py` with helpers for: `count_tokens(text)`, `truncate_to_budget(text, budget)`, and encoding adapters (e.g., Tiktoken/GPT2-compatible). Keep tokenizer pluggable via `tokenizer_name`.
- Output context format (default):
  - Each span prefixed with a compact provenance tag: `【doc: <doc_id> | s:<sent_id> | sc:<span_score_2dp>】`.
  - Spans joined by `\n\n`.
  - Ensure no span exceeds `max_span_tokens` (configurable), with ellipsis `…` if clipped.

---
## CLI & Config
### New CLI: `run_refrag_eval.py`
```
usage: run_refrag_eval.py --dataset <name> --top_k 8 \
  --compressor [none|heuristic|llmlingua] \
  --budget_tokens 1200 --reserve_answer_tokens 300 \
  --ordering [score_desc|round_robin|middle_boost] \
  --scorer [bm25lite|embed_sim] --mmr_lambda 0.3 \
  --dedupe_ngram 8 --reranker [none|cohere|bge] \
  --provider [openai|azure|bedrock|local] \
  --model <chat-model-id> --stream \
  --trials 1 --seed 42 --outdir runs/<stamp>
```
- All flags must be mirrored in a YAML config: `configs/refrag.fast.yaml`, `configs/refrag.thorough.yaml`.
- If `--compressor none`, the pipeline returns the **original** packed top-k chunks concatenated with standard separators (baseline).

---
## Evaluation Plan
We must support **both** qualitative and quantitative evaluation.

### Metrics to Report (per run)
- **RAG answer quality** (choose at least one stack already present in this repo):
  - *RAGAS-style*: faithfulness, answer relevancy, context precision/recall.
  - *DeepEval-style*: faithfulness, answer relevancy, contextual relevancy.
- **Retrieval quality**: recall@k, precision@k against ground-truth doc IDs if available in the dataset.
- **Latency**: TTFT (time-to-first-token), e2e latency, tokens/sec.
- **Cost**: prompt_tokens, completion_tokens, total_tokens; estimated $$ if provider supports unit costs.
- **Compression analytics**: orig vs compressed context tokens; ratio; kept spans per doc; dropped docs; average span length.

### Experimental Design
- **A/B**: `Baseline` (no compression) vs `+REFRAG` under same retriever/reranker, LLM, and budget.
- **Budgets**: run at 3 budgets (e.g., 512 / 1024 / 1536 context tokens) to build a **token–quality curve**.
- **Rerankers**: compare with/without reranker, and one strong reranker (e.g., Cohere or BGE) to show **complementarity**.
- **Trials**: for stochastic models, run `--trials N` and aggregate mean±std.

### Output Artifacts
- `runs/<stamp>/metrics.csv` — row per query with all metrics.
- `runs/<stamp>/summary.json` — global means, stds, win-rate of +REFRAG vs baseline.
- `runs/<stamp>/examples/` — a few JSONL records with `{query, answer, baseline_ctx, refrag_ctx, diffs, notes}`.
- Optional plots saved as PNG from the notebook (token→score curves, TTFT distributions).

---
## Latency & Instrumentation (TTFT etc.)
- Add a thin wrapper around the chat client to measure:
  - `t_send` (pre-request), `t_first_token` (first non-empty delta in stream), `t_last_token` (final token), tokens/sec.
- Record in `metrics_logger` for every query and aggregate in the run summary.
- If streaming is disabled, at least log e2e latency.

---
## Pseudocode (Heuristic Extractive Packer)
```python
def compress_and_pack(query, chunks, budget):
    # 1) explode to sentences
    sentences = []
    for c in chunks:
        for s in split_to_sentences(c.text):
            sc = span_score(query, s, doc_score=c.score)
            sentences.append((c.doc_id, s, sc))

    # 2) de-duplicate and MMR diversify
    sentences = mmr_diversify(sentences, lambda_param=cfg.mmr_lambda, ngram_dedupe=cfg.dedupe_ngram)

    # 3) sort and pack to budget
    sentences.sort(key=lambda x: x[2], reverse=True)
    packed, tok_used = [], 0
    for doc_id, s, sc in interleave_by_policy(sentences, cfg.ordering):
        t = count_tokens(s)
        if tok_used + t > budget:
            continue
        packed.append(format_span(doc_id, s, sc))
        tok_used += t
        if tok_used >= budget: break

    return finalize(packed)
```

---
## Error Handling & Edge Cases
- If all chunks are very short and budget is higher than their sum → **skip compression** and concatenate raw chunks.
- If a single span exceeds `max_span_tokens`, truncate with ellipsis and log.
- If compressor library missing → log a **warn** and fall back to heuristic/no-op.
- If tokenization fails → fallback to character-length budgeting with a conservative factor.

---
## Config Examples
```yaml
# configs/refrag.fast.yaml
compressor: heuristic
budget_tokens: 1024
reserve_answer_tokens: 256
ordering: round_robin
scorer: bm25lite
mmr_lambda: 0.2
dedupe_ngram: 8
reranker: cohere
provider: openai
model: gpt-4o-mini
stream: true
trials: 1
seed: 42
```

```yaml
# configs/refrag.thorough.yaml
compressor: llmlingua
budget_tokens: 1536
reserve_answer_tokens: 300
ordering: middle_boost
llmlingua:
  rate: 0.55
  dynamic_ratio: 0.3
  reorder_context: sort
  condition_in_question: after_condition
reranker: bge
provider: openai
model: gpt-4o
stream: true
trials: 3
seed: 7
```

---
## Dependencies
- Core: Python 3.10+, `numpy`, `scikit-learn` or `rapidfuzz` (for MMR/dedup), `tiktoken` (or optional tokenizer), `pydantic` (if preferred config validation).
- Optional compressors: `llmlingua` (pip) for LongLLMLingua-like; otherwise heuristic has no extra deps.
- Optional rerankers (already supported in repo examples): `cohere` SDK or `FlagEmbedding` (BGE) if you wire those comparisons.

> **Note:** Keep all extras optional via `extras_require` or try/except imports so base notebooks still run.

---
## Testing Strategy
- **Unit**: span scoring, token counting, MMR, packing policy ordering.
- **Golden cases**: canned small corpus + questions; verify that salient sentences are preserved and budget respected.
- **Smoke**: end-to-end baseline vs +REFRAG on a 10–20 query slice; assert no exceptions and log files present.
- **Determinism**: with `seed`, heuristic compressor must be deterministic.

---
## Acceptance Criteria (Definition of Done)
1. `run_refrag_eval.py` runs on a clean checkout with minimal setup and produces `runs/<stamp>/` artifacts.
2. Notebook shows A/B tables + at least one plot; explains how to interpret results.
3. Configurable budgets and ordering policies demonstrably affect token counts and TTFT; summary shows deltas.
4. Baseline vs +REFRAG comparison prints a compact **report** to stdout:
   - token savings, TTFT delta, and changes in faithfulness/answer relevancy/context precision & recall.
5. Feature flag off → identical results to current baseline.
6. README documents the approach, limitations, and how to extend.

---
## Stretch (Nice-to-have, optional)
- **Cross-query cache**: cache span scores for repeated questions.
- **Answer-shaping hinting**: prepend a *brief* synthesized “query focus” line (extracted keywords/entities) at the top of context (counts toward budget).
- **Hallucination guard**: auto-append the **top-1** span that directly supports the predicted answer (if space remains) to improve faithfulness.
- **Pairwise eval**: add a judge that directly compares Baseline vs +REFRAG answers per query.

---
## Risks & Mitigations
- **Over-trimming** may drop needed context → keep conservative thresholds, enable MMR/diversity, test at multiple budgets.
- **Latency tradeoff** from extra compute → default to **heuristic** path; LLM-Lite compressor is opt-in.
- **Tokenizer mismatch** → make tokenizer pluggable and include safety margin (reserve 5–10%).

---
## How to Run (Quickstart)
1) Create venv, install repo deps as usual.
2) (Optional) `pip install llmlingua` for LLM-Lite compressor.
3) Run baseline vs REFRA G:
```
python workshop-rag-eval-qdrant-refrag/run_refrag_eval.py \
  --dataset qdrant-docs --top_k 8 --reranker cohere \
  --compressor heuristic --budget_tokens 1024 --stream \
  --outdir runs/quicktest
```
4) Open the notebook to visualize: `workshop-rag-eval-qdrant-refrag/notebook/refrag_eval.ipynb`.

---
## File/Folder Layout to Add
```
qdrant-rag-eval/
├─ refrag/
│  ├─ __init__.py
│  ├─ compression_pipeline.py
│  ├─ heuristic_packer.py
│  ├─ llm_lingua_compressor.py
│  ├─ packing_policies.py
│  ├─ token_utils.py
│  ├─ schema.py
│  └─ metrics_logger.py
└─ workshop-rag-eval-qdrant-refrag/
   ├─ README.md
   ├─ configs/
   │  ├─ refrag.fast.yaml
   │  └─ refrag.thorough.yaml
   ├─ notebook/
   │  └─ refrag_eval.ipynb
   └─ run_refrag_eval.py
```

---
## Owner & Reviewers
- **Owner**: (assign to developer)
- **Reviewers**: (repo maintainers; RAG eval stake-holders)

---
## Timebox (suggested)
- Dev: 2–3 days (core heuristic pipeline + CLI + tests)
- POC eval + notebook: 1 day
- Docs & polish: 0.5 day

> Feel free to adjust based on findings; land heuristic path first, then add LLM-Lite experiment behind a flag.

