# How to Build a RAG Evaluation Pipeline for Meeting Mind

> **Status: Design Blueprint (Planned — Not Yet Implemented)**  
> The `eval/rag/` harness and golden dataset below are the target design for our next evaluation phase (not yet committed in code). Our implemented ANN HNSW benchmark sits in [`eval/ann/`](../eval/ann/runner.py).

> **Learning-First Guide**: Measuring retrieval and RAG quality quantitatively lets us replace gut feel and fixed magic numbers (`rrf_k=60`, `branch_limit=60`, `candidate_k=20`, `top_k=5`) with evidence. This document covers **why** staged RAG evaluation matters, the math behind every metric, how to construct a reliable golden dataset, and how to architect the ablation harness inside our Clean Architecture codebase.

---

## 1. Why Evaluate in Stages? (The Blame-Attribution Problem)

An end-to-end RAG / MCP answer can fail for **four completely different reasons**:

```
Query ─► [1. Candidate Gen] ─► [2. Fusion & Boost] ─► [3. Cross-Encoder] ─► [4. LLM Agent Answer]
          (Dense/SPLADE/OR)     (4-Way RRF / MaxP)      (bge-reranker-v2-m3)    (Claude / Gemini)
```

If you only grade the **final LLM answer**, you cannot tell *where* a failure happened:
- If the right chunk wasn't in `SearchResult` (`top_k=5`), the LLM had no chance — that's a **retrieval** bug, not an LLM prompting bug.
- If the right chunk was in the `candidate_k=20` pool (`rrf_score`), yet dropped out before `top_k=5`, that's a **Cross-Encoder or context framing** problem (`context_prefix` vs `content`).
- If the right chunk didn't even make `candidate_k=20`, look at **Stage 1 (`branch_limit` / HNSW / `tsvector`)** or **Stage 2 (`ScoreFusionStrategy` weights)**.
- If the right chunk *was* in `top_k=5`, yet the agent hallucinated or missed the answer, that's a **generation / MCP formatting** problem.

**Rule #1 of RAG Eval**: Always evaluate **Retrieval + Reranking separately** (fast, deterministic, free) *before* layering optional LLM-as-a-Judge checks on top.

---

## 2. Step 1 — Construct the Golden Evaluation Dataset

Without a ground-truth dataset (`queries -> expected meetings & graded chunks`), metrics cannot measure real relevance.

### Dataset Options & Trade-offs

| Approach | How It Works | Pros | Cons |
|---|---|---|---|
| **Option A: Synthetic Corpus + Human-Verified Q&A (Recommended Start)** | Generate 15–30 realistic multi-section meeting summaries (architecture, standups, incidents, onboarding, 1:1s with overlapping people/tickets), then author 30–50 queries mapping each query to exact gold chunks. | Ground truth is crystal-clear; zero privacy concerns; tests edge cases deliberately. | Takes ~2 hours of careful authoring so queries don't copy chunk words verbatim. |
| **Option B: Real Meeting Notes + Manual Labeling** | Sample real notes you upload and hand-label relevant chunks per query. | True distribution of phrasing, formatting quirks, and abbreviations. | Cannot be committed cleanly to public Git repos if confidential; slower to expand. |
| **Option C: LLM-Generated Synthetic Q&A + Human Audit** | Ask Gemini/Claude to generate hard user questions from chunks, then **manually audit** every pair and grade relevance. | Fast scaling to 100+ queries. | **Trap**: LLMs copy phrasing verbatim ("high lexical overlap"), inflating `SPLADE`/`tsvector` and hiding semantic failures unless you rewrite/paraphrase queries. |

### Five Essential Query Archetypes to Include
To stress-test every signal in `Meeting Mind`, balance your 30–50 golden queries across:
1. **Semantic / Synonym Queries** *(tests `bge-large` dense)*: No exact keywords from the chunk (e.g., *"Why did we decide against running our own auth server?"* -> chunk mentions `"Keycloak"` and `"extra JVM cluster"`).
2. **Exact Identifier / Keyword Queries** *(tests `OR tsvector` + SPLADE)*: Ticket keys, error codes, people, acronyms (`"PROJ-4821"`, `"PKCE"`, `"pgvector 0.8.6"`).
3. **Filtered Multi-Constraint Queries** *(tests `SearchFilter` pushdown & post-filter selectivity)*: Combine semantic question + `platform` + `participants` + `date_from`/`date_to`.
4. **Cross-Meeting Disambiguation Queries** *(tests Level-1 Meeting Boost vs Chunk-Only)*: Same topic discussed in two meetings (e.g., *Onboarding OAuth2 workshop* vs *Sprint 14 PKCE architecture decision*), expecting only the decision chunk at rank #1.
5. **Unanswerable / Negative Control Queries** *(tests score calibration & threshold tuning)*: Facts explicitly **absent** from all stored meetings — helps verify `rerank_score` stays low (so the MCP agent avoids false confidence).

### Recommended Golden Schema (`JSONL`)

Use **graded relevance** (`0, 1, 2`) instead of binary labels alone so `NDCG@K` can reward placing an *exact decision* chunk (`2`) above a *tangentially related context* chunk (`1`):

```json
{
  "query_id": "q_014",
  "archetype": "cross_meeting_disambiguation",
  "query": "Why did we defer Keycloak to Q2?",
  "filters": { "platform": "zoom", "participants": ["Carol"] },
  "expected_meeting_ids": ["sprint-14-auth"],
  "relevant_chunks": [
    { "chunk_key": "sprint-14-auth#chunk-2", "grade": 2 },
    { "chunk_key": "sprint-14-auth#chunk-0", "grade": 1 }
  ]
}
```
*(Key chunks stably by `(meeting_slug, chunk_index)` or `(content_hash, chunk_index)` rather than random UUIDs, because re-chunking during experiments changes UUIDs! If chunking parameters change in an experiment, match gold spans either by stable chunk keys or by **substring / character-span containment** inside retrieved `chunk.content`.)*

---

## 3. Step 2 — Choose Deterministic Retrieval & Reranking Metrics

All retrieval metrics below require **zero LLM calls** and execute deterministically in milliseconds once search outputs are collected.

### A. Stage Coverage & Precision (`Recall@K`, `HitRate@K`, `Precision@K`)
- **Hit Rate@K** ($\text{HR}@K$): Fraction of queries where *at least one* relevant chunk ($\text{grade} \ge 1$) appears in Top-$K$. Measures *"Did the user/agent see anything useful?"*
- **Recall@K**: Fraction of *all* relevant chunks for query $q$ that landed in Top-$K$:
  $$\text{Recall}@K(q) = \frac{|\text{Retrieved}_{1..K}(q) \cap \text{Relevant}(q)|}{|\text{Relevant}(q)|}$$
  - **Where to measure it**: Check **`Recall@candidate_k` (e.g., `K=20`)** AND **`Recall@top_k` (e.g., `K=5`)**!
  - **Why both?**: `Recall@20` is your **Stage 1+2 Oracle Ceiling** — the Cross-Encoder cannot save a chunk that fusion never gave it! Comparing `Recall@20` vs `Recall@5` isolates fusion failures from reranker failures.
- **Precision@K**: Fraction of Top-$K$ returned chunks that are actually relevant. Low precision wastes context tokens in the MCP client and increases hallucination risk.

### B. Rank Position & Graded Ordering (`MRR`, `NDCG@K`)
- **MRR@K** (Mean Reciprocal Rank): Only cares how high the **first** relevant chunk (`grade >= 1`) ranks:
  $$\text{RR}(q) = \frac{1}{\text{rank}_1(q)}, \qquad \text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \text{RR}(q)$$
  Rank 1 gives `1.0`, Rank 2 gives `0.5`, Rank 3 gives `0.333`. Ideal for fact-lookup questions (*"What ticket ID is auth rotation under?"*).
- **NDCG@K** (Normalized Discounted Cumulative Gain): Rewards putting **`grade=2`** (exact answer) above **`grade=1`** (supporting context), with logarithmic position penalty:
  $$\text{DCG}@K(q) = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG}@K(q) = \frac{\text{DCG}@K(q)}{\text{IDCG}@K(q)}$$
  where $\text{IDCG}@K(q)$ is the DCG of the *ideal* sorted ordering of golden grades. **NDCG@5** is the single best primary KPI for `Meeting Mind`'s final Top-5 output.

### C. Diagnostic Metrics Specific to Meeting Mind
- **Pre- vs Post-Rerank Lift ($\Delta \text{NDCG}@5$)**: Compute `NDCG@5` directly from `FourWayRRFFusion` ordering *before* `BgeCrossEncoderReranker`, and compare against final post-rerank `NDCG@5`. Confirms the `~4s` GPU reranking cost actually pays for itself.
- **Per-Signal Contribution**: Track which retrieval branch (`dense`, `sparse`, `keyword`, `meeting`) uniquely found gold chunks that other branches missed! For example: if `keyword` never uniquely finds any chunk `sparse` missed, you prove `tsvector` is redundant — or if `keyword` saves exact ticket IDs `dense` missed, you justify keeping it.
- **Latency Breakdown (`ms`)**: Record `embed_ms`, `db_search_ms`, `fusion_ms`, `rerank_ms`, and `total_ms` (`p50`, `p95`) alongside accuracy. Never tune quality blind to latency!

---

## 4. Step 3 — Optional End-to-End RAG / Generation Evaluation

Once Retrieval (`Recall@20`, `NDCG@5`, `MRR`) is strong, optionally evaluate how an LLM agent uses the MCP tool output:

| Dimension | Definition | How to Measure | Trade-off |
|---|---|---|---|
| **Context Precision** | Were the retrieved chunks actually useful, or noisy distractions? | Deterministic (`Precision@5`) or LLM judge checking sentence utility | Deterministic IR is faster/cheaper whenever you already labeled golden chunks |
| **Faithfulness (Groundedness)** | Are **all** claims in the agent's final answer directly supported by the retrieved chunks? | **LLM-as-a-Judge** (decomposes answer into atomic claims -> verifies each against retrieved chunks) | Catches hallucinations; costs API tokens + slight judge variance (`temperature=0`, pinned judge prompt/model) |
| **Answer Correctness** | Compared to a reference golden answer, did the agent capture all key facts? | **LLM-as-a-Judge** (F1 of matching vs missing claims) | Handles paraphrasing well; validate judge accuracy on 10 manually scored examples first |

> **Recommendation**: Don't install heavy black-box frameworks (`RAGAS` / `DeepEval`) until you first run our **deterministic IR eval** (`Recall@K`, `MRR`, `NDCG@K`). Deterministic IR evals run in seconds, are 100% reproducible, and solve ~80% of real RAG failures! When you add answer-generation grading later, start with 3 short, auditable Gemini/Claude rubric prompts saved under Git version control.

---

## 5. Step 4 — Meeting Mind's Controlled Ablation Matrix

Never change 3 knobs at once! Hold the corpus, queries, and embeddings constant, and vary **one experimental axis at a time** against our Phase 1 baseline:

| Experiment Axis | Baseline (`ADR-004` / `ADR-002`) | Variants to Benchmark | Primary Question Answered |
|---|---|---|---|
| **1. Retrieval Flow** | 1-Step Parallel + Soft Meeting Boost | vs **2-Step Hard Filter** (Step 1 Top-$M$ meetings -> Step 2 chunks inside those meetings) | Does hard filtering improve precision or hurt recall via Level-1 mistakes? |
| **2. Level-1 Aggregation** | Metadata-only 3-way RRF (`title+desc+tags+participants`) | vs **`MaxP`** (max chunk score per meeting) vs **`SumP`** (sum/mean of top chunks) | Does `MaxP` improve cross-meeting focus or cause circular coattail takeover? |
| **3. Fusion Strategy** | `FourWayRRFFusion` (`k=60`, `1.0 / 1.0 / 0.7 / 0.4`) | vs **Min-Max Normalized Weighted Sum** vs **Multiplicative Meeting Boost** (`S_chunk * (1 + alpha * S_meeting)`) | Does confidence magnitude beat rank-only fusion? |
| **4. Signal Ablation** | `Dense + SPLADE + OR tsvector + Meeting` | Drop one signal at a time (`No tsvector`, `No SPLADE`, `No Meeting`) | Is every active index/model earning its storage & query cost? |
| **5. Pipeline Knobs** | `branch_limit=60`, `candidate_k=20`, `top_k=5` | Sweep `candidate_k ∈ {10, 20, 30, 40}`, `rrf_k ∈ {20, 40, 60}` | Optimal Recall/Latency sweet spot on the 4 GB GTX 1650 (`bs=4`). |
| **6. Enrichment Quality** | `enrichment_mode = 'fallback'` | vs **Gemini Batched Contextual Prefix** (`enrichment_mode = 'gemini'`) | Does LLM framing measurably boost `Recall@20` / `NDCG@5`? |

### Statistical Discipline
- **Do not optimize on the same 10 queries you invented**: Keep a **dev set** (for tuning weights/knobs) and a **held-out test set** (to confirm generalization).
- **Inspect failures manually ("Error Analysis")**: Always print the **worst 5 queries** (lowest `NDCG@5` or zero recall) with their retrieved ranks (`dense`, `sparse`, `keyword`, `meeting`, `rerank_score`) — reading 5 bad examples teaches more than tuning 20 weights blindly.

---

## 6. How to Structure the Code Cleanly in `Meeting Mind`

Notice how our Clean Architecture (`ScoreFusionStrategy` + `MeetingRepository` ports) already supports plug-and-play ablation without touching `domain/` using this proposed layout:

```text
eval/  # (Planned RAG directory layout — see eval/ann/ for the live HNSW suite)
├── datasets/
│   └── meetings_golden.jsonl         # Synthetic meetings + golden queries/grades
└── rag/
    ├── dataset.py                    # Loader + substring/span fallback matcher (if chunk size changes)
    ├── metrics.py                    # Pure Python: recall_at_k, mrr, ndcg_at_k, hit_rate, summary
    ├── variants.py                   # Alternate ScoreFusionStrategy impls (MaxP, WeightedSum, Multiplicative)
    └── run_rag_eval.py               # Orchestrates AppContainer (DB + GPU), runs ablation matrix -> JSON/Markdown report
```

### Key Implementation Rules
1. **Isolated Schema / Prefix**: Run eval datasets against a separate DB/tenant `user_id` (or temporary resettable `meeting_mind_eval` DB) so real ingested meetings never pollute eval scores.
2. **Cache Heavy Queries/Embeddings During Fusion Tuning**: When sweeping fusion weights or `FourWayRRFFusion` vs `WeightedSum` vs `Multiplicative`, embed each query **once** and fetch `search_chunks` + `search_meetings` **once** per query (`branch_limit=100`), then benchmark all fusion math offline in milliseconds! Only re-run `BgeCrossEncoderReranker` for distinct `top_candidates` sets.
3. **Always Report Latency Alongside Quality**: Output one Pareto table (`Variant | Recall@20 | MRR@5 | NDCG@5 | p95 ms`) so every improvement explicitly weighs compute cost against accuracy.
