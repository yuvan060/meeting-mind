# Meeting Mind

A **Meeting Intelligence Platform** that ingests meeting summaries/transcripts (Google Meet, Zoom, Microsoft Teams), stores hybrid embeddings in PostgreSQL (`pgvector`), and exposes hierarchical hybrid retrieval with cross-encoder re-ranking to LLM agents via **MCP** and a **REST API**.

> **Project Purpose**: This is a **learning-first engineering project**. Every architectural boundary, model dimension, math formula, design pattern, and trade-off is explicitly documented in [`docs/decisions/`](./docs/decisions/README.md) and built step-by-step using SOLID principles.

---

## 1. High-Level Design (HLD)

### System Context

```mermaid
flowchart LR
    AGENT["LLM Agent (Claude / Cursor)"] -->|"stdio (JSON-RPC)"| MCP["Thin MCP Client (httpx)"]
    MCP -->|"HTTP (JSON)"| API["FastAPI Server (Single ML + DB Host)"]
    CLIENT["User / UI / Future Webhook"] -->|"HTTP (JSON)"| API

    API --> CORE["Meeting Mind Core (Use Cases + Domain)"]

    CORE -->|"Batched Framing (Ingestion Only)"| GEMINI["Google Gemini API"]
    CORE -->|"Local Inference (Single Process)"| ML["Local ML Models (BGE-Large + SPLADE + Reranker)"]
    CORE -->|"SQL + Hybrid Vectors"| DB["PostgreSQL 16 + pgvector"]
```

### Runtime & Hardware Layout

| Component | Role | Runtime / Device |
|---|---|---|
| **FastAPI Server** | Single daemon hosting DB pool & ML models (`POST /meetings`, `POST /meetings/search`, CRUD) | Local `uvicorn` (`127.0.0.1:8000`) |
| **MCP Server** | Lightweight `httpx` wrapper calling FastAPI (zero duplicate GPU memory) | Local `stdio` child process spawned by LLM client |
| **Dense Embedder** | `BAAI/bge-large-en-v1.5` | **NVIDIA GTX 1650 GPU (`BF16`)** — `45.75 ms` query |
| **Sparse Embedder** | `naver/splade-cocondenser-ensembledistil` | **NVIDIA GTX 1650 GPU (`BF16`)** — `13.98 ms` query |
| **Cross-Encoder** | `BAAI/bge-reranker-v2-m3` (`bs=4`) | **NVIDIA GTX 1650 GPU (`BF16`)** — `4.00 s` for 20 × ~400-tok pairs (`2,095 MiB` total peak VRAM across all 3 co-resident models, `~1,169 MiB` free) |
| **Context Enricher** | Batched Google Gemini API (`1` call/meeting + `ENABLE_CLOUD_ENRICHMENT` toggle + offline fallback) | Remote HTTPS at ingestion time only |
| **Database** | PostgreSQL 16 + `pgvector v0.8.6` | Local Windows service (`localhost:5432`) |

---

## 2. Detailed Pipeline Flows & Vector Dimensions

### Model & Vector Specifications

| Stage | Model | Input Limit | Output Representation | Storage / Type in Postgres |
|---|---|---|---|---|
| **Dense Embedding** | `BAAI/bge-large-en-v1.5` | **512 tokens** | **1024-dim** dense float vector (L2-normalized) | `vector(1024)` (Cosine `<=>`) |
| **Sparse Embedding** | `naver/splade-cocondenser-ensembledistil` | **512 tokens** | **30,522-dim** sparse vector (BERT WordPiece vocab; ~50–250 non-zero weights) | `sparsevec(30522)` (Inner Product `<#>`) |
| **Keyword Search** | PostgreSQL Full-Text (`english`) | Unlimited | Stemmed lexeme inverted index | `tsvector` + GIN index (`ts_rank_cd`) |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | **8,192 tokens** max (**1,024 tokens** recommended) | **1 scalar relevance logit** per `(query, chunk)` pair → Sigmoid $\to (0, 1)$ *(Note: cross-encoders do NOT output stored vector embeddings; internal hidden size is 1024, output head is 1 score)* | Not stored (computed live at query time) |

> **Token Budgeting for the `512`-Token Ceiling**: Because both `bge-large-en-v1.5` and `SPLADE` truncate inputs beyond `512` WordPiece tokens, chunking uses the BERT WordPiece tokenizer directly (`max_chunk_tokens ≈ 380`), reserving `~100` tokens for the prepended contextual framing prefix so `context_prefix + content <= 512` tokens strictly.

---

### Flow A: Ingestion Pipeline (Write Path)

```mermaid
flowchart LR
    IN["1. Summary + Metadata\n(title, desc, tags, participants)"] --> VAL["2. Validate & Deduplicate\n(content_hash per user_id)"]
    VAL --> CHUNK["3. Token-Budgeted Chunker\nSection-Aware + Recursive\n(<= 380 WordPiece tokens)"]
    CHUNK --> ENRICH["4. Batched Context Enricher\n(1 Gemini JSON call/meeting\n<= 100 tokens, or local fallback)"]
    ENRICH --> EMB_M["5a. Embed Meeting (Level 1)\ntitle + desc + tags + participants\n-> 1024d Dense + 30522d Sparse"]
    ENRICH --> EMB_C["5b. Embed Chunks (Level 2)\ncontext_prefix + content\n-> 1024d Dense + 30522d Sparse"]
    EMB_M --> SAVE["6. Atomic Transaction\n(raw_content + vectors in Postgres)"]
    EMB_C --> SAVE
```

---

### Flow B: Hierarchical Retrieval & Reranking Pipeline (Read Path)

```mermaid
flowchart TD
    Q["1. User Query"] --> QEMB["2. Embed Query Once\n-> 1024d Dense (with BGE query prefix)\n-> 30522d Sparse (SPLADE)"]

    QEMB --> L1["3a. Level-1 Search: meetings table\nMetadata 3-way RRF (Dense + Sparse + OR tsvector)\n-> Ranked Meeting IDs"]
    QEMB --> L2["3b. Level-2 Search: chunks table\nSeparate ranked lists for:\nDense, Sparse (SPLADE), OR tsvector (section+content)"]

    L1 --> RRF["4. 4-Way RRF Score Fusion (Soft Boost)\nCombine chunk dense/sparse/keyword ranks\n+ inherited parent meeting rank"]
    L2 --> RRF

    RRF --> TOPK["5. Top-K Candidate Pool (e.g., K = 20)"]
    TOPK --> RERANK["6. Cross-Encoder Reranker\nScores each (query, context + content) pair -> 1 scalar logit -> sigmoid"]
    RERANK --> OUT["7. Final Top-N Results (e.g., N = 5)"]
```

*(Selected in [ADR-004](./docs/decisions/004-hierarchical-retrieval.md): **1-Step Soft Boost via 4-Way RRF** with metadata-only Level-1 — avoids hard-cutoff recall loss and circular `MaxP` self-boosting, while benchmarking `MaxP` and 2-Step Hard Filtering in beta evaluation.)*

---

## 3. Score Fusion & Meeting Nudging: Formulas, Reasons & Trade-offs

We fuse **four retrieval signals**:
1. **Dense ($S_{\text{dense}}$)**: Semantic cosine similarity ($1 - \text{cosine\_distance} \in [-1, 1]$). Captures meaning & synonyms.
2. **Sparse ($S_{\text{sparse}}$)**: SPLADE negative inner product (`-1 * (sparse_vec <#> query)`). Captures exact terms + learned neural term expansions; **unbounded positive float** (e.g., `2.0` to `25.0+`).
3. **Keyword ($S_{\text{keyword}}$)**: PostgreSQL `ts_rank_cd`. Exact stemmed word overlap; typically small floats (`0.0` to `~1.0`).
4. **Parent Meeting Signal ($S_{\text{meeting}}$)**: Level-1 similarity of the chunk's parent meeting (hierarchical nudge).

> [!IMPORTANT]
> **The Raw Score Scale Trap**: Because $S_{\text{dense}} \in [0, 1]$, $S_{\text{sparse}} \in [0, 25+]$, and $S_{\text{keyword}} \in [0, 1]$, naive addition like `0.5 * dense + 0.3 * sparse` causes SPLADE's larger numbers to overwhelm dense similarity! Signals **must be normalized** (or fused via rank) before combining.

### Option 1: Normalized Weighted Linear Sum
First normalize each signal across the candidate pool into $[0, 1]$ via Min-Max scaling:
$$\hat{S}_i(d) = \frac{S_i(d) - \min(S_i)}{\max(S_i) - \min(S_i) + \epsilon}$$

Then combine with explicit weights + additive or multiplicative meeting nudge:
$$S_{\text{chunk}}(d) = w_d \hat{S}_{\text{dense}}(d) + w_s \hat{S}_{\text{sparse}}(d) + w_k \hat{S}_{\text{keyword}}(d)$$

* **Additive Nudge**: $S_{\text{final}}(d) = S_{\text{chunk}}(d) + \alpha \cdot \hat{S}_{\text{meeting}}(m_d)$
* **Multiplicative Nudge**: $S_{\text{final}}(d) = S_{\text{chunk}}(d) \cdot \left(1 + \alpha \cdot \hat{S}_{\text{meeting}}(m_d)\right)$

| ✅ Pros | ❌ Cons |
|---|---|
| Preserves magnitude gaps (a `0.95` match strongly beats `0.55`). | Sensitive to outliers during min-max normalization; requires tuning weights ($w_d, w_s, w_k, \alpha$). |

### Option 2: Reciprocal Rank Fusion (RRF) — Scale-Invariant
Ignores raw score numbers completely and fuses **rank positions** ($1, 2, 3, \dots$) from each retriever (with constant $k = 60$):
$$S_{\text{RRF}}(d) = \sum_{r \in \{\text{dense}, \text{sparse}, \text{keyword}\}} \frac{w_r}{k + \text{rank}_r(d)} + \frac{w_m}{k + \text{rank}_{\text{meeting}}(m_d)}$$

| ✅ Pros | ❌ Cons |
|---|---|
| Zero scale/normalization headaches; handles uncalibrated SPLADE vs `ts_rank_cd` effortlessly. | Discards score confidence gaps (rank #1 with `0.99` looks nearly identical to rank #1 with `0.51`). |

### Other Ways to Nudge (Boost) Results
Beyond Level-1 meeting similarity, our `ScoreFusionStrategy` design allows layering additional nudges cleanly:
1. **Multiplicative vs. Additive Meeting Boost**: Multiplicative scaling rewards chunks that are *both* locally strong and from the right meeting, preventing weak chunks from winning just because the meeting title matched.
2. **Recency / Time-Decay Nudge**: Multiply or add $\exp(-\lambda \cdot \Delta t)$ when queries imply recent decisions.
3. **Metadata / Entity Match Nudge**: Boost chunks when query tokens match `participants` or `tags`.
4. **Data-Driven Learned Weights**: Once we build an evaluation dataset, fit $(w_d, w_s, w_k, \alpha)$ using logistic regression / grid search instead of manual constants.

---

## 4. Software Design: Clean / Hexagonal Architecture (SOLID)

```
src/meeting_mind/
├── domain/             # Pure Python dataclasses & abstract interfaces (ABC Ports) — zero external libs
├── application/        # Use Cases (IngestMeetingUseCase, SearchMeetingsUseCase) + ScoreFusionStrategy
├── infrastructure/     # Concrete Adapters (PostgreSQL/pgvector, BGE, SPLADE, Gemini, Chunkers)
├── presentation/       # Driving Adapters (FastAPI HTTP routes, stdio MCP server, CLI)
└── container.py        # Composition Root (wires dependencies via Dependency Injection)
```

Key patterns used: **Ports & Adapters**, **Repository**, **Strategy**, **Composite**, **Decorator/Fallback**, and **Dependency Injection**.

---

## 5. Architecture Decision Records (ADRs)

All technology and design decisions live in [`docs/decisions/`](./docs/decisions/README.md):
- [ADR-001](./docs/decisions/001-ingestion-method.md): Ingestion Method (REST API + MCP Tool)
- [ADR-002](./docs/decisions/002-chunking-strategy.md): Chunking Strategy (Section-aware + Recursive + Contextual)
- [ADR-003](./docs/decisions/003-multi-tenancy.md): Multi-Tenancy Strategy (Phased)
- [ADR-004](./docs/decisions/004-hierarchical-retrieval.md): Hierarchical Retrieval (1-Step Soft Boost via 4-Way RRF)
- [ADR-005](./docs/decisions/005-technology-stack.md): Technology Stack & 4 GB VRAM Budget
- [ADR-006](./docs/decisions/006-framework-structure.md): Clean/Hexagonal Architecture & Single-Daemon Topology
- [ADR-007](./docs/decisions/007-ann-hnsw-evaluation.md): ANN (HNSW) Recall Benchmark & Parameter Tuning

---

## 6. Evaluation Reports & Roadmap

- [x] **Calculate ANN Recall for HNSW Indexes ([ADR-007](./docs/decisions/007-ann-hnsw-evaluation.md), [Full Benchmark Report](./docs/benchmarks/ann-recall-report.md))**:
  - Benchmarked `1,750` GTX 1650 `BF16` chunks × `50` queries in isolated schema `ann_eval` across `(m, ef_construction) ∈ {(8,32), (16,64), (24,100), (32,128)}`, `ef_search ∈ {10..200}`, `K ∈ {5, 10, 20, 60}`, and filtered `hnsw.iterative_scan`.
  - **Findings Applied**: Exact `Seq Scan` (`~7.6 ms` dense) beats forced HNSW (`~14.2 ms` dense) at small scale, so HNSW DDL stays deferred in `schema.sql` below ~5k–10k chunks with tuned `(m=16, ef_construction=64)`. Query transactions now enforce `HNSW_EF_SEARCH=80` (`>= branch_limit=60`), `HNSW_ITERATIVE_SCAN=relaxed_order` (recovering 5%-tenant filtered Recall@20 from `10.4%/9.3%` to `99.9%/100.0%`), and single-key inner CTEs (`dense_raw`/`sparse_raw`) preserving HNSW `Index Scan` eligibility.
- [ ] **Analyze & Benchmark RAG Retrieval Quality (Blueprint in [RAG Evaluation Guide](./docs/rag-evaluation-pipeline.md))**:
  - Currently RRF `k=60`, `branch_limit=60`, `candidate_k=20`, `top_k=5`, and token budgets (`380`/`100`) are starting defaults.
  - Build a labeled evaluation dataset (30–50 realistic queries + graded gold chunks) and measure **Recall@K**, **MRR**, and **NDCG@5** across:
    - **1-Step Soft Boost** vs **2-Step Hard Filter**
    - **Metadata-Only Level-1** vs **`MaxP`** vs **`SumP`** meeting aggregation
    - **4-Way RRF** vs **Normalized Weighted Sum** vs **Multiplicative Boost**
    - **With vs Without `tsvector` keyword search** alongside SPLADE (testing acronyms, ticket IDs, exact names)
- [ ] **Raw Transcript Ingestion**: Add LLM topic-segmentation pre-pass before chunking raw speaker-turn transcripts.
- [ ] **Multi-Tenancy Phase 2**: Add `users` table, JWT issuance/validation middleware, and strict `user_id` isolation (`DEFAULT_USER_ID` is already non-nullable in Phase 1).
