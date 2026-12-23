# Meeting Mind

A **Meeting Intelligence Platform** that ingests structured meeting summaries from Google Meet, Zoom, and Microsoft Teams, stores normalized metadata alongside hybrid dense + sparse + full-text vectors in **PostgreSQL 16 (`pgvector`)**, and serves multi-stage **4-Way RRF + Cross-Encoder** retrieval to LLM agents over **MCP (`stdio`)** and **REST (FastAPI)**.

> **Built for Learning & Architectural Clarity**: Every major boundary—process topology, 4 GB GPU memory budgeting, WordPiece token slicing, 3NF SQL indexing, RRF scale-invariance, and HNSW vs. Whole-Scan crossover—is backed by explicit rationale and trade-offs in [`docs/decisions/`](./docs/decisions/README.md).

---

## 1. System Topology & Architectural Design

### Single-Daemon Process Topology

```mermaid
flowchart LR
    AGENT["LLM Agent (Claude / Cursor)"] -->|"stdio (JSON-RPC)"| MCP["Thin MCP Client (meeting-mind-mcp / httpx)"]
    MCP -->|"HTTP / JSON (5s connect, 120s read)"| API["FastAPI Daemon (127.0.0.1:8000)"]
    CLIENT["REST Client / UI / Future Webhook"] -->|"HTTP / JSON"| API

    API --> CORE["Application Use Cases + Domain Core"]
    CORE -->|"Batched JSON Framing (batch_size=15)"| GEMINI["Google Gemini API (Optional)"]
    CORE -->|"Serialized by asyncio.Semaphore(1)"| ML["Co-Resident GPU Models (GTX 1650 BF16)"]
    CORE -->|"Async Connection Pool (psycopg 3)"| DB["PostgreSQL 16 + pgvector v0.8.6"]
```

- **Why a Single FastAPI Daemon + Thin MCP Client ([ADR-006](./docs/decisions/006-framework-structure.md))**:
  - *Alternative rejected*: Loading PyTorch embedders/rerankers directly inside the `stdio` MCP subprocess.
  - *Why rejected*: Each LLM client session spawning an MCP child process would reload `~1.94 GB` of weights (10–15 s cold start) and crash a 4 GB GPU whenever FastAPI or a second client ran concurrently.
  - *Trade-off*: `meeting-mind serve` must be running before MCP calls succeed (MCP fails fast in `5s` with an actionable startup hint if the API server is offline).

### Clean / Hexagonal Architecture (`SOLID`)

```text
src/meeting_mind/
├── domain/             # Pure Python entities, SparseVector value object, exceptions & 7 ABC ports
├── application/        # Ingest, Search, Manage use cases, DTOs, GpuExecutor & FourWayRRFFusion
├── infrastructure/     # Concrete adapters: WordPiece chunkers, Gemini/fallback enrichers, BGE/SPLADE ML, PostgreSQL pool & repo
├── presentation/       # FastAPI routes/schemas, error mappers, thin MCPServer v2 wrapper, CLI
└── container.py        # Single Composition Root wiring Settings + adapters into Use Cases
```

- **Strict Dependency Rule**: `domain/` imports zero external libraries (`fastapi`, `torch`, `psycopg`, `google-genai`), allowing unit suites to mock ports and run without DB or GPU.
- **`SparseVector` Isolation**: Domain entities use standard 0-based BERT WordPiece token IDs (`0..30521`), while [`sparse_codec.py`](./src/meeting_mind/infrastructure/persistence/postgres/sparse_codec.py) isolates `pgvector`'s 1-based `{index+1:weight,...}/30522` wire format at the persistence boundary.
- **Single-Flight GPU Execution**: [`GpuExecutor`](./src/meeting_mind/application/use_cases/_gpu.py) wraps blocking PyTorch forward passes in `asyncio.to_thread` guarded by one shared `asyncio.Semaphore(1)` in [`container.py`](./src/meeting_mind/container.py), preventing concurrent ingestion + search requests from OOM-ing 4 GB VRAM.

---

## 2. Tech Stack, Models & Hardware Budget (GTX 1650 `BF16` Case Study)

| Stage / Role | Model / Component | Input Limit | Output / Storage | Verified Runtime (`GTX 1650 4 GB`, `BF16`) |
|---|---|---|---|---|
| **Dense Retrieval** | `BAAI/bge-large-en-v1.5` | `512` tokens | `1024-d` L2-normalized `vector(1024)` (`<=>`) | `batch_size=8` docs; `45.75 ms` query |
| **Sparse Retrieval** | `naver/splade-cocondenser-ensembledistil` | `512` tokens | `30,522-d` `sparsevec(30522)` (`<#>`, `~50–250` active terms) | `batch_size=8`; `13.98 ms` query |
| **Keyword Retrieval** | PostgreSQL Full-Text (`english`) | Unlimited | Stemmed `tsvector` + GIN (`ts_rank_cd(..., 32)`) | Exact IDs, acronyms, ticket keys |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | `1,024` tokens (`8,192` max) | `1` scalar logit per `(query, chunk)` → sigmoid `(0, 1)` | `batch_size=4`; `4.00 s` for 20 × ~400-tok chunks |
| **Context Framing** | `gemini-2.0-flash` + Fallback | Batched (`15` chunks/call) | `<= 100`-token `context_prefix` stored alongside chunk | Optional via `ENABLE_CLOUD_ENRICHMENT` |
| **Database** | PostgreSQL 16 + `pgvector v0.8.6` | ACID + hybrid vectors | Single DB (`meetings`, `participants`, `meeting_participants`, `chunks`) | Local port `5432` |

### Why `torch.bfloat16` Over `FP16` and `CPU FP32` ([ADR-005](./docs/decisions/005-technology-stack.md))
- **The GTX 1650 Hardware Trap**: Turing `sm_75` TU117 GPUs lack native `FP16` Tensor Cores—benchmarking 20 × ~400-token chunks showed **`FP16` ran ~4.1× slower (`16.43 s`)** than `BF16` (`4.00 s`), while **`CPU FP32` took `22.96 s`**.
- **Single-DB Co-Residency**: Holding all three `BF16` models in FastAPI uses **`1,939.72 MiB`** resting and **`2,095.09 MiB`** peak VRAM during reranking—leaving **`~1,169 MiB`** free under Windows WDDM (`~3.29 GB` usable). Using one PostgreSQL database avoids syncing a separate Vector DB against relational metadata, at the cost of installing the CUDA PyTorch wheel on Windows.
- *Flexibility*: Set `TORCH_DTYPE`, `*_DEVICE=cpu`, or swap `RERANKER_MODEL_NAME` (e.g., to a smaller cross-encoder for sub-second searches) in `.env`.

---

## 3. End-to-End Pipelines

### Flow A — Ingestion Pipeline (Write Path)

```mermaid
flowchart LR
    IN["1. Summary + Metadata\n(title, raw_content, platform, participants, tags)"] --> HASH["2. Deduplicate\nSHA-256(title + '\\n' + raw_content)\nper user_id"]
    HASH --> CHUNK["3. Composite Chunker\nMarkdown Headings -> Recursive\n(<= 380 WordPiece tokens)"]
    CHUNK --> ENRICH["4. Batched Context Enricher\nGemini (15 chunks/call, temp=0.2)\nor Deterministic Fallback (<= 100 tok)"]
    ENRICH --> BUDGET["5. Hard Ceiling Guard\ntruncate(..., MAX_EMBED_TOKENS=510)"]
    BUDGET --> EMB["6. Dual GPU Embed (BF16)\nLevel-1 Metadata + Level-2 Chunks\n(1024d Dense + 30522d Sparse)"]
    EMB --> TX["7. Single ACID Transaction\nUpsert 3NF Participants + Insert"]
```

1. **Idempotent Deduplication**: `compute_content_hash` returns the existing meeting (`duplicate=True`, HTTP `200`) if the same `user_id` already indexed `(title, raw_content)`—including race-safe recovery if two identical uploads commit concurrently (`UNIQUE (user_id, content_hash)`).
2. **WordPiece Token Budgeting ([ADR-002](./docs/decisions/002-chunking-strategy.md))**: Character estimates break on URLs and code. [`MarkdownSectionParser`](./src/meeting_mind/infrastructure/chunking/section_aware.py) splits headings outside triple-backtick/`~~~` code fences (`#` comments inside code are ignored), and oversized sections split recursively using `BAAI/bge-large-en-v1.5`'s WordPiece tokenizer (`MAX_CHUNK_TOKENS=380`). Reserving `MAX_PREFIX_TOKENS=100` guarantees `context_prefix + content <= 510` tokens (`+ 2` `[CLS]`/`[SEP]` = strict `512` model ceiling).
3. **Resilient Context Framing**: When `ENABLE_CLOUD_ENRICHMENT=true` and `GEMINI_API_KEY` is configured, [`GeminiBatchedContextEnricher`](./src/meeting_mind/infrastructure/enrichment/gemini.py) sub-batches chunks (`batch_size=15`); any missing indices, API errors, or disabled-cloud runs seamlessly fall back per-chunk to [`DeterministicMetadataEnricher`](./src/meeting_mind/infrastructure/enrichment/metadata_fallback.py) (`Meeting: <title> (<YYYY-MM-DD>) | Overview: ... | Section: ... | Participants: ...`, capped at 8 participants).

### Flow B — Hierarchical Retrieval & Reranking Pipeline (Read Path)

```mermaid
flowchart TD
    Q["1. Query + Optional Filters\n(platform, dates, participants, tags)"] --> QEMB["2. Embed Query Once (GPU BF16)\n-> 1024d Dense (BGE query prefix)\n-> 30522d Sparse (SPLADE, min_weight=0.05)"]

    QEMB --> L1["3a. Level-1: meetings table\nMetadata-only 3-way CTEs\n(Dense + Sparse + OR tsvector)"]
    QEMB --> L2["3b. Level-2: chunks table\nParallel 3-way CTEs (limit 60/branch)\n(Dense + Sparse < 0 + OR content_tsv)"]

    L1 --> RRF["4. FourWayRRFFusion\nFuses chunk ranks + inherited\nparent_meeting_rank (k=60)"]
    L2 --> RRF

    RRF --> CAND["5. Slice Top candidate_k (20)"]
    CAND --> RERANK["6. bge-reranker-v2-m3 (max_len=1024)\nJoint Cross-Attention -> Sigmoid Score"]
    RERANK --> OUT["7. Diversity Cap (max_chunks_per_meeting)\n-> Final top_k (5) Results"]
```

- **PostgreSQL Execution Rules ([`repository.py`](./src/meeting_mind/infrastructure/persistence/postgres/repository.py))**:
  - **HNSW Session GUCs**: Search transactions execute `SET LOCAL hnsw.ef_search = max(HNSW_EF_SEARCH, branch_limit)` (`80` default) and `SET LOCAL hnsw.iterative_scan = 'relaxed_order'`.
  - **Direct Branch CTEs & Single-Key Vector Ordering**: Each signal branch (`dense_raw`, `sparse_raw`, `keyword_hits`) scans base tables independently rather than sharing one materialized CTE, and vector `LIMIT` subqueries sort strictly by a single vector operator (`ORDER BY dense_vec <=> q ASC`) before deterministic UUID tie-breaking (`ROW_NUMBER() OVER (ORDER BY dist ASC, id ASC)`)—keeping GIN and HNSW index scans eligible.
  - **`OR`-Joined Full-Text Query**: Natural-language questions (`plainto_tsquery` joined with `|`) prevent zero-hit `AND` collapses when a non-essential conversational word is missing; `ts_rank_cd(..., 32)` normalizes score length into `[0, 1)`.
  - **Sparse Cutoff**: Sparse branches include `(sparse_vec <#> q) < 0` so zero-overlap chunks never waste top candidate slots.

---

## 4. Score Fusion & Hierarchical Rationale

### The Raw Score Scale Problem
At fusion time, signals live on incompatible numerical scales:
- **Dense**: cosine similarity $\in [-1, 1]$
- **SPLADE Sparse**: negative inner product magnitude $\in [0, 25+]$ (unbounded positive)
- **Keyword**: `ts_rank_cd(..., 32)` $\in [0, 1)$

Naively summing raw scores allows SPLADE's larger numbers to overwhelm dense semantics.

### Active Production Strategy: `FourWayRRFFusion` ([`fusion.py`](./src/meeting_mind/application/services/fusion.py))
Rather than calibrating raw numbers, [`FourWayRRFFusion`](./src/meeting_mind/application/services/fusion.py) fuses **rank positions** ($r \ge 1$) with smoothing constant $k = 60$ *(any branch that did not match the item contributes `0`)*:

1. **Level-1 Meeting Ranking (3-Way RRF on Metadata)**:
   $$S_{\text{L1}}(m) = \frac{1.0}{60 + \text{rank}_{\text{dense}}(m)} + \frac{1.0}{60 + \text{rank}_{\text{sparse}}(m)} + \frac{0.7}{60 + \text{rank}_{\text{keyword}}(m)}$$
   Sorted descending to produce $\text{rank}_{\text{meeting}}(m) \in \{1, 2, \dots\}$.

2. **Level-2 Chunk Fusion (4-Way RRF Soft Boost)**:
   $$S_{\text{RRF}}(c) = \frac{1.0}{60 + \text{rank}_{\text{dense}}(c)} + \frac{1.0}{60 + \text{rank}_{\text{sparse}}(c)} + \frac{0.7}{60 + \text{rank}_{\text{keyword}}(c)} + \frac{0.4}{60 + \text{rank}_{\text{meeting}}(m_c)}$$

- **Why 1-Step Soft Boost vs. 2-Step Hard Filter ([ADR-004](./docs/decisions/004-hierarchical-retrieval.md))**: Filtering chunks strictly to Top-K meetings from Step 1 permanently drops great chunks whenever a meeting title/description is generic. Soft boosting lets globally strong chunks survive to reach the Cross-Encoder while nudging contextually aligned meetings upward. *(Trade-off: keyword-less supporting chunks from a matched meeting that miss global Top-60 per branch are not pulled in.)*
- **Why Metadata-Only Level-1 vs. `MaxP`**: `MaxP` (*Max-Passage*) ranks each parent meeting by its single highest-scoring chunk. If Level-1 used `MaxP`, a chunk's own high score would boost its parent meeting and double-count back into that same chunk—as well as inflate weak, unrelated chunks inside the same meeting ("coattail bias"). Keeping Level-1 strictly on meeting metadata gives the chunk an independent second opinion.

> **Experimental Variants Planned (Not Yet Implemented)**: [`docs/rag-evaluation-pipeline.md`](./docs/rag-evaluation-pipeline.md) specifies future pluggable `ScoreFusionStrategy` experiments—Normalized Weighted Linear Sum (Min-Max scaling), Multiplicative Meeting Boost ($S_{\text{chunk}} \cdot (1 + \alpha S_{\text{meeting}})$), `MaxP`/`SumP` aggregation, and 2-Step Hard Filtering—to benchmark via `Recall@K`, `MRR`, and `NDCG@5`.

---

## 5. Database Schema (3NF + Hybrid Vectors)

Defined in [`schema.sql`](./src/meeting_mind/infrastructure/persistence/postgres/schema.sql):

```mermaid
erDiagram
    MEETINGS ||--o{ CHUNKS : "ON DELETE CASCADE"
    MEETINGS ||--o{ MEETING_PARTICIPANTS : "links"
    PARTICIPANTS ||--o{ MEETING_PARTICIPANTS : "references"

    MEETINGS {
        uuid meeting_id PK
        uuid user_id "NOT NULL"
        text title
        text raw_content
        text content_hash "UNIQUE(user_id, content_hash)"
        text platform
        timestamptz meeting_date
        text_array tags "GIN indexed"
        vector dense_vec "vector(1024)"
        sparsevec sparse_vec "sparsevec(30522)"
        tsvector metadata_tsv "Explicit (title+desc+participants+tags)"
    }
    PARTICIPANTS {
        uuid participant_id PK
        uuid owner_user_id "UNIQUE(owner_user_id, lower(name))"
        text name
        text email
        uuid linked_user_id "Reserved for Phase 2"
    }
    CHUNKS {
        uuid chunk_id PK
        uuid meeting_id FK
        uuid user_id "NOT NULL (denormalized filter)"
        text section_title
        text content
        text context_prefix
        text enrichment_mode "'gemini' | 'fallback'"
        int chunk_index
        vector dense_vec "vector(1024)"
        sparsevec sparse_vec "sparsevec(30522)"
        tsvector content_tsv "GENERATED (excludes context_prefix)"
    }
```

- **Why `user_id UUID NOT NULL` everywhere ([ADR-003](./docs/decisions/003-multi-tenancy.md))**: Phase 1 injects `DEFAULT_USER_ID`, preventing `WHERE user_id = NULL` (`UNKNOWN`) SQL bugs and making Phase 2 JWT multi-tenancy zero-migration on vector tables. `chunks.user_id` is intentionally denormalized to avoid joining `meetings` when metadata filters are absent.
- **Why 3NF `participants`**: Avoids repeating speaker rows across recurring meetings; upserts atomically on `(owner_user_id, lower(name))` while retaining `linked_user_id` for future workspace SSO sharing.
- **Why `content_tsv` excludes `context_prefix`**: Prevents keywords in a meeting's overall title/framing prefix from polluting `tsvector` exact-keyword hits on every unrelated chunk inside that meeting. (`meetings.metadata_tsv` is populated explicitly on insert so normalized participant names are indexed too.)
- **Deferred HNSW Indexes**: `idx_chunks_dense_hnsw` and `idx_chunks_sparse_hnsw` (`WITH (m = 16, ef_construction = 64)`) remain commented out in `schema.sql` while corpora stay below `~5k–10k` chunks (where exact `Seq Scan` is already ~2× faster at `~7.4 ms`).

---

## 6. Architecture Decision & Trade-off Summary

Full rationale and rejected options for every decision live in [`docs/decisions/`](./docs/decisions/README.md):

| ADR | Choice | Rejected Alternatives | Key Trade-off |
|---|---|---|---|
| [001](./docs/decisions/001-ingestion-method.md) | REST API + thin MCP wrapper | Webhooks only; folder watcher | Manual ingest today for fast iteration; webhooks plug cleanly into `POST /meetings` later |
| [002](./docs/decisions/002-chunking-strategy.md) | Section + WordPiece recursive (`<=380`) + batched Gemini (`15`/call) + fallback | Fixed windows; char counts; `N` LLM calls | Loads BERT tokenizer during chunking, but prevents `512`-token truncation & isolates secrets |
| [003](./docs/decisions/003-multi-tenancy.md) | Phased non-null `user_id` → Phase 2 JWT | Nullable `user_id`; per-tenant DBs | Zero schema rewrite for multi-user, requires strict tenant predicate discipline in repo SQL |
| [004](./docs/decisions/004-hierarchical-retrieval.md) | 1-step parallel + metadata Level-1 + 4-way RRF + cross-encoder | Strict 2-step filter; baseline `MaxP` | Preserves recall & avoids `MaxP` double-counting; missed keyword-less siblings tested in eval |
| [005](./docs/decisions/005-technology-stack.md) | Python 3.12, FastAPI, Postgres 16 + `pgvector`, `BF16` co-residency | Split Vector DB; `FP16`; CPU-only | CUDA `cu130` wheel required first on Windows; keeps 3 models in `~2.09 GB` VRAM at `4.00 s` rerank |
| [006](./docs/decisions/006-framework-structure.md) | Hexagonal/SOLID layers + thin `httpx` MCP → single FastAPI daemon | Monolith; ML models inside MCP | FastAPI must run prior to MCP calls, avoiding 4 GB VRAM crashes & slow MCP spawns |
| [007](./docs/decisions/007-ann-hnsw-evaluation.md) | Defer HNSW `<5k–10k` rows; `(m=16, ef_con=64)`; `ef_search=80`; `relaxed_order` | Unconditional HNSW; default `ef_search=40` / `off` | Exact `Seq Scan` wins at `1,750` rows; guarantees `99.9%–100%` filtered recall once indexed |

---

## 7. Quickstart, Configuration & API Reference

### Setup & Run (Windows / Local GPU)
1. **Prerequisites**: Python `>=3.11` (developed on `3.12.16`), PostgreSQL 16 with `pgvector v0.8.6` (`vector.dll` + extension files installed; on Windows you can run `.\scripts\install_pgvector.ps1 -SourceDir <extracted-pgvector-dir>`), and NVIDIA CUDA driver.
2. **Create virtual environment & install CUDA PyTorch FIRST** *(Warning: PyPI's default `torch` is CPU-only, which raises `EmbeddingError` when `.env` sets `*_DEVICE=cuda`)*:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch --index-url https://download.pytorch.org/whl/cu130
   pip install -e ".[dev]"
   ```
3. **Configure environment**:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` (`DATABASE_URL`, optionally add `GEMINI_API_KEY` or set `ENABLE_CLOUD_ENRICHMENT=false` for 100% offline ingestion). Other `Settings` defaults (`MAX_EMBED_TOKENS=510`, `CORS_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000"]`) can also be overridden via `.env`.
4. **Initialize PostgreSQL schema & start FastAPI**:
   > **Windows Note**: Always launch via `meeting-mind serve` (which uses `asyncio.SelectorEventLoop` cleanly for `psycopg` async) rather than bare `uvicorn`.
   ```powershell
   meeting-mind init-db              # add --reset to drop & recreate tables cleanly
   meeting-mind serve                # starts single ML + DB daemon on http://127.0.0.1:8000
   ```
5. **Connect Thin MCP Server (Claude Desktop / Cursor / IDE)** *(once FastAPI is running; adjust the `.venv` path for your checkout)*:
   ```json
   {
     "mcpServers": {
       "meeting-mind": {
         "command": "D:\\workspace\\meeting-mind\\.venv\\Scripts\\meeting-mind-mcp.exe"
       }
     }
   }
   ```
   *(Or invoke `meeting-mind mcp`.)*
6. **Verify & Benchmark**:
   ```powershell
   pytest tests/unit -v                          # pure unit suite (no DB or GPU required)
   pytest tests/integration -v                   # live E2E test (requires Postgres + GTX 1650 + cached HF models)
   python -m eval.ann.runner                     # isolated ann_eval HNSW recall sweep -> docs/benchmarks/ann-recall-report.md
   ```

### REST API Endpoints (`src/meeting_mind/presentation/api/`)

| Method & Path | Purpose & Key Params | Responses |
|---|---|---|
| `GET /health` | Liveness check (`{"status": "ok", "service": "meeting-mind"}`) | `200` |
| `POST /meetings` | Ingest (`title`, `raw_content`, optional `description`, `platform`, `meeting_date`, `participants` `[{"name","email?"}]`, `tags`) | `201` created · `200` (`duplicate: true`) · `400`/`409`/`422`/`500` |
| `GET /meetings` | List meetings (`limit=20` `[1..100]`, `offset=0` `[0+]`) | `200` · `400`/`422`/`500` |
| `GET /meetings/{meeting_id}` | Fetch meeting metadata & normalized participants (UUID) | `200` · `404`/`422`/`500` |
| `DELETE /meetings/{meeting_id}` | Delete meeting & cascade chunks/links | `204` · `404`/`422`/`500` |
| `POST /meetings/search` | Hybrid search (`query`, `top_k=5`, `candidate_k=20 >= top_k`, `branch_limit=60`, `max_chunks_per_meeting`, `filters`: `platform`/`date_from`/`date_to`/`participants`/`tags`) | `200` (`results` + `signal_ranks`) · `400`/`422`/`500` |

### MCP Tools (`meeting-mind-mcp` / `MCPServer` v2)

| Tool Name | Arguments | Notes |
|---|---|---|
| `search_meetings` | `query`, `top_k=5`, `platform`, `date_from`, `date_to`, `participants`, `tags`, `max_chunks_per_meeting` | Uses API defaults for `candidate_k=20`, `branch_limit=60`; returns formatted chunks + scores |
| `ingest_meeting` | `title`, `raw_content`, `description`, `platform="unknown"`, `meeting_date`, `participants` (`List[str]`), `tags` | Reports newly indexed vs duplicate meeting ID & chunk count |
| `list_meetings` | `limit=20`, `offset=0` | Bullet summary of stored meetings |
| `get_meeting` | `meeting_id` | Returns full metadata, participants, tags, description |
| `delete_meeting` | `meeting_id` | Handles `404` gracefully without raising an error flag |

---

## 8. Evaluation Reports & Roadmap

- [x] **ANN Recall vs. Exact Scan Benchmark ([ADR-007](./docs/decisions/007-ann-hnsw-evaluation.md), [Full Report](./docs/benchmarks/ann-recall-report.md))**:
  - Benchmarked `1,750` GTX 1650 `BF16` chunks × `50` queries in isolated schema `ann_eval` across `(m, ef_construction) ∈ {(8,32), (16,64), (24,100), (32,128)}`, `ef_search ∈ {10..200}`, `K ∈ {5, 10, 20, 60}`, and filtered `hnsw.iterative_scan`.
  - **Key Measurements**: Exact `Seq Scan` (`7.14–7.46 ms` dense; `2.20–2.31 ms` sparse) beats forced dense HNSW (`13.39–14.98 ms`) at current scale (`1,750` rows); `(m=16, ef_construction=64)` hits `1.0000` unfiltered recall (`13.68 MB` dense / `2.59 MB` sparse); `hnsw.ef_search = 80` clears `branch_limit=60` (`0.6560` → `0.9510` on thin `m=8` sparse); and `hnsw.iterative_scan = relaxed_order` prevents `5%`-tenant post-filter starvation (`0.1130`/`0.0930` with `50/50` starved → `0.9990`/`1.0000` with `0/50` starved).
- [ ] **RAG Retrieval Quality Ablations *(Blueprint Only — Not Yet Implemented)* ([`docs/rag-evaluation-pipeline.md`](./docs/rag-evaluation-pipeline.md))**:
  - Build a 30–50 query graded dataset and benchmark `Recall@K`, `MRR`, and `NDCG@5` across 1-step vs 2-step, metadata Level-1 vs `MaxP`/`SumP`, 4-way RRF vs Min-Max Weighted Sum vs Multiplicative Boost, and `tsvector` signal ablation.
- [ ] **Raw Transcript Ingestion**: Add an LLM topic-segmentation pass prior to chunking unformatted speaker-turn transcripts.
- [ ] **Multi-Tenancy Phase 2**: Add `users` table + PyJWT authentication (`user_id` scoping is already non-nullable throughout Phase 1).
