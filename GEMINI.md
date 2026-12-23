# Meeting Mind — Project Rules & Context

## Project Location
- **Active Project Root**: `D:\workspace\meeting-mind`
- **Virtual Environment**: `D:\workspace\meeting-mind\.venv` (Python 3.12.16)

## Project Identity
- **Name**: Meeting Mind
- **Purpose**: A Meeting Intelligence Platform — store meeting summaries/transcripts and expose them via MCP tools for LLM agents, with hybrid embedding storage and cross-encoder re-ranking.
- **Primary Goal**: Learning project — every decision must be discussed with the user, explaining *why* a choice is made, what alternatives exist, and what trade-offs are involved.

## Guardrails

### Learning-First Approach
- **Never** silently pick a technology, library, or architecture pattern. Always present options with trade-offs and let the user decide.
- When implementing anything, explain the *why* behind the approach — not just the *what*.
- Use analogies and mental models where helpful.
- If a concept is new to the user, explain it before using it.

### Architecture & Code Quality
- Follow **Clean / Hexagonal Architecture** (`domain` → `application` → `infrastructure` → `presentation` + `container.py`) and **SOLID** principles (ADR-006).
- `domain/` must stay pure Python (zero FastAPI, PyTorch, Gemini, or psycopg dependencies).
- Track all major decisions in `docs/decisions/` as Architecture Decision Records (ADRs).
- Write clean, well-commented code — comments explain *why*, not *what*.
- Tests are not optional — unit tests must mock domain ports without requiring DB or GPU.

## Decided Architecture & Stack
- **Language & Stack**: Python 3.12 (`torch==2.14.1+cu130`), FastAPI, MCP Python SDK, `psycopg[binary,pool]` + `pgvector`, `transformers` / `sentence-transformers` (ADR-005, ADR-006)
- **Process Topology**: FastAPI (`127.0.0.1:8000`) is the single daemon hosting DB + ML models; `stdio` MCP server is a thin `httpx` client wrapping FastAPI (ADR-006)
- **Storage**: PostgreSQL 16 + `pgvector v0.8.6` (`vector(1024)`, `sparsevec(30522)`, `tsvector` GIN)
- **ML Models & Verified GTX 1650 Execution (`BF16` GPU Co-Residency)**:
  - Dense: `BAAI/bge-large-en-v1.5` (1024 dims, 512-token max) — `CUDA BF16`
  - Sparse: `naver/splade-cocondenser-ensembledistil` (30522 dims, 512-token max) — `CUDA BF16`
  - Cross-Encoder: `BAAI/bge-reranker-v2-m3` (`bs=4`, 1 scalar score) — `CUDA BF16` (`~2.09 GB` peak VRAM across all 3 models, `~4.0 s` for 20 × ~400-tok chunks; avoids slow GTX 1650 `FP16` and `23 s` CPU)
- **Ingestion & Chunking (ADR-001, ADR-002)**:
  - REST API + thin MCP tool (`ingest_meeting`, `search_meetings`, plus meeting CRUD & `content_hash` deduplication)
  - Section-aware + recursive splitting, budgeted with BERT WordPiece tokenizer (`~380` chunk tokens + `~100` prefix tokens `<= 512`)
  - **Batched** Gemini enrichment (`batch_size=15` structured chunks/call) with `ENABLE_CLOUD_ENRICHMENT` privacy toggle and deterministic metadata fallback
  - Structured summaries only for now; raw transcripts are TODO
- **Retrieval (ADR-004)**:
  - One-step parallel search + Soft Meeting Boost via **4-Way RRF** (`dense_rank`, `sparse_rank`, `keyword_rank`, `parent_meeting_rank`) + Cross-Encoder reranking
  - Level-1 (`meetings`) uses meeting metadata 3-way RRF only (`MaxP` deferred to beta/evaluation experiments)
  - Keyword search uses `OR`-joined stemmed `tsquery` on `section_title + content` (excluding `context_prefix`)
- **Multi-Tenancy (ADR-003)**:
  - Non-nullable `user_id UUID NOT NULL` everywhere (`DEFAULT_USER_ID` in Phase 1) and `HNSW_ITERATIVE_SCAN=relaxed_order` enforced per search transaction; Phase 2 adds `users` table + JWT auth

## Completed Evaluation & Pending TODOs
- **ANN HNSW Recall Benchmark (Completed — ADR-007, `docs/benchmarks/ann-recall-report.md`)**: Swept `1,750` GTX 1650 `BF16` chunks × `50` queries in `ann_eval`; kept HNSW DDL deferred in `schema.sql` below ~5k–10k chunks with optimal `(m=16, ef_construction=64)`, raised `HNSW_EF_SEARCH=80`, enabled `HNSW_ITERATIVE_SCAN=relaxed_order`, and fixed multi-column `ORDER BY` via inner single-key CTEs (`dense_raw`/`sparse_raw`).
- **Retrieval quality benchmark (Blueprint in `docs/rag-evaluation-pipeline.md`)**: Build 30–50 labeled queries measuring Recall@K, MRR, NDCG@5 comparing 1-step vs 2-step, metadata Level-1 vs `MaxP` vs `SumP`, 4-way RRF vs normalized weighted sum, and with/without `tsvector`.

## Meeting Platforms Targeted
- Google Meet, Zoom, Microsoft Teams
