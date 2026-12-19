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

### Architecture Decisions
- All major decisions are tracked in `docs/decisions/` as Architecture Decision Records (ADRs).
- Each ADR captures: Context, Options Considered, Decision, Trade-offs, and What We Learned.

### Code Quality
- Write clean, well-commented code — comments explain *why*, not *what*.
- Every module should have a clear single responsibility.
- Tests are not optional — they're part of learning.

## Project Scope (Layers)
1. **Ingestion Layer** — How meeting data enters the system (decision pending)
2. **Storage & Embedding Layer** — Hybrid embedding (dense + sparse vectors)
3. **Retrieval & Serving Layer** — Hybrid retrieval → cross-encoder re-ranking → MCP tools

## Key Technical Directions (Decided)
- **Language**: Python + FastAPI + MCP Python SDK
- **Storage**: PostgreSQL with pgvector (single DB for relational + dense + sparse + full-text)
- **Dense Embedding**: BAAI/bge-large-en-v1.5 (1024 dims, local, free)
- **Sparse Embedding**: naver/splade-cocondenser-ensembledistil (local, free)
- **Cross-Encoder**: BAAI/bge-reranker-v2-m3 (local, free)
- **LLM (ingestion enrichment)**: Google Gemini API
- **Ingestion**: REST API + MCP tool (ADR-001)
- **Chunking**: Section-aware (structured) + recursive split (unknown) + contextual enrichment via LLM (ADR-002)
- **Multi-tenancy**: Phased — single-user now, schema includes user_id from day one (ADR-003)
- **Retrieval**: One-step parallel search on meetings + chunks, `MaxP` aggregation, 4-way RRF soft meeting boost (Dense + Sparse SPLADE + Keyword `tsvector` + Parent Meeting rank), cross-encoder re-rank (ADR-004)
- **Input types**: Structured summaries only for now; raw transcripts are TODO
- **Access control**: Owner-only for Phase 1

## Key Technical Directions (Pending / Evaluation TODOs)
- **Score fusion strategy & tuning**: Compare Normalized Weighted Sum vs. Reciprocal Rank Fusion (RRF), and Additive vs. Multiplicative meeting boost (avoiding raw SPLADE/cosine scale mismatch)
- **Retrieval quality evaluation**: Build labeled query/chunk test set to measure Recall@K, MRR, and NDCG@10 instead of fixed magic numbers (`0.5/0.3/0.2`, `candidate_k=20`)
- **HNSW ANN Recall analysis**: Add pgvector HNSW indexes (`vector_cosine_ops`, `sparsevec_ip_ops`) and calculate ANN Recall@K vs exact brute-force scan while tuning `m`, `ef_construction`, and `hnsw.ef_search`
- **Chunk size limits & token budget**: Keep chunks + contextual prefix safely within the `512` token ceiling of `bge-large-en-v1.5` and `SPLADE`
- **Gemini model variant**: Contextual enrichment (`gemini-2.0-flash` vs alternatives)
- **LLD & Clean Architecture Redesign**: Designing and implementing `domain` → `application` → `infrastructure` → `presentation` step-by-step with SOLID principles

## Meeting Platforms Targeted
- Google Meet
- Zoom
- Microsoft Teams
