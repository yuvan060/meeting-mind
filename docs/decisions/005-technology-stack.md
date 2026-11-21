# ADR-005: Technology Stack

**Status**: Decided  
**Date**: 2026-11-21

## Context
We need to choose the programming language, framework, storage, embedding models, and re-ranking model for the Meeting Mind platform.

## Decisions

### Language & Framework
- **Python** — natural fit for the ML/embedding ecosystem (sentence-transformers, FlagEmbedding)
- **FastAPI** — modern async Python web framework for the REST API
- **MCP Python SDK** — for the stdio MCP server

### Storage
- **PostgreSQL with pgvector** — single database for everything:
  - Relational data (meetings, users, auth)
  - Dense vectors (`vector(1024)` type via pgvector)
  - Sparse vectors (`sparsevec` type via pgvector)
  - Full-text search (`tsvector` for keyword matching)
- Why not a separate vector DB (Qdrant, Chroma)?
  - Single DB = simpler ops, one backup, one connection
  - pgvector supports both dense and sparse vectors
  - Full-text search is built into PostgreSQL
  - At our scale (hundreds to low thousands of meetings), pgvector performance is sufficient

### Dense Embedding Model
- **BAAI/bge-large-en-v1.5** (1024 dims, ~1.3 GB)
- Local, free, runs via sentence-transformers
- Top-tier English retrieval quality (~54.3 NDCG@10 on MTEB Retrieval)
- Fallback plan: if too heavy for hardware, drop to bge-base (768d, 440 MB) or bge-small (384d, 130 MB)

### Sparse Embedding Model
- **naver/splade-cocondenser-ensembledistil** (~500 MB)
- Learned sparse vectors with term expansion (better than BM25)
- Local, free
- Outputs sparse weight vectors stored in pgvector's `sparsevec` type

### Cross-Encoder (Re-ranker)
- **BAAI/bge-reranker-v2-m3** (~2.2 GB)
- Top-tier quality, supports up to 8192 token context
- Multilingual (future-proof)
- Same BAAI ecosystem as the embedding model
- Evaluated on CPU or loaded dynamically on demand (top-20 pairs take <250ms)

### LLM for Contextual Chunk Enrichment
- **Google Gemini API** — used at ingestion time to generate contextual prefixes for chunks
- API-based (not local) — requires API key

## Hardware Constraints & VRAM Allocation (Option A Decided)
- **Detected GPU**: NVIDIA GeForce GTX 1650 (4 GB VRAM)
- **VRAM Budget Plan**:
  - `bge-large-en-v1.5` (dense): ~2.5 GB (loaded on GPU for high throughput)
  - `SPLADE` (sparse): ~1.0 GB (can run on CPU or GPU if headroom permits)
  - `bge-reranker-v2-m3`: Evaluated on CPU (or loaded on-demand for top-K candidates)
  - Prevents CUDA OOM while retaining the highest retrieval quality tier (`bge-large` + `bge-reranker-v2-m3`)

## Trade-offs
- ✅ Entire BAAI/BGE ecosystem — consistent, well-benchmarked
- ✅ All models run locally and free (except Gemini for chunk enrichment)
- ✅ Single database (PostgreSQL) for everything
- ❌ Three ML models to manage (dense + sparse + reranker)
- ❌ ~7.5 GB GPU memory at query time
- ❌ bge-large is English-only (multilingual would require BGE-M3)
