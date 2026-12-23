# Architecture Decision Records (ADRs)

This directory captures **every major architectural choice** in Meeting Mind—why we chose it, which alternatives we rejected, and what trade-offs we accepted.

## How Decisions Fit Together (Constraint Chain)
1. **Hardware drives Topology (`ADR-005` → `ADR-006`)**: A 4 GB GTX 1650 (`~3.29 GB` WDDM usable) holds all three `BF16` models cleanly (`~2.09 GB` peak) *only* if they live in **one process**. That directly forced FastAPI to be the single ML+DB host while `stdio` MCP stays a thin `httpx` wrapper.
2. **Model Token Limits drive Chunking (`ADR-005` → `ADR-002`)**: `bge-large-en-v1.5` and `SPLADE` silently drop tokens past `512` WordPiece tokens, which drove strict `380`-chunk + `100`-prefix token budgeting (`<= 510` embed cap) and batched Gemini enrichment.
3. **Tenancy Scoping drives HNSW Query Tuning (`ADR-003` → `ADR-007`)**: Requiring `user_id UUID NOT NULL` everywhere enables tenant isolation—and benchmarking proved `WHERE user_id = ...` collapses naive HNSW recall (`11.3%`/`9.3%`) unless paired with `hnsw.iterative_scan = 'relaxed_order'` and `hnsw.ef_search >= branch_limit`.
4. **Hybrid Score Incompatibility drives RRF (`ADR-004`)**: Unbounded SPLADE inner products drown bounded cosine similarities under naive linear addition, motivating scale-invariant 4-Way RRF with metadata-only Level-1 nudging (`MaxP` and weighted sums are planned ablations in [RAG Evaluation Pipeline](../rag-evaluation-pipeline.md)).

---

## Decision & Trade-off Matrix

| ADR | Title & Selected Choice | Rejected Alternatives | What We Gain | What We Trade Off | Status |
|---|---|---|---|---|---|
| [ADR-001](./001-ingestion-method.md) | **Ingestion Method**: REST API + thin MCP tool wrapping it (`Option A + B`) | Webhooks only; folder watcher | Platform-agnostic (GMeet/Zoom/Teams); webhooks plug into `POST /meetings` cleanly later | Manual ingest until platform webhook connectors are added | Decided |
| [ADR-002](./002-chunking-strategy.md) | **Chunking & Contextual Enrichment**: Section-aware + WordPiece-budgeted recursive (`<=380` tok) + batched Gemini (`batch_size=15`) + local fallback | Fixed windows; character counts; `N` sequential LLM calls; raw embeddings only | Zero silent `512`-token truncation; URL-safe WordPiece splits; privacy toggle (`ENABLE_CLOUD_ENRICHMENT=false`) | Requires loading BERT tokenizer during chunking; raw speaker-turn transcripts remain TODO | Decided |
| [ADR-003](./003-multi-tenancy.md) | **Multi-Tenancy**: Phased (`user_id UUID NOT NULL` from day one; Phase 2 JWT + `users`) | Nullable `user_id`; collection-per-tenant in Phase 1 | Zero SQL `= NULL` (`UNKNOWN`) bugs; Phase 1 → Phase 2 requires zero vector-table schema migration | Shared storage requires strict `WHERE user_id = ...` discipline on every query | Decided |
| [ADR-004](./004-hierarchical-retrieval.md) | **Hierarchical Retrieval**: 1-step parallel (`meetings` metadata 3-way RRF + `chunks` 3-way `OR` search) → 4-Way RRF → Cross-Encoder | Flat global search; strict 2-step cutoff; baseline `MaxP` | Avoids Level-1 hard-cutoff recall drops; scale-invariant across dense/SPLADE/`ts_rank_cd`; avoids circular `MaxP` coattail bias | Global chunks without keyword matches do not inherit missing sibling chunks (`MaxP` & 2-step kept for planned RAG eval) | Decided |
| [ADR-005](./005-technology-stack.md) | **Tech Stack & GTX 1650 Budget**: Python 3.12, FastAPI, PostgreSQL 16 + `pgvector`, `bge-large`, `SPLADE`, `bge-reranker-v2-m3` (`BF16`, `bs=4`) | Dedicated Qdrant/Milvus + Postgres; `FP16`; CPU-only inference | Single ACID+vector DB; co-resident `BF16` avoids `~4.1x` slower `FP16` (`16.43 s`) and `22.96 s` CPU (`4.00 s` rerank, `~1,169 MiB` free) | Requires CUDA PyTorch (`cu130`) wheel prior to install on Windows; ~4 s rerank latency per query | Decided |
| [ADR-006](./006-framework-structure.md) | **Clean/Hexagonal Architecture & Topology**: Pure `domain/` + 7 ports, thin `stdio` MCP → single FastAPI daemon | Monolithic globals; ML weights hosted inside MCP child processes | Zero dual-process 4 GB VRAM crashes; instant MCP startup; sub-second unit tests without DB/GPU | FastAPI daemon must run before MCP calls succeed; thin DTO mapping overhead | Decided |
| [ADR-007](./007-ann-hnsw-evaluation.md) | **ANN (HNSW) Recall & Tuning**: Defer DDL `<5k–10k` rows; ready `(m=16, ef_construction=64)`; runtime `HNSW_EF_SEARCH=80`, `relaxed_order`, single-key CTEs | Unconditional Day-1 HNSW; `pgvector` defaults (`ef_search=40`, `iterative_scan=off`) | Exact `Seq Scan` stays ~2× faster at `1,750` chunks (`~7.4 ms` vs `~14 ms`); fixes sparse `K=60` loss and `5%`-tenant starvation (`99.9%`/`100%`) | `HNSW_EF_SEARCH=80` + `relaxed_order` scan extra tuples on small filtered slices rather than stopping at global `ef_search` | Decided |

---

## ADR Format Convention
Every ADR in this folder follows:
- **Context** — The engineering constraint or problem.
- **Options Considered** — Concrete alternatives evaluated.
- **Decision** — What we chose and exact configuration/contracts.
- **Trade-offs** — Explicit gains (`✅`) and costs (`❌`).
- **What We Learned** — Key mental models and empirical insights.

For planned RAG retrieval ablations (`1-step` vs `2-step`, `MaxP` vs metadata Level-1, RRF vs normalized weighted linear sums), see [`docs/rag-evaluation-pipeline.md`](../rag-evaluation-pipeline.md).
