# Meeting Mind — Project Rules & Context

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
- MCP tools as the serving interface for LLM agents
- Hybrid embeddings (dense + sparse) for storage
- Cross-encoder for re-ranking retrieved results
- **Ingestion**: REST API + MCP tool (ADR-001)
- **Chunking**: Section-aware (structured) + recursive split (unknown) + contextual enrichment via LLM (ADR-002)
- **Multi-tenancy**: Phased — single-user now, schema includes user_id from day one (ADR-003)
- **Retrieval**: Hierarchical — parallel search on meetings + chunks, meeting-level boosting, cross-encoder re-rank (ADR-004)
- **Input types**: Structured summaries only for now; raw transcripts are TODO
- **Access control**: Owner-only for Phase 1

## Key Technical Directions (Pending)
- Choice of embedding models (dense + sparse)
- Vector database / storage backend
- Programming language and framework
- Cross-encoder model selection
- Meeting data schema finalization
- Metadata DB choice (SQLite vs PostgreSQL)

## Meeting Platforms Targeted
- Google Meet
- Zoom
- Microsoft Teams
