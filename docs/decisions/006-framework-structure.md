# ADR-006: Framework & Project Structure

**Status**: Decided  
**Date**: 2026-11-21

## Context
Define the Python project structure, framework choices, and how the components connect.

## Decision

### Framework Stack
- **FastAPI** — REST API server (ingestion endpoints, search endpoints, auth)
- **MCP Python SDK** — stdio MCP server (wraps REST API for LLM agents)
- **sentence-transformers / FlagEmbedding** — embedding model inference
- **psycopg / asyncpg** — PostgreSQL async driver
- **SQLAlchemy** — ORM for relational data (optional, may use raw SQL)
- **Pydantic** — data validation (built into FastAPI)
- **PyJWT** — JWT token creation and validation (Phase 2)

### Project Structure
```
meeting-mind/
├── GEMINI.md                     # Project rules (persistent context)
├── README.md
├── pyproject.toml                # Python project config
├── .env.example                  # Required env vars template
├── docs/
│   └── decisions/                # Architecture Decision Records
├── src/
│   └── meeting_mind/
│       ├── __init__.py
│       ├── config.py             # Configuration loading
│       ├── models/               # Pydantic schemas
│       │   ├── meeting.py        # Meeting, Chunk schemas
│       │   └── search.py         # Search request/response schemas
│       ├── db/
│       │   ├── connection.py     # PostgreSQL connection
│       │   ├── migrations/       # Schema migrations
│       │   └── repositories/     # Data access layer
│       │       ├── meeting.py
│       │       └── chunk.py
│       ├── ingestion/
│       │   ├── parser.py         # Input parsing (structured summaries)
│       │   ├── chunker.py        # Section-aware + recursive splitting
│       │   └── enricher.py       # LLM contextual enrichment (Gemini)
│       ├── embedding/
│       │   ├── dense.py          # bge-large wrapper
│       │   └── sparse.py         # SPLADE wrapper
│       ├── retrieval/
│       │   ├── searcher.py       # Hybrid search (dense + sparse + keyword)
│       │   ├── fusion.py         # Score fusion + meeting-level boosting
│       │   └── reranker.py       # Cross-encoder re-ranking
│       ├── api/
│       │   ├── app.py            # FastAPI application
│       │   ├── routes/
│       │   │   ├── meetings.py   # Ingestion endpoints
│       │   │   └── search.py     # Search endpoints
│       │   └── middleware/
│       │       └── auth.py       # JWT auth (Phase 2)
│       └── mcp/
│           └── server.py         # MCP stdio server
├── tests/
│   ├── test_chunker.py
│   ├── test_embedding.py
│   ├── test_retrieval.py
│   └── test_api.py
└── scripts/
    └── setup.py                  # CLI setup (config + DB init)
```

## Component Communication
```
MCP Server (stdio) ──→ REST API (FastAPI) ──→ PostgreSQL
                                             ↕
                              Embedding Models (local)
                              Gemini API (remote, ingestion only)
```

## Trade-offs
- ✅ Clear separation of concerns — each module has one job
- ✅ FastAPI handles async well for concurrent searches
- ✅ MCP server wraps API — no duplicate logic
- ❌ More files/directories than a minimal project
- ❌ SQLAlchemy adds abstraction (may switch to raw SQL for learning)
