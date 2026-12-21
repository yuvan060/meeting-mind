# ADR-006: Clean/Hexagonal Architecture, Process Topology & Project Structure

**Status**: Decided (Updated 2026-12-21)  
**Date**: 2026-11-21 (Revised 2026-12-21)

## Context
The initial prototype coupled FastAPI routes, MCP server handlers, SQL queries, and ML models together via global singletons—violating SOLID principles and creating GPU VRAM collision risk if FastAPI and `stdio` MCP ran simultaneously.

## Decision

### 1. Software Architecture: Ports & Adapters (Hexagonal) + SOLID
- **`domain/`**: Pure Python `@dataclass` entities, value objects (`SparseVector`), domain exceptions, and focused `ABC` ports (`ChunkingStrategy`, `ContextEnricher`, `DenseEmbedder`, `SparseEmbedder`, `Reranker`, `ScoreFusionStrategy`, `MeetingRepository`). Zero framework/DB/ML imports.
- **`application/`**: Use Cases (`IngestMeetingUseCase`, `SearchMeetingsUseCase`, `ManageMeetingsUseCase`) and `ScoreFusionStrategy` implementations (`FourWayRRFFusion`, etc.) wired solely via constructor Dependency Injection.
- **`infrastructure/`**: Concrete adapters for chunking (Composite: Section-aware + Recursive + WordPiece token budgeting), Gemini batched enrichment + metadata fallback, local ML inference (with single-flight GPU safety), and PostgreSQL + `pgvector` (`psycopg[binary,pool]` + `pgvector`).
- **`presentation/`**: Driving adapters (`FastAPI` REST server, thin `stdio` MCP client, CLI).
- **`container.py`**: Single Composition Root wiring concrete adapters into use cases.

### 2. Process Topology (Single ML Host Daemon)
```text
LLM Agent (Claude / Cursor)
   │  (stdio JSON-RPC)
   ▼
Thin MCP Client (httpx) ──HTTP──► FastAPI REST Server (127.0.0.1:8000) ──► PostgreSQL 16 (pgvector)
                                         ▲             │
Direct Clients / UI / Webhooks ──────────┘             ▼
                                             Local ML Models (Single GPU/CPU Process)
                                             Google Gemini API (Batched Ingestion)
```
- **FastAPI** is the single long-lived process hosting the DB connection pool and local ML models.
- **MCP (`stdio`)** is a lightweight `httpx` wrapper calling FastAPI's HTTP endpoints—preventing dual-process 4 GB VRAM collisions and slow MCP cold-starts.

### 3. Project Structure
```text
meeting-mind/
├── GEMINI.md                     # Persistent project rules & context
├── README.md                     # HLD, dimensions, fusion math, roadmap
├── pyproject.toml                # Package config & CLI/MCP entrypoints
├── .env.example                  # Config template
├── docs/decisions/               # Architecture Decision Records
├── src/meeting_mind/
│   ├── __init__.py
│   ├── container.py              # Composition Root (DI)
│   ├── domain/
│   │   ├── entities.py           # Pure entities & SparseVector value object
│   │   ├── exceptions.py         # Domain exceptions
│   │   └── ports/                # Focused ABC interfaces
│   ├── application/
│   │   ├── dto.py                # Use-case input/output DTOs
│   │   ├── services/             # ScoreFusionStrategy implementations
│   │   └── use_cases/            # Ingest, Search, Get/List/Delete
│   ├── infrastructure/
│   │   ├── config.py             # Pydantic settings
│   │   ├── chunking/             # Section-aware + Recursive + WordPiece TokenCounter
│   │   ├── enrichment/           # Batched Gemini + Deterministic Metadata Fallback
│   │   ├── ml/                   # Dense, Sparse, Reranker adapters
│   │   └── persistence/postgres/ # Pool, schema.sql, PostgresMeetingRepository
│   └── presentation/
│       ├── api/                  # FastAPI app, Pydantic schemas, routes, error handlers
│       ├── mcp/                  # Thin httpx stdio MCP server
│       └── cli.py                # CLI runner (`init-db`, `serve`, `mcp`)
└── tests/                        # Unit tests (mocked ports) & integration tests
```

## Trade-offs
- ✅ Strict SOLID adherence: every component is unit-testable in milliseconds without DB or GPU
- ✅ FastAPI + thin MCP prevents CUDA OOM across multiple client processes and keeps MCP startup instant
- ✅ Raw SQL via `psycopg` + `pgvector` gives complete visibility into CTEs, ranks, and HNSW behavior for learning
- ❌ FastAPI server must be running before MCP tool calls succeed (MCP returns a clear startup error if unreachable)
- ❌ Slightly more boilerplate (`domain/` ↔ `presentation/` mapping) than monolithic scripts
