# Architecture Decision Records

This directory tracks every architectural decision made in the project.

Each ADR follows this format:
- **Context**: What problem are we solving?
- **Options**: What did we consider?
- **Decision**: What did we choose?
- **Trade-offs**: What do we gain and lose?
- **Learning**: What did we understand from this?

## Index
| ADR | Title | Status |
|-----|-------|--------|
| [001](./001-ingestion-method.md) | Ingestion Method (REST API + MCP Tool) | Decided |
| [002](./002-chunking-strategy.md) | Chunking Strategy (Section-aware + Recursive + Contextual) | Decided |
| [003](./003-multi-tenancy.md) | Multi-Tenancy Strategy (Phased) | Decided |
| [004](./004-hierarchical-retrieval.md) | Hierarchical Retrieval with Meeting-Level Boosting | Decided |
| [005](./005-technology-stack.md) | Technology Stack (Python, FastAPI, pgvector, BGE, SPLADE) | Decided |
| [006](./006-framework-structure.md) | Framework & Project Structure | Decided |
| [007](./007-ann-hnsw-evaluation.md) | ANN (HNSW) Recall Benchmark & Parameter Tuning | Decided |
