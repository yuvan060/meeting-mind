# Meeting Mind

A Meeting Intelligence Platform that stores meeting summaries/transcripts and exposes them via MCP tools for LLM agents, with hybrid embedding storage and cross-encoder re-ranking.

## Architecture (3 Layers)

### 1. Ingestion Layer
- Accepts meeting summaries/transcripts from Google Meet, Zoom, Microsoft Teams
- Ingestion method: TBD (first architectural decision)

### 2. Storage & Embedding Layer
- Hybrid embedding storage (dense + sparse vectors)
- Technology choices: TBD

### 3. Retrieval & Serving Layer
- Hybrid retrieval (dense + sparse)
- Re-ranking with cross-encoder
- Exposed as MCP tools for LLM agents

## Project Purpose
This is a **learning project** — every technology choice, architecture decision, and trade-off is documented with the *why* behind it.

## Status
🚧 Architecture design phase
