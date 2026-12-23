# ADR-002: Chunking & Contextual Enrichment Strategy

**Status**: Decided (Updated 2026-12-21)  
**Date**: 2026-11-13 (Revised 2026-12-21)

## Context
Meeting summaries need to be chunked before embedding. Both `BAAI/bge-large-en-v1.5` and `SPLADE` silently truncate inputs beyond **512 WordPiece tokens**. Furthermore, chunking blindly without global framing loses context, while calling an LLM sequentially per chunk adds latency and rate-limit risk.

## Options Considered
1. **Fixed-size window** — split every N tokens/characters
2. **Section-aware** — split at heading boundaries (`##`, `###`)
3. **Recursive splitting** — progressively try larger boundaries first (`\n\n` → `\n` → `.` → space)
4. **Semantic chunking** — use embedding similarity to detect topic boundaries

## Decision
- **Structured summaries** → Section-aware chunking (split at heading boundaries, keep section metadata)
- **Unknown/unstructured or oversized sections** → Recursive splitting (respects natural text boundaries)
- **Token Budgeting (WordPiece-Aware)**: Enforce chunk sizes using the actual BERT WordPiece tokenizer (`max_chunk_tokens ≈ 380`), reserving headroom (`max_prefix_tokens ≈ 100`) so `context_prefix + content` stays strictly `<= 512` tokens.
- **Batched Contextual Enrichment**:
  - Send chunks of a meeting to **Google Gemini** in batched structured JSON calls (`batch_size = 15` chunks per call, rather than 1 sequential call per chunk).
  - Include an `ENABLE_CLOUD_ENRICHMENT` toggle (`true`/`false`) for privacy-sensitive meetings.
  - Fall back automatically per-chunk to a deterministic metadata template (`Title | Section | Date | Participants`) when Gemini is disabled, missing a key, or rate-limited.

## Trade-offs
- ✅ Section-aware preserves document structure for well-formatted input
- ✅ Recursive splitting handles any format without breaking mid-thought
- ✅ Explicit 512-token budget eliminates silent tail truncation in `bge-large` and `SPLADE`
- ✅ Batched Gemini calls (`batch_size = 15`) slash ingestion latency and `429` rate-limit risk vs `N` sequential per-chunk calls
- ✅ `ENABLE_CLOUD_ENRICHMENT=false` lets users keep confidential meetings 100% local
- ❌ Requires loading/sharing the BERT WordPiece tokenizer inside chunking

## What We Learned
- Character heuristics (`~1,500 chars`) break on URLs, ticket IDs, and code snippets; always budget tokens with the target model's tokenizer when a hard `512`-token ceiling exists.
- Contextual framing compounds with cross-encoder re-ranking at query time, while keeping a deterministic fallback guarantees ingestion resilience.
- Raw speaker-turn transcript segmentation remains deferred (TODO).
