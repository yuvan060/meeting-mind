# ADR-002: Chunking Strategy

**Status**: Decided  
**Date**: 2026-11-13

## Context
Meeting summaries need to be chunked before embedding. The chunking strategy directly impacts retrieval quality. We need to handle both structured (AI-generated summaries with headings) and unstructured/unknown format inputs.

## Options Considered
1. **Fixed-size window** — split every N tokens/characters
2. **Section-aware** — split at heading boundaries (##, ###)
3. **Recursive splitting** — progressively try larger boundaries first (\n\n → \n → . → space)
4. **Semantic chunking** — use embedding similarity to detect topic boundaries

## Decision
- **Structured summaries** → Section-aware chunking (split at heading boundaries, keep metadata)
- **Unknown/unstructured formats** → Recursive splitting (respects natural text boundaries)
- **Both types** → Contextual enrichment via LLM before embedding

### Why recursive splitting over fixed windows?
Recursive splitting tries the largest semantic boundary first (paragraphs, then lines, then sentences) and only falls back to smaller boundaries if a chunk exceeds the max size. This means sections that fit within the size limit stay intact, while oversized sections degrade gracefully along natural boundaries — not at arbitrary character positions.

### Why contextual chunking?
Each chunk gets an LLM-generated contextual prefix (e.g., "This chunk is from a sprint planning meeting on Nov 13, discussing the OAuth2 authentication flow"). This prefix is prepended before embedding, so the vector captures the full context. This is a one-time cost at ingestion and compounds with cross-encoder re-ranking at query time.

## Trade-offs
- ✅ Section-aware preserves document structure for well-formatted input
- ✅ Recursive splitting handles any format without breaking mid-thought
- ✅ Contextual chunking dramatically improves retrieval quality
- ❌ Contextual chunking adds LLM cost at ingestion (one-time per meeting)
- ❌ Two chunking paths = more code to maintain

## What We Learned
- Chunking quality is the foundation of retrieval quality — garbage chunks → garbage retrieval
- Contextual enrichment at ingestion time (slightly more latency) yields better re-ranking downstream because the cross-encoder has richer signal to compare query vs. chunk
- Raw transcript support is deferred (TODO) — will need LLM-based topic segmentation before chunking
