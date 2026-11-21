# ADR-004: Hierarchical Retrieval with Meeting-Level Boosting

**Status**: Decided  
**Date**: 2026-11-21

## Context
We need to decide how to structure the search — flat global search over all chunks, or hierarchical search with meeting-level metadata.

## Options Considered
1. **Flat chunk search** — search all chunks globally, no meeting-level awareness
2. **Strict two-stage (Approach A)** — find meetings first, then search chunks ONLY within matched meetings
3. **Parallel search + boost (Approach B)** — search meetings AND chunks in parallel, boost chunk scores from matched meetings, then re-rank
4. **Hierarchical with fallback (Approach C)** — two-stage with fallback to global if confidence is low

## Decision
**Approach B: Parallel search with meeting-level boosting.**

Both meetings and chunks have their own embeddings (dense + sparse + full-text). At query time:
1. Search meeting embeddings → get matched meeting IDs with scores
2. Search chunk embeddings globally → get top N chunks
3. Chunks from matched meetings get a score boost (second ranking signal)
4. Top K candidates go to cross-encoder for final re-ranking

## Why Not Flat Chunk Search?
Chunks lose the context of which meeting they belong to. A chunk about OAuth from a training meeting might outrank the actual OAuth decision from a sprint planning meeting — because the training chunk has stronger keyword overlap even though it's the wrong meeting.

## Why Not Strict Two-Stage?
Hard filtering by meeting can miss relevant chunks from meetings whose title/description doesn't match the query (off-topic discussions).

## Why Parallel + Boost?
- Two independent signals (chunk relevance + meeting relevance) cover each other's blind spots
- Meeting match helps get the right chunks into the top-K candidate pool for the cross-encoder
- Same principle as hybrid search (dense + sparse) applied at a structural level

## Trade-offs
- ✅ Better ranking quality — two signals are better than one
- ✅ Doesn't miss off-topic mentions (global chunk search is the safety net)
- ✅ Cross-encoder gets better candidates to re-rank
- ❌ Extra search query on meetings table (negligible cost for small tables)
- ❌ Score fusion logic adds complexity (but great for learning)
- ❌ Need embeddings at both meeting and chunk level (more storage, more ingestion work)

## What We Learned
Adding more computation isn't always about speed — it's about ranking quality. The meeting-level search is a second opinion that helps the right chunks float to the top. The cross-encoder (the smartest component) only sees top K candidates, so getting the right chunks into that top K is critical.
