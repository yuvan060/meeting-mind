# ADR-004: Hierarchical Retrieval with Soft Meeting-Level Boost & 4-Way RRF

**Status**: Decided (Updated 2026-12-19)  
**Date**: 2026-11-21 (Revised 2026-12-19)

## Context
We need to decide how to structure hybrid retrieval across two levels (`meetings` and `chunks`) and how to combine incompatible score scales (Cosine similarity in `[0, 1]`, unbounded SPLADE inner product, and PostgreSQL `ts_rank_cd`).

## Options Considered
1. **Flat chunk search** — search all chunks globally, no meeting-level awareness
2. **Strict two-stage (Title-only Step 1 → Filtered Chunks Step 2)** — find meetings by title/desc first, then search chunks only within matched meetings
3. **Two-step funnel with global chunk safety net (Global Chunks + Meetings Step 1 → Hard-filter Top-K Meetings → Filtered Chunks Step 2)** — rescues side-topics in Step 1 via `MaxP`, then runs isolated RRF inside Top-K meetings
4. **One-step parallel search + Soft Meeting Boost via 4-way RRF (Selected)** — retrieve meetings and global chunks in parallel, compute `MaxP` / meeting ranks, combine `Dense + Sparse + Keyword + Parent Meeting` via Reciprocal Rank Fusion (RRF), and pass Top-K to the Cross-Encoder

## Decision
**Option 4: One-Step Parallel Search + Soft Meeting Boost via 4-Way Reciprocal Rank Fusion (RRF), with Cross-Encoder Reranking.**

At query time:
1. Embed the user query **once** (1024-d Dense `bge-large` + 30522-d Sparse `SPLADE`).
2. Run two retrieval levels in parallel:
   - **Level 1 (`meetings`)**: Retrieve ranked meetings (`Dense + Sparse + Keyword tsvector`), optionally strengthened by `MaxP` (the single highest-scoring chunk per meeting — avoiding length bias from `SumP`).
   - **Level 2 (`chunks`)**: Retrieve separate ranked lists globally for **Dense**, **Sparse (SPLADE)**, and **Keyword (`tsvector`/`ts_rank_cd`)**.
3. **4-Way RRF Score Fusion**: Combine each chunk's `dense_rank`, `sparse_rank`, `keyword_rank`, and inherited `parent_meeting_rank` using RRF (`weight / (60 + rank)`), keeping `meeting_weight` smaller than chunk weights to prevent irrelevant chunks from riding a meeting's coattails.
4. **Cross-Encoder Reranking**: Pass Top-`candidate_k` chunks to `BAAI/bge-reranker-v2-m3` for final joint attention scoring and return Top-`top_k` (with optional `max_chunks_per_meeting` diversity cap).

## Why 4-Way RRF Instead of Raw Score Addition?
Cosine similarity (`[0, 1]`), SPLADE inner product (`0` to `25+`), and `ts_rank_cd` (`0` to `~1`) live on totally different numerical scales. Adding raw weighted scores lets SPLADE dominate dense similarity. RRF operates purely on rank positions (`#1, #2, #3...`), making fusion scale-invariant.

## Why Include Keyword Search (`tsvector`) Alongside SPLADE?
While SPLADE acts as neural keyword search with synonym expansion, its fixed 30,522 WordPiece vocabulary splits rare ticket IDs, acronyms, and exact names (e.g. `PROJ-4821`). PostgreSQL `tsvector` + GIN index covers exact stemmed tokens reliably.

## Why One-Step Soft Boost Over Hard Two-Step Filtering?
Hard-filtering to Top-K meetings permanently drops a strong chunk if its parent meeting landed at rank #4 (recall ceiling). Soft boosting elevates chunks from matching meetings without locking out strong chunks from other meetings. *(Note: Benchmarking One-Step Soft Boost vs. Two-Step Hard Filter empirically on a 20–50 query evaluation set is tracked in our evaluation TODO.)*

## Trade-offs
- ✅ Zero hard-cutoff recall loss — strong chunks in lower-ranked meetings still reach the Cross-Encoder
- ✅ Scale-invariant fusion (RRF handles Dense + SPLADE + `ts_rank_cd` cleanly)
- ✅ `MaxP` avoids rewarding long, noisy meetings over focused short meetings
- ✅ Single query embedding pass reused across both tables
- ❌ Doesn't automatically pull in supporting chunks (like keyword-less Action Items) that missed global Top-N (unlike 2-step filtered search)
- ❌ Postgres must return separate per-signal ranks (via SQL CTEs) rather than a single pre-mixed SQL score

## What We Learned
- Score fusion must account for incompatible retriever scales before candidates reach the Cross-Encoder.
- Always compare hard filtering (precision/slot concentration) against soft boosting (recall safety net) empirically on a representative evaluation set.
