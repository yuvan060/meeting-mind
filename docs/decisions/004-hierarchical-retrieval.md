# ADR-004: Hierarchical Retrieval with Soft Meeting-Level Boost & 4-Way RRF

**Status**: Decided (Updated 2026-12-21)  
**Date**: 2026-11-21 (Revised 2026-12-21)

## Context
We need to structure hybrid retrieval across two levels (`meetings` and `chunks`), combine incompatible score scales (Cosine similarity `[0, 1]`, unbounded SPLADE inner product, and PostgreSQL `ts_rank_cd`), handle natural-language keyword queries cleanly, and preserve idempotent meeting lifecycles.

## Options Considered
1. **Flat chunk search** — search all chunks globally, no meeting-level awareness
2. **Strict two-stage** — find meetings by title/desc first, then search chunks only within matched meetings
3. **Two-step funnel with global chunk safety net** — global chunks + meetings Step 1 → hard-filter Top-K meetings → filtered chunks Step 2
4. **One-step parallel search + Soft Meeting Boost via 4-way RRF (Selected)** — retrieve Level-1 meetings (metadata only) and Level-2 global chunks in parallel, combine 4 rank signals via RRF, and re-rank Top-K with a Cross-Encoder

## Decision
**Option 4: One-Step Parallel Search + Soft Meeting Boost via 4-Way Reciprocal Rank Fusion (RRF), with Cross-Encoder Reranking.**

At query time:
1. Embed the user query **once** (1024-d Dense + 30522-d Sparse SPLADE).
2. Run two retrieval levels in parallel:
   - **Level 1 (`meetings`)**: Rank meetings using **only meeting metadata (`title + description + tags + participants`) via 3-way RRF** (`dense`, `sparse`, `tsvector`). *(Note: `MaxP` chunk-to-meeting aggregation is deferred to our beta evaluation experiments so Level-1 remains an independent signal without circular self-boosting or coattail amplification of unrelated chunks.)*
   - **Level 2 (`chunks`)**: Retrieve separate ranked lists globally for **Dense**, **Sparse (SPLADE)**, and **Keyword (`tsvector`/`ts_rank_cd`)**.
     - Use **`OR`-joined stemmed query terms** (`tsquery`) so natural-language queries don't return zero hits when one non-essential word is absent.
     - Build chunk `tsvector` strictly on `section_title + content` (excluding `context_prefix` so meeting-title keywords don't match every chunk in a meeting).
3. **4-Way RRF Score Fusion**: Combine each chunk's `dense_rank`, `sparse_rank`, `keyword_rank`, and inherited `parent_meeting_rank` using RRF (`weight / (60 + rank)`).
4. **Cross-Encoder Reranking**: Pass Top-`candidate_k` chunks to the Cross-Encoder for final joint-attention scoring and return Top-`top_k` (with optional `max_chunks_per_meeting` diversity cap).

## Lifecycle & Deduplication Support
- Store `raw_content` and a per-user `content_hash` (SHA-256) on `meetings` for idempotent re-ingestion (avoiding duplicate meetings/chunks on retries) and future model re-indexing.
- Support `get_meeting`, `list_meetings`, and `delete_meeting` (`ON DELETE CASCADE`) alongside search.

## Trade-offs
- ✅ Zero hard-cutoff recall loss — strong chunks in lower-ranked meetings still reach the Cross-Encoder
- ✅ Level-1 remains an independent second opinion (no circular `MaxP` double-counting in baseline)
- ✅ Scale-invariant 4-way RRF handles Dense + SPLADE + `ts_rank_cd` cleanly
- ✅ `OR`-based `tsvector` on `section_title + content` captures exact ticket IDs/names without `AND` zero-match collapse
- ❌ Doesn't automatically pull in supporting chunks (like keyword-less Action Items) that missed global Top-N (to be benchmarked against 2-Step Hard Filter in beta evaluation)

## Evaluation & Beta Experiments
- **HNSW ANN Recall vs. Exact Scan (Completed — [ADR-007](./007-ann-hnsw-evaluation.md), [`ann-recall-report.md`](../benchmarks/ann-recall-report.md))**: Measured across `1,750` GTX 1650 `BF16` chunks × `50` queries; proved Exact Scan wins below ~5k–10k chunks, tuned `(m=16, ef_construction=64)`, raised `HNSW_EF_SEARCH=80` (`>= branch_limit=60`), enabled `HNSW_ITERATIVE_SCAN=relaxed_order`, and fixed multi-column `ORDER BY` HNSW bypass via inner `dense_raw` / `sparse_raw` CTEs.
- **RAG Retrieval Ablation Blueprint (Documented — [`rag-evaluation-pipeline.md`](../rag-evaluation-pipeline.md))**: Ready to benchmark on a 30–50 query golden set across:
  - **1-Step Soft Boost** vs. **2-Step Hard Filter**
  - **Metadata-only Level-1** vs. **`MaxP`** vs. **`SumP`**
  - **4-Way RRF** vs. **Normalized Weighted Sum** vs. **Multiplicative Boost**
  - **With vs. Without `tsvector`** alongside SPLADE
