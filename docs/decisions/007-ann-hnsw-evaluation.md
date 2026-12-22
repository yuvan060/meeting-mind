# ADR-007: ANN (HNSW) Recall Benchmark & Parameter Tuning (`pgvector 0.8.6`)

**Status**: Decided (2026-12-22)  
**Date**: 2026-12-22  

## Context
In [ADR-004](./004-hierarchical-retrieval.md) and [ADR-005](./005-technology-stack.md), we deferred adding PostgreSQL HNSW vector indexes (`vector_cosine_ops` and `sparsevec_ip_ops`) until we empirically measured ANN Recall@K, index size, query latency, planner selection, and filtered multi-tenant scan behavior against Exact Whole Scan ground truth.

## Experiment Setup ([`eval/ann/`](../../eval/ann/runner.py))
- **Isolated Schema**: Dedicated `ann_eval.chunks` table leaving production `meetings` and `chunks` untouched.
- **Corpus**: `250` synthetic multi-section Markdown meetings across `20` topics, `3` platforms (`zoom`, `gmeet`, `teams`), and `4` intentionally skewed tenants (`5%`, `15%`, `30%`, `50%`), split by `CompositeMeetingChunker` into **`1,750` real chunks** plus **`50` queries**.
- **Real GPU Vectors**: Embedded with `BAAI/bge-large-en-v1.5` (`1024-d` dense) and `naver/splade-cocondenser-ensembledistil` (`30,522-d` sparse) in `BF16` on the GTX 1650.
- **Sweep Matrix**: `(m, ef_construction) ∈ {(8,32), (16,64), (24,100), (32,128)}` × `hnsw.ef_search ∈ {10, 20, 40, 80, 120, 200}` × `K ∈ {5, 10, 20, 60}`, plus filtered `hnsw.iterative_scan ∈ {off, relaxed_order, strict_order}`. Full raw tables sit in [`docs/benchmarks/ann-recall-report.md`](../benchmarks/ann-recall-report.md).

## Empirical Findings

### 1. Whole Scan Beats Forced HNSW at Small Scale (~1,750 Chunks)
- **Exact Scan (`Seq Scan`)**: `~6.79–7.98 ms` p50 (dense) and `~2.26–3.67 ms` p50 (sparse), always **`1.0000` recall**.
- **Forced HNSW (`Index Scan`)**: `~13.42–15.15 ms` p50 (dense) — ~2× slower than scanning sequentially at 1,750 rows because random graph traversal overhead outweighs sequential RAM vector math.
- **Natural Planner Audit**: Without `enable_seqscan = off`, PostgreSQL 16 selected `Seq Scan` on all 8 builds.

### 2. Sparse Connectivity & The `ef_search < K` Trap
- **Dense (`m=8`)**: Reached `0.9960` Recall@5 (`ef_search=10`) and `1.0000` at all `m >= 16` or `ef_search >= 20`.
- **Sparse (`m=8, ef_construction=32`)** at our production `K = 60` (`branch_limit`):
  - `ef_search = 10`: **`0.1593` Recall@60**
  - `ef_search = 20`: **`0.3137` Recall@60**
  - `ef_search = 40` *(pgvector default)*: **`0.6337` Recall@60**
  - `ef_search = 80`: **`0.9503` Recall@60** → `200`: **`1.0000`**
- **Fix via Build Params**: Upgrading to **`m = 16, ef_construction = 64`** hit **`1.0000` Recall** across all tested `ef_search` values, using only **`2.58 MB`** (`1.65s` build) vs Dense's **`13.68 MB`** (`0.42s` build).

### 3. Filtered Multi-Tenant Collapse (`iterative_scan = off` vs `relaxed_order`)
On `(m=16, ef_construction=64, ef_search=40, K=20)` with selective `WHERE` filters:
- **`tenant_5pct` (~5% selectivity)**:
  - `off`: Dense **`0.1040`** (`50/50` starved), Sparse **`0.0930`** (`50/50` starved)
  - `relaxed_order`: Dense **`0.9990`** (`0/50` starved), Sparse **`1.0000`** (`0/50` starved)
  - `strict_order`: Dense `0.9660`, Sparse `0.9810`
- **`tenant_15pct` (~15% selectivity)**: `off` = `0.2580`/`0.2810` (`50/50` starved) → `relaxed_order` = **`0.9880`/`0.9870`** (`0/50` starved).
- **`platform_teams` (~33% selectivity)**: `off` = `0.6170`/`0.6860` (`47/50` / `45/50` starved) → `relaxed_order` = **`0.9730`/`0.9820`** (`0/50` starved).

### 4. Critical SQL Bug Discovered: Multi-Column `ORDER BY` Disables HNSW
`EXPLAIN (ANALYZE, FORMAT JSON)` revealed that adding deterministic tie-breaking directly inside the sorted limit query (`ORDER BY dense_vec <=> q ASC, chunk_id ASC LIMIT 60`) forces PostgreSQL onto `Seq Scan -> Sort` even with `enable_seqscan = off`, because HNSW indexes only satisfy single-key ordering on the vector operator.

## Decisions & Adjusted Production Numbers
1. **Keep HNSW indexes deferred in `schema.sql` below ~5k–10k chunks** (exact `Seq Scan` is faster today), documenting the optimal **`(m = 16, ef_construction = 64)`** index DDL ready to uncomment when scaling.
2. **Raise `HNSW_EF_SEARCH` to `80`** (and dynamically enforce `max(HNSW_EF_SEARCH, branch_limit)` per search transaction in [`PostgresMeetingRepository`](../../src/meeting_mind/infrastructure/persistence/postgres/repository.py)) so `ef_search` never falls below `branch_limit = 60` (`pgvector` default `40` loses recall).
3. **Set `HNSW_ITERATIVE_SCAN = "relaxed_order"`** per search transaction (`SET LOCAL`) so filtered `user_id` / `platform` / `tags` / `participants` queries never suffer post-filter recall starvation.
4. **Enforce single-key inner CTEs (`dense_raw` / `sparse_raw`)** for vector `ORDER BY ... LIMIT` with tie-breaking (`ORDER BY dist ASC, id ASC`) in outer `ROW_NUMBER()`, verified via `EXPLAIN` to execute `Limit -> Index Scan (HNSW) -> Incremental Sort`.
