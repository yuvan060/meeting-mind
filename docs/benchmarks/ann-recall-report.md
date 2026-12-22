# ANN Recall vs. Exact Scan Benchmark Report (`pgvector` HNSW)

- **Corpus Size**: `1750` real chunks (`CompositeMeetingChunker` + GTX 1650 `BF16` embeddings)
- **Query Set**: `50` queries (`bge-large-en-v1.5` 1024-d dense + `SPLADE` 30,522-d sparse)
- **PostgreSQL Extension**: `pgvector v0.8.6` (isolated schema `ann_eval`)

---

## 1. Index Build Cost & Footprint (`(m, ef_construction)`)

| Modality | `m` | `ef_construction` | Build Time (s) | Index Size (MB) |
|---|---:|---:|---:|---:|
| dense | 8 | 32 | 0.211 | 13.68 |
| dense | 16 | 64 | 0.416 | 13.68 |
| dense | 24 | 100 | 0.760 | 13.68 |
| dense | 32 | 128 | 1.311 | 13.68 |
| sparse | 8 | 32 | 0.720 | 2.38 |
| sparse | 16 | 64 | 1.625 | 2.59 |
| sparse | 24 | 100 | 2.615 | 2.77 |
| sparse | 32 | 128 | 3.604 | 2.94 |

---

## 2. Unfiltered HNSW Parameter Sweep (Forced HNSW Index vs Exact Seq Scan)

| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Min Recall@K | Exact p50 (ms) | HNSW p50 (ms) | Plan Node |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dense | 8 | 32 | 10 | 5 | 0.9360 | 0.0000 | 7.40 | 13.84 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 10 | 1.0000 | 1.0000 | 7.21 | 14.43 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 20 | 1.0000 | 1.0000 | 7.14 | 14.72 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 60 | 1.0000 | 1.0000 | 7.46 | 14.13 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 5 | 1.0000 | 1.0000 | 7.40 | 14.55 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 10 | 1.0000 | 1.0000 | 7.21 | 14.40 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 20 | 1.0000 | 1.0000 | 7.14 | 14.07 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 60 | 1.0000 | 1.0000 | 7.46 | 13.81 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 5 | 1.0000 | 1.0000 | 7.40 | 13.91 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 10 | 1.0000 | 1.0000 | 7.21 | 14.18 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 20 | 1.0000 | 1.0000 | 7.14 | 14.02 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 60 | 1.0000 | 1.0000 | 7.46 | 14.06 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 5 | 1.0000 | 1.0000 | 7.40 | 14.08 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 10 | 1.0000 | 1.0000 | 7.21 | 14.02 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 20 | 1.0000 | 1.0000 | 7.14 | 14.16 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 60 | 1.0000 | 1.0000 | 7.46 | 13.97 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 5 | 1.0000 | 1.0000 | 7.40 | 14.91 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 10 | 1.0000 | 1.0000 | 7.21 | 14.37 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 20 | 1.0000 | 1.0000 | 7.14 | 14.09 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 60 | 1.0000 | 1.0000 | 7.46 | 14.11 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 5 | 1.0000 | 1.0000 | 7.40 | 14.16 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 10 | 1.0000 | 1.0000 | 7.21 | 14.17 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 20 | 1.0000 | 1.0000 | 7.14 | 14.04 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 60 | 1.0000 | 1.0000 | 7.46 | 14.13 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 5 | 1.0000 | 1.0000 | 7.40 | 14.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 10 | 1.0000 | 1.0000 | 7.21 | 13.65 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 20 | 1.0000 | 1.0000 | 7.14 | 13.87 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 60 | 1.0000 | 1.0000 | 7.46 | 13.97 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 5 | 1.0000 | 1.0000 | 7.40 | 14.07 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 10 | 1.0000 | 1.0000 | 7.21 | 14.09 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 20 | 1.0000 | 1.0000 | 7.14 | 13.78 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 60 | 1.0000 | 1.0000 | 7.46 | 14.17 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 5 | 1.0000 | 1.0000 | 7.40 | 14.07 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 10 | 1.0000 | 1.0000 | 7.21 | 13.91 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 20 | 1.0000 | 1.0000 | 7.14 | 13.89 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 60 | 1.0000 | 1.0000 | 7.46 | 14.26 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 5 | 1.0000 | 1.0000 | 7.40 | 14.21 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 10 | 1.0000 | 1.0000 | 7.21 | 13.86 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 20 | 1.0000 | 1.0000 | 7.14 | 13.89 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 60 | 1.0000 | 1.0000 | 7.46 | 14.40 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 5 | 1.0000 | 1.0000 | 7.40 | 14.53 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 10 | 1.0000 | 1.0000 | 7.21 | 14.42 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 20 | 1.0000 | 1.0000 | 7.14 | 13.91 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 60 | 1.0000 | 1.0000 | 7.46 | 14.78 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 5 | 1.0000 | 1.0000 | 7.40 | 14.53 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 10 | 1.0000 | 1.0000 | 7.21 | 14.37 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 20 | 1.0000 | 1.0000 | 7.14 | 14.29 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 60 | 1.0000 | 1.0000 | 7.46 | 14.25 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 5 | 1.0000 | 1.0000 | 7.40 | 14.22 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 10 | 1.0000 | 1.0000 | 7.21 | 13.90 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 20 | 1.0000 | 1.0000 | 7.14 | 13.95 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 60 | 1.0000 | 1.0000 | 7.46 | 14.35 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 5 | 1.0000 | 1.0000 | 7.40 | 14.22 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 10 | 1.0000 | 1.0000 | 7.21 | 14.13 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 20 | 1.0000 | 1.0000 | 7.14 | 13.57 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 60 | 1.0000 | 1.0000 | 7.46 | 14.35 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 5 | 1.0000 | 1.0000 | 7.40 | 14.16 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 10 | 1.0000 | 1.0000 | 7.21 | 13.72 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 20 | 1.0000 | 1.0000 | 7.14 | 14.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 60 | 1.0000 | 1.0000 | 7.46 | 14.32 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 5 | 1.0000 | 1.0000 | 7.40 | 14.12 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 10 | 1.0000 | 1.0000 | 7.21 | 14.04 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 20 | 1.0000 | 1.0000 | 7.14 | 13.84 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 60 | 1.0000 | 1.0000 | 7.46 | 14.35 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 5 | 1.0000 | 1.0000 | 7.40 | 14.16 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 10 | 1.0000 | 1.0000 | 7.21 | 13.79 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 20 | 1.0000 | 1.0000 | 7.14 | 14.04 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 60 | 1.0000 | 1.0000 | 7.46 | 14.21 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 5 | 1.0000 | 1.0000 | 7.40 | 14.02 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 10 | 1.0000 | 1.0000 | 7.21 | 14.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 20 | 1.0000 | 1.0000 | 7.14 | 14.44 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 60 | 1.0000 | 1.0000 | 7.46 | 14.98 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 5 | 1.0000 | 1.0000 | 7.40 | 14.19 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 10 | 1.0000 | 1.0000 | 7.21 | 13.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 20 | 1.0000 | 1.0000 | 7.14 | 14.00 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 60 | 1.0000 | 1.0000 | 7.46 | 13.98 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 5 | 1.0000 | 1.0000 | 7.40 | 14.19 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 10 | 1.0000 | 1.0000 | 7.21 | 14.24 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 20 | 1.0000 | 1.0000 | 7.14 | 13.39 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 60 | 1.0000 | 1.0000 | 7.46 | 14.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 5 | 1.0000 | 1.0000 | 7.40 | 14.17 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 10 | 1.0000 | 1.0000 | 7.21 | 13.98 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 20 | 1.0000 | 1.0000 | 7.14 | 13.95 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 60 | 1.0000 | 1.0000 | 7.46 | 14.15 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 5 | 1.0000 | 1.0000 | 7.40 | 14.12 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 10 | 1.0000 | 1.0000 | 7.21 | 14.02 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 20 | 1.0000 | 1.0000 | 7.14 | 13.83 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 60 | 1.0000 | 1.0000 | 7.46 | 14.24 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 5 | 1.0000 | 1.0000 | 7.40 | 14.30 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 10 | 1.0000 | 1.0000 | 7.21 | 13.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 20 | 1.0000 | 1.0000 | 7.14 | 13.87 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 60 | 1.0000 | 1.0000 | 7.46 | 14.04 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 5 | 1.0000 | 1.0000 | 7.40 | 14.53 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 10 | 1.0000 | 1.0000 | 7.21 | 14.16 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 20 | 1.0000 | 1.0000 | 7.14 | 13.78 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 60 | 1.0000 | 1.0000 | 7.46 | 14.26 | `Index Scan (idx_ann_hnsw_dense)` |
| sparse | 8 | 32 | 10 | 5 | 0.7320 | 0.0000 | 2.26 | 0.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 10 | 0.7500 | 0.0000 | 2.21 | 0.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 20 | 0.4160 | 0.0000 | 2.20 | 0.26 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 60 | 0.1600 | 0.0000 | 2.31 | 0.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 5 | 0.8240 | 0.0000 | 2.26 | 0.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 10 | 0.8380 | 0.0000 | 2.21 | 0.29 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 20 | 0.8370 | 0.0000 | 2.20 | 0.31 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 60 | 0.3133 | 0.0000 | 2.31 | 0.32 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 5 | 0.9360 | 0.0000 | 2.26 | 0.34 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 10 | 0.9300 | 0.0000 | 2.21 | 0.38 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 20 | 0.9440 | 0.0000 | 2.20 | 0.37 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 60 | 0.6560 | 0.4333 | 2.31 | 0.43 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 5 | 0.9640 | 0.0000 | 2.26 | 0.45 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 10 | 0.9560 | 0.0000 | 2.21 | 0.46 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 20 | 0.9620 | 0.0000 | 2.20 | 0.48 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 60 | 0.9510 | 0.4667 | 2.31 | 0.54 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 5 | 0.9960 | 0.8000 | 2.26 | 0.56 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 10 | 0.9900 | 0.6000 | 2.21 | 0.56 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 20 | 0.9920 | 0.6500 | 2.20 | 0.59 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 60 | 0.9993 | 0.9833 | 2.31 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 10 | 1.0000 | 1.0000 | 2.21 | 2.10 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 20 | 1.0000 | 1.0000 | 2.20 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 60 | 1.0000 | 1.0000 | 2.31 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.12 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 10 | 1.0000 | 1.0000 | 2.21 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 20 | 1.0000 | 1.0000 | 2.20 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 60 | 1.0000 | 1.0000 | 2.31 | 2.26 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.09 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 10 | 1.0000 | 1.0000 | 2.21 | 2.12 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 20 | 1.0000 | 1.0000 | 2.20 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 60 | 1.0000 | 1.0000 | 2.31 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 10 | 1.0000 | 1.0000 | 2.21 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 20 | 1.0000 | 1.0000 | 2.20 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 60 | 1.0000 | 1.0000 | 2.31 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 10 | 1.0000 | 1.0000 | 2.21 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 20 | 1.0000 | 1.0000 | 2.20 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 60 | 1.0000 | 1.0000 | 2.31 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.12 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 10 | 1.0000 | 1.0000 | 2.21 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 20 | 1.0000 | 1.0000 | 2.20 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 60 | 1.0000 | 1.0000 | 2.31 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 10 | 1.0000 | 1.0000 | 2.21 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 20 | 1.0000 | 1.0000 | 2.20 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 60 | 1.0000 | 1.0000 | 2.31 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 10 | 1.0000 | 1.0000 | 2.21 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 20 | 1.0000 | 1.0000 | 2.20 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 60 | 1.0000 | 1.0000 | 2.31 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 10 | 1.0000 | 1.0000 | 2.21 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 20 | 1.0000 | 1.0000 | 2.20 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 60 | 1.0000 | 1.0000 | 2.31 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 10 | 1.0000 | 1.0000 | 2.21 | 2.12 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 20 | 1.0000 | 1.0000 | 2.20 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 60 | 1.0000 | 1.0000 | 2.31 | 2.24 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 10 | 1.0000 | 1.0000 | 2.21 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 20 | 1.0000 | 1.0000 | 2.20 | 2.33 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 60 | 1.0000 | 1.0000 | 2.31 | 2.29 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.10 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 10 | 1.0000 | 1.0000 | 2.21 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 20 | 1.0000 | 1.0000 | 2.20 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 60 | 1.0000 | 1.0000 | 2.31 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 10 | 1.0000 | 1.0000 | 2.21 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 20 | 1.0000 | 1.0000 | 2.20 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 60 | 1.0000 | 1.0000 | 2.31 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 10 | 1.0000 | 1.0000 | 2.21 | 2.11 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 20 | 1.0000 | 1.0000 | 2.20 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 60 | 1.0000 | 1.0000 | 2.31 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 10 | 1.0000 | 1.0000 | 2.21 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 20 | 1.0000 | 1.0000 | 2.20 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 60 | 1.0000 | 1.0000 | 2.31 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 10 | 1.0000 | 1.0000 | 2.21 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 20 | 1.0000 | 1.0000 | 2.20 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 60 | 1.0000 | 1.0000 | 2.31 | 2.35 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 10 | 1.0000 | 1.0000 | 2.21 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 20 | 1.0000 | 1.0000 | 2.20 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 60 | 1.0000 | 1.0000 | 2.31 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.10 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 10 | 1.0000 | 1.0000 | 2.21 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 20 | 1.0000 | 1.0000 | 2.20 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 60 | 1.0000 | 1.0000 | 2.31 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.11 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 10 | 1.0000 | 1.0000 | 2.21 | 2.10 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 20 | 1.0000 | 1.0000 | 2.20 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 60 | 1.0000 | 1.0000 | 2.31 | 2.26 | `Index Scan (idx_ann_hnsw_sparse)` |

---

## 3. Natural PostgreSQL Planner Audit (Without `enable_seqscan = off`)

| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Latency p50 (ms) | Planner Chosen Node |
|---|---:|---:|---:|---:|---:|---:|---|
| dense | 8 | 32 | 80 | 60 | 1.0000 | 7.28 | `Seq Scan` |
| dense | 16 | 64 | 80 | 60 | 1.0000 | 7.38 | `Seq Scan` |
| dense | 24 | 100 | 80 | 60 | 1.0000 | 14.39 | `Seq Scan` |
| dense | 32 | 128 | 80 | 60 | 1.0000 | 14.01 | `Seq Scan` |
| sparse | 8 | 32 | 80 | 60 | 1.0000 | 2.25 | `Seq Scan` |
| sparse | 16 | 64 | 80 | 60 | 1.0000 | 2.22 | `Seq Scan` |
| sparse | 24 | 100 | 80 | 60 | 1.0000 | 2.20 | `Seq Scan` |
| sparse | 32 | 128 | 80 | 60 | 1.0000 | 2.21 | `Seq Scan` |

---

## 4. Filtered Multi-Tenant Selectivity & `hnsw.iterative_scan` (`pgvector 0.8.6`)

| Modality | Filter | `m`/`ef_con` | `ef_search` | `iterative_scan` | `K` | Mean Recall@K | Starved Queries | HNSW p50 (ms) | Plan Node |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| dense | `tenant_5pct` | `16/64` | 40 | `off` | 20 | 0.1130 | 50/50 | 1.74 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_5pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9990 | 0/50 | 3.58 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_5pct` | `16/64` | 40 | `strict_order` | 20 | 0.9730 | 0/50 | 3.50 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `off` | 20 | 0.2530 | 50/50 | 1.75 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9880 | 0/50 | 2.56 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `strict_order` | 20 | 0.9490 | 0/50 | 2.69 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `off` | 20 | 0.6090 | 47/50 | 1.85 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `relaxed_order` | 20 | 0.9660 | 0/50 | 1.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `strict_order` | 20 | 0.9300 | 0/50 | 2.04 | `Index Scan (idx_ann_hnsw_dense)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `off` | 20 | 0.0930 | 50/50 | 0.48 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `relaxed_order` | 20 | 1.0000 | 0/50 | 1.83 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `strict_order` | 20 | 0.9820 | 0/50 | 1.90 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `off` | 20 | 0.2820 | 50/50 | 0.42 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9870 | 0/50 | 0.97 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `strict_order` | 20 | 0.9590 | 0/50 | 1.01 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `off` | 20 | 0.6900 | 45/50 | 0.44 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `relaxed_order` | 20 | 0.9880 | 0/50 | 0.63 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `strict_order` | 20 | 0.9750 | 0/50 | 0.62 | `Index Scan (idx_ann_hnsw_sparse)` |

---

## 5. Key Empirical Takeaways & Tuned Numbers (ADR-007)

- **Keep HNSW Deferred Below ~5k–10k Chunks**: At current corpus sizes (`1,750` chunks), PostgreSQL's planner naturally picks `Seq Scan` (`100%` exact recall, faster than forced dense HNSW random graph traversal). Enable HNSW once corpus scale justifies graph traversal.
- **Recommended Build Parameters**: `m = 16, ef_construction = 64` hits `1.0000` recall across all tested `ef_search` values on both `vector_cosine_ops` and `sparsevec_ip_ops` (with ~5x smaller index footprint for sparse) without thin-graph sparse disconnects (`m = 8`).
- **Search-Time Tuning (`HNSW_EF_SEARCH = 80`)**: Always keep `hnsw.ef_search >= branch_limit` (`60` default); `pgvector`'s default `ef_search = 40` caps `LIMIT 60` candidate exploration and degrades thin-graph sparse recall (`0.6560` at `m = 8, ef_search = 40`, jumping to `0.9510` at `ef_search = 80`).
- **Filtered Search Fix (`HNSW_ITERATIVE_SCAN = relaxed_order`)**: Prevents post-filter starvation under selective `WHERE` clauses: with `iterative_scan = off`, a 5% tenant filter (`tenant_5pct`) collapsed Recall@20 to **`0.1130`** (dense) and **`0.0930`** (sparse) with `50/50` starved queries; `relaxed_order` recovered Recall@20 to **`0.9990`** (dense) and **`1.0000`** (sparse) with `0/50` starved queries.
- **Single-Key Inner CTE Ordering**: Never place tie-breakers like `, chunk_id ASC` inside the `ORDER BY vector_col <=> q ASC LIMIT K` clause; keep the vector `LIMIT` query single-key in `dense_raw` / `sparse_raw` and apply `ROW_NUMBER() OVER (ORDER BY dist ASC, chunk_id ASC)` outside so HNSW `Index Scan` stays eligible.
