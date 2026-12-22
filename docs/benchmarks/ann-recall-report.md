# ANN Recall vs. Exact Scan Benchmark Report (`pgvector` HNSW)

- **Corpus Size**: `1750` real chunks (`CompositeMeetingChunker` + GTX 1650 `BF16` embeddings)
- **Query Set**: `50` queries (`bge-large-en-v1.5` 1024-d dense + `SPLADE` 30,522-d sparse)
- **PostgreSQL Extension**: `pgvector v0.8.6` (isolated schema `ann_eval`)

---

## 1. Index Build Cost & Footprint (`(m, ef_construction)`)

| Modality | `m` | `ef_construction` | Build Time (s) | Index Size (MB) |
|---|---:|---:|---:|---:|
| dense | 8 | 32 | 0.232 | 13.68 |
| dense | 16 | 64 | 0.418 | 13.68 |
| dense | 24 | 100 | 0.725 | 13.68 |
| dense | 32 | 128 | 1.244 | 13.68 |
| sparse | 8 | 32 | 0.727 | 2.39 |
| sparse | 16 | 64 | 1.651 | 2.58 |
| sparse | 24 | 100 | 2.640 | 2.76 |
| sparse | 32 | 128 | 3.683 | 2.96 |

---

## 2. Unfiltered HNSW Parameter Sweep (Forced HNSW Index vs Exact Seq Scan)

| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Min Recall@K | Exact p50 (ms) | HNSW p50 (ms) | Plan Node |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dense | 8 | 32 | 10 | 5 | 0.9960 | 0.8000 | 7.62 | 13.68 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 10 | 1.0000 | 1.0000 | 7.29 | 15.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 20 | 1.0000 | 1.0000 | 6.79 | 14.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 10 | 60 | 1.0000 | 1.0000 | 7.98 | 14.40 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 5 | 1.0000 | 1.0000 | 7.62 | 13.62 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 10 | 1.0000 | 1.0000 | 7.29 | 14.51 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 20 | 1.0000 | 1.0000 | 6.79 | 14.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 20 | 60 | 1.0000 | 1.0000 | 7.98 | 14.13 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 5 | 1.0000 | 1.0000 | 7.62 | 14.91 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 10 | 1.0000 | 1.0000 | 7.29 | 14.57 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 20 | 1.0000 | 1.0000 | 6.79 | 14.39 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 40 | 60 | 1.0000 | 1.0000 | 7.98 | 14.20 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 5 | 1.0000 | 1.0000 | 7.62 | 13.60 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 10 | 1.0000 | 1.0000 | 7.29 | 14.18 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 20 | 1.0000 | 1.0000 | 6.79 | 15.15 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 80 | 60 | 1.0000 | 1.0000 | 7.98 | 14.60 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 5 | 1.0000 | 1.0000 | 7.62 | 14.10 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 10 | 1.0000 | 1.0000 | 7.29 | 14.33 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 20 | 1.0000 | 1.0000 | 6.79 | 15.06 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 120 | 60 | 1.0000 | 1.0000 | 7.98 | 13.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 5 | 1.0000 | 1.0000 | 7.62 | 13.79 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 10 | 1.0000 | 1.0000 | 7.29 | 14.56 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 20 | 1.0000 | 1.0000 | 6.79 | 14.62 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 8 | 32 | 200 | 60 | 1.0000 | 1.0000 | 7.98 | 13.75 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 5 | 1.0000 | 1.0000 | 7.62 | 14.14 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 10 | 1.0000 | 1.0000 | 7.29 | 14.79 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 20 | 1.0000 | 1.0000 | 6.79 | 13.95 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 10 | 60 | 1.0000 | 1.0000 | 7.98 | 14.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 5 | 1.0000 | 1.0000 | 7.62 | 15.08 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 10 | 1.0000 | 1.0000 | 7.29 | 14.14 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 20 | 1.0000 | 1.0000 | 6.79 | 14.08 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 20 | 60 | 1.0000 | 1.0000 | 7.98 | 14.47 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 5 | 1.0000 | 1.0000 | 7.62 | 14.42 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 10 | 1.0000 | 1.0000 | 7.29 | 14.80 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 20 | 1.0000 | 1.0000 | 6.79 | 14.21 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 40 | 60 | 1.0000 | 1.0000 | 7.98 | 14.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 5 | 1.0000 | 1.0000 | 7.62 | 14.58 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 10 | 1.0000 | 1.0000 | 7.29 | 13.63 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 20 | 1.0000 | 1.0000 | 6.79 | 13.98 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 80 | 60 | 1.0000 | 1.0000 | 7.98 | 14.61 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 5 | 1.0000 | 1.0000 | 7.62 | 14.57 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 10 | 1.0000 | 1.0000 | 7.29 | 14.19 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 20 | 1.0000 | 1.0000 | 6.79 | 13.86 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 120 | 60 | 1.0000 | 1.0000 | 7.98 | 14.32 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 5 | 1.0000 | 1.0000 | 7.62 | 14.33 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 10 | 1.0000 | 1.0000 | 7.29 | 13.70 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 20 | 1.0000 | 1.0000 | 6.79 | 13.88 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 16 | 64 | 200 | 60 | 1.0000 | 1.0000 | 7.98 | 14.47 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 5 | 1.0000 | 1.0000 | 7.62 | 14.39 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 10 | 1.0000 | 1.0000 | 7.29 | 14.42 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 20 | 1.0000 | 1.0000 | 6.79 | 14.53 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 10 | 60 | 1.0000 | 1.0000 | 7.98 | 14.83 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 5 | 1.0000 | 1.0000 | 7.62 | 14.31 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 10 | 1.0000 | 1.0000 | 7.29 | 13.94 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 20 | 1.0000 | 1.0000 | 6.79 | 14.19 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 20 | 60 | 1.0000 | 1.0000 | 7.98 | 14.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 5 | 1.0000 | 1.0000 | 7.62 | 14.62 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 10 | 1.0000 | 1.0000 | 7.29 | 13.46 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 20 | 1.0000 | 1.0000 | 6.79 | 14.44 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 40 | 60 | 1.0000 | 1.0000 | 7.98 | 14.50 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 5 | 1.0000 | 1.0000 | 7.62 | 13.90 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 10 | 1.0000 | 1.0000 | 7.29 | 13.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 20 | 1.0000 | 1.0000 | 6.79 | 14.35 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 80 | 60 | 1.0000 | 1.0000 | 7.98 | 14.40 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 5 | 1.0000 | 1.0000 | 7.62 | 13.89 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 10 | 1.0000 | 1.0000 | 7.29 | 13.73 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 20 | 1.0000 | 1.0000 | 6.79 | 14.53 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 120 | 60 | 1.0000 | 1.0000 | 7.98 | 14.64 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 5 | 1.0000 | 1.0000 | 7.62 | 13.58 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 10 | 1.0000 | 1.0000 | 7.29 | 14.27 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 20 | 1.0000 | 1.0000 | 6.79 | 15.14 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 24 | 100 | 200 | 60 | 1.0000 | 1.0000 | 7.98 | 14.82 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 5 | 1.0000 | 1.0000 | 7.62 | 14.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 10 | 1.0000 | 1.0000 | 7.29 | 14.07 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 20 | 1.0000 | 1.0000 | 6.79 | 14.08 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 10 | 60 | 1.0000 | 1.0000 | 7.98 | 14.32 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 5 | 1.0000 | 1.0000 | 7.62 | 14.29 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 10 | 1.0000 | 1.0000 | 7.29 | 14.00 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 20 | 1.0000 | 1.0000 | 6.79 | 14.36 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 20 | 60 | 1.0000 | 1.0000 | 7.98 | 14.46 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 5 | 1.0000 | 1.0000 | 7.62 | 14.30 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 10 | 1.0000 | 1.0000 | 7.29 | 13.95 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 20 | 1.0000 | 1.0000 | 6.79 | 14.74 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 40 | 60 | 1.0000 | 1.0000 | 7.98 | 14.71 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 5 | 1.0000 | 1.0000 | 7.62 | 14.42 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 10 | 1.0000 | 1.0000 | 7.29 | 14.21 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 20 | 1.0000 | 1.0000 | 6.79 | 14.68 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 80 | 60 | 1.0000 | 1.0000 | 7.98 | 14.60 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 5 | 1.0000 | 1.0000 | 7.62 | 13.42 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 10 | 1.0000 | 1.0000 | 7.29 | 13.71 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 20 | 1.0000 | 1.0000 | 6.79 | 14.24 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 120 | 60 | 1.0000 | 1.0000 | 7.98 | 14.40 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 5 | 1.0000 | 1.0000 | 7.62 | 13.78 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 10 | 1.0000 | 1.0000 | 7.29 | 13.99 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 20 | 1.0000 | 1.0000 | 6.79 | 14.59 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | 32 | 128 | 200 | 60 | 1.0000 | 1.0000 | 7.98 | 14.65 | `Index Scan (idx_ann_hnsw_dense)` |
| sparse | 8 | 32 | 10 | 5 | 0.6840 | 0.0000 | 2.26 | 0.29 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 10 | 0.6960 | 0.0000 | 3.67 | 0.30 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 20 | 0.4050 | 0.0000 | 2.33 | 0.31 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 10 | 60 | 0.1593 | 0.0000 | 2.37 | 0.32 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 5 | 0.8200 | 0.0000 | 2.26 | 0.35 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 10 | 0.8200 | 0.0000 | 3.67 | 0.36 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 20 | 0.8350 | 0.0000 | 2.33 | 0.37 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 20 | 60 | 0.3137 | 0.0000 | 2.37 | 0.36 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 5 | 0.9200 | 0.0000 | 2.26 | 0.42 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 10 | 0.9020 | 0.0000 | 3.67 | 0.43 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 20 | 0.9030 | 0.0000 | 2.33 | 0.44 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 40 | 60 | 0.6337 | 0.0000 | 2.37 | 0.46 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 5 | 0.9680 | 0.0000 | 2.26 | 0.55 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 10 | 0.9560 | 0.0000 | 3.67 | 0.56 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 20 | 0.9550 | 0.0000 | 2.33 | 0.56 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 80 | 60 | 0.9503 | 0.3667 | 2.37 | 0.65 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 0.65 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 10 | 0.9900 | 0.6000 | 3.67 | 0.63 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 20 | 0.9910 | 0.6500 | 2.33 | 0.63 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 120 | 60 | 0.9997 | 0.9833 | 2.37 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.26 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 10 | 1.0000 | 1.0000 | 3.67 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 20 | 1.0000 | 1.0000 | 2.33 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 8 | 32 | 200 | 60 | 1.0000 | 1.0000 | 2.37 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 10 | 1.0000 | 1.0000 | 3.67 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 20 | 1.0000 | 1.0000 | 2.33 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 10 | 60 | 1.0000 | 1.0000 | 2.37 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 10 | 1.0000 | 1.0000 | 3.67 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 20 | 1.0000 | 1.0000 | 2.33 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 20 | 60 | 1.0000 | 1.0000 | 2.37 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 10 | 1.0000 | 1.0000 | 3.67 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 20 | 1.0000 | 1.0000 | 2.33 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 40 | 60 | 1.0000 | 1.0000 | 2.37 | 2.29 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 10 | 1.0000 | 1.0000 | 3.67 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 20 | 1.0000 | 1.0000 | 2.33 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 80 | 60 | 1.0000 | 1.0000 | 2.37 | 2.26 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.21 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 10 | 1.0000 | 1.0000 | 3.67 | 2.15 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 20 | 1.0000 | 1.0000 | 2.33 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 120 | 60 | 1.0000 | 1.0000 | 2.37 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 10 | 1.0000 | 1.0000 | 3.67 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 20 | 1.0000 | 1.0000 | 2.33 | 2.17 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 16 | 64 | 200 | 60 | 1.0000 | 1.0000 | 2.37 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 10 | 1.0000 | 1.0000 | 3.67 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 20 | 1.0000 | 1.0000 | 2.33 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 10 | 60 | 1.0000 | 1.0000 | 2.37 | 2.31 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 10 | 1.0000 | 1.0000 | 3.67 | 2.31 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 20 | 1.0000 | 1.0000 | 2.33 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 20 | 60 | 1.0000 | 1.0000 | 2.37 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 10 | 1.0000 | 1.0000 | 3.67 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 20 | 1.0000 | 1.0000 | 2.33 | 3.13 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 40 | 60 | 1.0000 | 1.0000 | 2.37 | 3.12 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 3.10 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 10 | 1.0000 | 1.0000 | 3.67 | 2.63 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 20 | 1.0000 | 1.0000 | 2.33 | 2.72 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 80 | 60 | 1.0000 | 1.0000 | 2.37 | 2.34 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.18 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 10 | 1.0000 | 1.0000 | 3.67 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 20 | 1.0000 | 1.0000 | 2.33 | 2.28 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 120 | 60 | 1.0000 | 1.0000 | 2.37 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 10 | 1.0000 | 1.0000 | 3.67 | 2.37 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 20 | 1.0000 | 1.0000 | 2.33 | 2.36 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 24 | 100 | 200 | 60 | 1.0000 | 1.0000 | 2.37 | 2.45 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 5 | 1.0000 | 1.0000 | 2.26 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 10 | 1.0000 | 1.0000 | 3.67 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 20 | 1.0000 | 1.0000 | 2.33 | 2.19 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 10 | 60 | 1.0000 | 1.0000 | 2.37 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 5 | 1.0000 | 1.0000 | 2.26 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 10 | 1.0000 | 1.0000 | 3.67 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 20 | 1.0000 | 1.0000 | 2.33 | 2.24 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 20 | 60 | 1.0000 | 1.0000 | 2.37 | 2.29 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 5 | 1.0000 | 1.0000 | 2.26 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 10 | 1.0000 | 1.0000 | 3.67 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 20 | 1.0000 | 1.0000 | 2.33 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 40 | 60 | 1.0000 | 1.0000 | 2.37 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 5 | 1.0000 | 1.0000 | 2.26 | 2.27 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 10 | 1.0000 | 1.0000 | 3.67 | 2.26 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 20 | 1.0000 | 1.0000 | 2.33 | 2.16 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 80 | 60 | 1.0000 | 1.0000 | 2.37 | 2.89 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 5 | 1.0000 | 1.0000 | 2.26 | 2.22 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 10 | 1.0000 | 1.0000 | 3.67 | 2.20 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 20 | 1.0000 | 1.0000 | 2.33 | 2.63 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 120 | 60 | 1.0000 | 1.0000 | 2.37 | 2.54 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 5 | 1.0000 | 1.0000 | 2.26 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 10 | 1.0000 | 1.0000 | 3.67 | 2.30 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 20 | 1.0000 | 1.0000 | 2.33 | 2.23 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | 32 | 128 | 200 | 60 | 1.0000 | 1.0000 | 2.37 | 2.25 | `Index Scan (idx_ann_hnsw_sparse)` |

---

## 3. Natural PostgreSQL Planner Audit (Without `enable_seqscan = off`)

| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Latency p50 (ms) | Planner Chosen Node |
|---|---:|---:|---:|---:|---:|---:|---|
| dense | 8 | 32 | 80 | 60 | 1.0000 | 7.40 | `Seq Scan` |
| dense | 16 | 64 | 80 | 60 | 1.0000 | 7.29 | `Seq Scan` |
| dense | 24 | 100 | 80 | 60 | 1.0000 | 14.55 | `Seq Scan` |
| dense | 32 | 128 | 80 | 60 | 1.0000 | 15.00 | `Seq Scan` |
| sparse | 8 | 32 | 80 | 60 | 1.0000 | 2.27 | `Seq Scan` |
| sparse | 16 | 64 | 80 | 60 | 1.0000 | 2.26 | `Seq Scan` |
| sparse | 24 | 100 | 80 | 60 | 1.0000 | 2.35 | `Seq Scan` |
| sparse | 32 | 128 | 80 | 60 | 1.0000 | 2.27 | `Seq Scan` |

---

## 4. Filtered Multi-Tenant Selectivity & `hnsw.iterative_scan` (`pgvector 0.8.6`)

| Modality | Filter | `m`/`ef_con` | `ef_search` | `iterative_scan` | `K` | Mean Recall@K | Starved Queries | HNSW p50 (ms) | Plan Node |
|---|---|---|---:|---|---:|---:|---:|---:|---|
| dense | `tenant_5pct` | `16/64` | 40 | `off` | 20 | 0.1040 | 50/50 | 1.81 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_5pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9990 | 0/50 | 3.03 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_5pct` | `16/64` | 40 | `strict_order` | 20 | 0.9660 | 0/50 | 3.09 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `off` | 20 | 0.2580 | 50/50 | 1.67 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9880 | 0/50 | 2.23 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `tenant_15pct` | `16/64` | 40 | `strict_order` | 20 | 0.9500 | 0/50 | 2.20 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `off` | 20 | 0.6170 | 47/50 | 1.61 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `relaxed_order` | 20 | 0.9730 | 0/50 | 1.90 | `Index Scan (idx_ann_hnsw_dense)` |
| dense | `platform_teams` | `16/64` | 40 | `strict_order` | 20 | 0.9360 | 0/50 | 1.91 | `Index Scan (idx_ann_hnsw_dense)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `off` | 20 | 0.0930 | 50/50 | 0.49 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `relaxed_order` | 20 | 1.0000 | 0/50 | 1.83 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_5pct` | `16/64` | 40 | `strict_order` | 20 | 0.9810 | 0/50 | 1.91 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `off` | 20 | 0.2810 | 50/50 | 0.47 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `relaxed_order` | 20 | 0.9870 | 0/50 | 1.08 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `tenant_15pct` | `16/64` | 40 | `strict_order` | 20 | 0.9560 | 0/50 | 1.07 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `off` | 20 | 0.6860 | 45/50 | 0.50 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `relaxed_order` | 20 | 0.9820 | 0/50 | 0.72 | `Index Scan (idx_ann_hnsw_sparse)` |
| sparse | `platform_teams` | `16/64` | 40 | `strict_order` | 20 | 0.9640 | 0/50 | 0.68 | `Index Scan (idx_ann_hnsw_sparse)` |
