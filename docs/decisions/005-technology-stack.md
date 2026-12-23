# ADR-005: Technology Stack & GTX 1650 Hardware Budget

**Status**: Decided (Updated 2026-12-21)  
**Date**: 2026-11-21 (Revised 2026-12-21)

## Context
We need to choose the programming language, framework, storage, embedding models, re-ranking model, and exact GPU/CPU execution configuration for our local **NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing `sm_75`, WDDM ~3.29 GB free)**.

## Decisions

### Language, Runtime & Framework
- **Python 3.12** (`requires-python = ">=3.11"`) with **CUDA PyTorch (`torch==2.14.1+cu130`)** (`--index-url https://download.pytorch.org/whl/cu130` before installing editable package)
- **FastAPI** — single async HTTP daemon hosting DB pool & ML models (`127.0.0.1:8000`)
- **MCP Python SDK (`mcp>=2.0.0`)** — thin `httpx` `stdio` client forwarding tool calls to FastAPI
- **psycopg 3 (`psycopg[binary,pool]`) + `pgvector`** — async PostgreSQL driver using `asyncio.SelectorEventLoop` on Windows (`loop_factory` inside CLI)

### Storage
- **PostgreSQL 16 with `pgvector v0.8.6`** — single database for everything:
  - Relational metadata (`meetings`, `chunks`, future `users`)
  - Dense vectors (`vector(1024)`)
  - Sparse vectors (`sparsevec(30522)`)
  - Full-text keyword search (`tsvector` + GIN index)

### Dense Embedding Model
- **`BAAI/bge-large-en-v1.5`** (1024 dims, 512-token max sequence length, local, free)

### Sparse Embedding Model
- **`naver/splade-cocondenser-ensembledistil`** (30,522 dims, 512-token max sequence length, local, free)

### Cross-Encoder (Re-ranker)
- **`BAAI/bge-reranker-v2-m3`** (up to 8,192-token context; 1,024 recommended; outputs 1 scalar logit $\to$ sigmoid)

### LLM for Contextual Chunk Enrichment
- **Google Gemini API (`gemini-2.0-flash`)** — batched structured JSON calls (`batch_size = 15` chunks/call) at ingestion time
- Includes `ENABLE_CLOUD_ENRICHMENT` privacy toggle and deterministic metadata fallback

## Verified Hardware & VRAM Allocation (GTX 1650 `BF16` Co-Residency)
Empirical benchmarking (`20 × ~400-token` chunks) on the **NVIDIA GeForce GTX 1650 (`sm_75`, TU117 without Tensor Cores)** uncovered a critical hardware property:
- Native **`FP16`** GEMMs run **~4.1× slower** than `BF16` on GTX 1650 (`16.43 s` vs `4.00 s` for 20-chunk reranking, while CPU `FP32` took `22.96 s`).
- Running **all 3 models co-resident on GPU in `torch.bfloat16` (`bs=4`)** keeps weights compact in VRAM while utilizing full-speed FP32 CUDA compute pipes:
  - Total co-resident model weights: **`1,939.72 MiB`**
  - Dense query latency: **`45.75 ms`**
  - Sparse SPLADE query latency: **`13.98 ms`**
  - Cross-Encoder rerank latency (20 × ~400-token chunks, `bs=4`): **`4.00 s`** (5.74× faster than CPU `FP32`, ~0.005–0.007 score delta vs `FP32`)
  - Peak VRAM during reranking: **`2,095.09 MiB`** (**`~1,169 MiB`** free WDDM headroom remaining)

## Trade-offs
- ✅ Keeps top-tier `bge-large` + `SPLADE` + `bge-reranker-v2-m3` permanently resident in 4 GB VRAM with >1.1 GB headroom
- ✅ Single `BF16` GPU execution eliminates CPU bottlenecks (`22.96 s` → `4.00 s`) and slow GTX 1650 `FP16` (`16.43 s` → `4.00 s`)
- ✅ Single database (PostgreSQL 16 + `pgvector 0.8.6`) for relational + hybrid search
- ❌ Requires CUDA PyTorch wheel (`cu130`) on Windows (default PyPI installs CPU-only PyTorch)
- ❌ `~4.0 s` end-to-end query latency with `v2-m3`; if sub-second queries are desired later, swap `RERANKER_MODEL_NAME` in `.env` to a lighter model (`bge-reranker-base`)
