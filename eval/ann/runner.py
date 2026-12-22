"""
End-to-End ANN Recall vs. Exact Scan Benchmark Runner (pgvector 0.8.6 + GTX 1650 BF16).

Usage:
    python -m eval.ann.runner
    python -m eval.ann.runner --rebuild-corpus --output-md docs/benchmarks/ann-recall-report.md
"""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
from uuid import UUID

import psycopg

from eval.ann.corpus_generator import (
    EVAL_TENANTS,
    SyntheticChunkRecord,
    SyntheticQueryRecord,
    build_chunk_records,
    generate_benchmark_queries,
    generate_synthetic_meetings,
)
from eval.ann.metrics import (
    AnnBenchmarkSummary,
    AnnSweepRow,
    IndexBuildStat,
    compute_percentile,
    compute_recall_at_k,
    count_starved_queries,
    render_markdown_report,
)
from eval.ann.schema_manager import (
    build_hnsw_index,
    drop_hnsw_indexes,
    extract_plan_node,
    insert_ann_rows,
    reset_ann_schema,
)
from meeting_mind.domain.entities import SparseVector
from meeting_mind.infrastructure.chunking.composite import CompositeMeetingChunker
from meeting_mind.infrastructure.chunking.token_counter import HuggingFaceTokenCounter
from meeting_mind.infrastructure.config import Settings
from meeting_mind.infrastructure.ml.bge_dense import BgeLargeDenseEmbedder
from meeting_mind.infrastructure.ml.splade_sparse import SpladeSparseEmbedder
from meeting_mind.infrastructure.persistence.postgres.sparse_codec import to_pgvector_sparse


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = REPO_ROOT / "eval" / "ann" / ".cache" / "corpus_1500_bf16.json.gz"
DEFAULT_MD_PATH = REPO_ROOT / "docs" / "benchmarks" / "ann-recall-report.md"
DEFAULT_JSON_PATH = REPO_ROOT / "eval" / "ann" / ".cache" / "ann_results.json"

HNSW_BUILD_CONFIGS: Tuple[Tuple[int, int], ...] = (
    (8, 32),
    (16, 64),
    (24, 100),
    (32, 128),
)
EF_SEARCH_VALUES: Tuple[int, ...] = (10, 20, 40, 80, 120, 200)
K_VALUES: Tuple[int, ...] = (5, 10, 20, 60)

# Selective tenant & platform filters for iterative_scan testing
FILTER_SCENARIOS: Tuple[Tuple[str, Optional[UUID], Optional[str]], ...] = (
    ("tenant_5pct", EVAL_TENANTS[0][1], None),
    ("tenant_15pct", EVAL_TENANTS[1][1], None),
    ("platform_teams", None, "teams"),
)
ITERATIVE_MODES: Tuple[str, ...] = ("off", "relaxed_order", "strict_order")


def _encode_corpus_to_cache(
    num_meetings: int,
    num_queries: int,
    cache_path: Path,
    settings: Settings,
) -> dict:
    print(f"Generating {num_meetings} synthetic meetings and chunking via CompositeMeetingChunker...")
    token_counter = HuggingFaceTokenCounter(model_name=settings.DENSE_MODEL_NAME)
    chunker = CompositeMeetingChunker(
        token_counter=token_counter,
        max_chunk_tokens=settings.MAX_CHUNK_TOKENS,
    )
    meetings = generate_synthetic_meetings(num_meetings=num_meetings, seed=42)
    chunk_records = build_chunk_records(meetings, chunker=chunker)
    queries = generate_benchmark_queries(max_queries=num_queries)
    print(f"Prepared {len(chunk_records)} real chunks and {len(queries)} benchmark queries.")

    dense_embedder = BgeLargeDenseEmbedder(
        model_name=settings.DENSE_MODEL_NAME,
        device=settings.DENSE_DEVICE,
        dtype_name=settings.TORCH_DTYPE,
        batch_size=settings.DENSE_BATCH_SIZE,
    )
    sparse_embedder = SpladeSparseEmbedder(
        model_name=settings.SPARSE_MODEL_NAME,
        device=settings.SPARSE_DEVICE,
        dtype_name=settings.TORCH_DTYPE,
        batch_size=settings.DENSE_BATCH_SIZE,
    )

    chunk_texts = [c.text_for_embedding for c in chunk_records]
    t0 = time.perf_counter()
    print("Embedding chunks with BGE-Large dense on GPU (BF16)...")
    chunk_dense = dense_embedder.embed_documents(chunk_texts)
    print(f"Dense chunk embedding done in {time.perf_counter() - t0:.1f}s.")

    t1 = time.perf_counter()
    print("Embedding chunks with SPLADE sparse on GPU (BF16)...")
    chunk_sparse = sparse_embedder.embed_documents(chunk_texts)
    print(f"Sparse chunk embedding done in {time.perf_counter() - t1:.1f}s.")

    print("Embedding benchmark queries...")
    query_dense = [dense_embedder.embed_query(q.query_text) for q in queries]
    query_sparse = [sparse_embedder.embed_query(q.query_text) for q in queries]

    payload = {
        "chunks": [
            {
                "chunk_id": str(rec.chunk_id),
                "meeting_index": rec.meeting_index,
                "user_id": str(rec.user_id),
                "platform": rec.platform,
                "primary_topic": rec.primary_topic,
                "dense_vec": [round(float(v), 6) for v in d_vec],
                "sparse_weights": {str(idx): wt for idx, wt in s_vec.weights.items()},
            }
            for rec, d_vec, s_vec in zip(chunk_records, chunk_dense, chunk_sparse)
        ],
        "queries": [
            {
                "query_id": q.query_id,
                "query_text": q.query_text,
                "topic_slug": q.topic_slug,
                "dense_vec": [round(float(v), 6) for v in d_vec],
                "sparse_weights": {str(idx): wt for idx, wt in s_vec.weights.items()},
            }
            for q, d_vec, s_vec in zip(queries, query_dense, query_sparse)
        ],
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print(f"Cached vectorized corpus to {cache_path}")
    return payload


def load_or_build_corpus(
    num_meetings: int,
    num_queries: int,
    cache_path: Path,
    settings: Settings,
    rebuild: bool = False,
) -> dict:
    if not rebuild and cache_path.exists():
        print(f"Loading cached vectorized corpus from {cache_path}...")
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return _encode_corpus_to_cache(num_meetings, num_queries, cache_path, settings)


def _sparse_from_dict(weights_dict: Dict[str, float]) -> SparseVector:
    return SparseVector(weights={int(k): float(v) for k, v in weights_dict.items()}, dimensions=30522)


def _run_search_batch(
    conn: psycopg.Connection,
    modality: str,
    query_vectors: Sequence[object],
    k: int,
    scan_mode: str,                 # "exact" | "hnsw_forced" | "planner_auto"
    ef_search: int = 40,
    iterative_scan: str = "off",
    filter_user_id: Optional[UUID] = None,
    filter_platform: Optional[str] = None,
) -> Tuple[List[List[UUID]], List[float], str]:
    """
    Execute all queries cleanly inside controlled PostgreSQL session GUCs and capture
    exact result IDs, per-query wall latencies (ms), and EXPLAIN ANALYZE plan node.
    """
    where_clauses: List[str] = []
    if filter_user_id is not None:
        where_clauses.append("user_id = %(user_id)s")
    if filter_platform is not None:
        where_clauses.append("platform = %(platform)s")

    if modality == "dense":
        col_op = "dense_vec <=> %(qvec)s::vector"
        order_expr = f"{col_op} ASC"
    else:
        col_op = "sparse_vec <#> %(qvec)s::sparsevec"
        # Single-column ORDER BY keeps PostgreSQL HNSW Index Scan eligible (multi-column breaks HNSW)
        where_clauses.append(f"({col_op}) < 0")
        order_expr = f"{col_op} ASC"

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    base_query = f"""
        SELECT chunk_id
        FROM ann_eval.chunks
        {where_sql}
        ORDER BY {order_expr}
        LIMIT %(k)s
    """
    explain_query = f"EXPLAIN (ANALYZE, FORMAT JSON) {base_query}"

    results: List[List[UUID]] = []
    latencies_ms: List[float] = []
    plan_node = "Unknown"

    with conn.transaction():
        # Reference vector once in case custom hnsw.* GUCs aren't registered yet in this session
        conn.execute("SELECT '[1]'::vector").fetchone()

        if scan_mode == "exact":
            conn.execute("SET LOCAL enable_indexscan = off")
            conn.execute("SET LOCAL enable_bitmapscan = off")
        elif scan_mode == "hnsw_forced":
            conn.execute("SET LOCAL enable_seqscan = off")
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            conn.execute(f"SET LOCAL hnsw.iterative_scan = '{iterative_scan}'")
        elif scan_mode == "planner_auto":
            conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            conn.execute(f"SET LOCAL hnsw.iterative_scan = '{iterative_scan}'")
        else:
            raise ValueError(f"Unknown scan_mode: {scan_mode!r}")

        for idx, qvec in enumerate(query_vectors):
            params = {
                "qvec": qvec,
                "k": k,
                "user_id": filter_user_id,
                "platform": filter_platform,
            }
            if idx == 0:
                exp_row = conn.execute(explain_query, params).fetchone()
                plan_node = extract_plan_node(exp_row[0]) if exp_row else "Unknown"
                if scan_mode == "hnsw_forced" and "hnsw" not in plan_node.lower():
                    raise RuntimeError(
                        f"Expected HNSW index scan under enable_seqscan=off, got plan: {plan_node}"
                    )

            t0 = time.perf_counter()
            rows = conn.execute(base_query, params).fetchall()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            results.append([r[0] for r in rows])

    return results, latencies_ms, plan_node


def run_ann_evaluation(
    num_meetings: int = 250,
    num_queries: int = 50,
    rebuild_corpus: bool = False,
    output_md: Path = DEFAULT_MD_PATH,
    output_json: Path = DEFAULT_JSON_PATH,
    keep_schema: bool = False,
) -> AnnBenchmarkSummary:
    settings = Settings()
    corpus = load_or_build_corpus(
        num_meetings=num_meetings,
        num_queries=num_queries,
        cache_path=DEFAULT_CACHE_PATH,
        settings=settings,
        rebuild=rebuild_corpus,
    )

    chunks = corpus["chunks"]
    queries = corpus["queries"]
    chunk_rows = [
        (
            UUID(c["chunk_id"]),
            UUID(c["user_id"]),
            c["platform"],
            c["primary_topic"],
            c["dense_vec"],
            _sparse_from_dict(c["sparse_weights"]),
        )
        for c in chunks
    ]
    dense_queries = [q["dense_vec"] for q in queries]
    sparse_queries = [to_pgvector_sparse(_sparse_from_dict(q["sparse_weights"])) for q in queries]

    with psycopg.connect(settings.DATABASE_URL) as conn:
        pgvec_version = reset_ann_schema(conn)
        print(f"Loading {len(chunk_rows)} chunks into isolated `ann_eval.chunks` (pgvector {pgvec_version})...")
        insert_ann_rows(conn, chunk_rows)

        summary = AnnBenchmarkSummary(
            num_chunks=len(chunk_rows),
            num_queries=len(queries),
            pgvector_version=pgvec_version,
        )

        # Warm up Postgres buffer pool before timing Exact Scan ground truth
        _run_search_batch(conn, "dense", dense_queries[:5], k=10, scan_mode="exact")
        _run_search_batch(conn, "sparse", sparse_queries[:5], k=10, scan_mode="exact")

        # Precompute Exact Scan ground truth (unfiltered across K_VALUES + filtered at K=20)
        print("Measuring Exact Scan ground truth (enable_indexscan=off)...")
        exact_cache: Dict[Tuple[str, str, int], Tuple[List[List[UUID]], float, float]] = {}
        for modality, qvecs in (("dense", dense_queries), ("sparse", sparse_queries)):
            for k in K_VALUES:
                ids, lats, _ = _run_search_batch(conn, modality, qvecs, k=k, scan_mode="exact")
                exact_cache[(modality, "unfiltered", k)] = (
                    ids,
                    round(compute_percentile(lats, 50), 3),
                    round(compute_percentile(lats, 95), 3),
                )
            for label, uid, plat in FILTER_SCENARIOS:
                ids, lats, _ = _run_search_batch(
                    conn,
                    modality,
                    qvecs,
                    k=20,
                    scan_mode="exact",
                    filter_user_id=uid,
                    filter_platform=plat,
                )
                exact_cache[(modality, label, 20)] = (
                    ids,
                    round(compute_percentile(lats, 50), 3),
                    round(compute_percentile(lats, 95), 3),
                )

        # Sweep every modality x (m, ef_construction) x ef_search x K
        for modality, qvecs in (("dense", dense_queries), ("sparse", sparse_queries)):
            for m, ef_con in HNSW_BUILD_CONFIGS:
                print(f"Building HNSW [{modality}] m={m}, ef_construction={ef_con}...")
                build_s, size_mb = build_hnsw_index(conn, modality=modality, m=m, ef_construction=ef_con)
                summary.build_stats.append(
                    IndexBuildStat(
                        modality=modality,
                        m=m,
                        ef_construction=ef_con,
                        build_time_s=build_s,
                        index_size_mb=size_mb,
                    )
                )

                # Natural planner check without forcing enable_seqscan = off (at K=60, ef_search=80)
                auto_ids, auto_lats, auto_plan = _run_search_batch(
                    conn, modality, qvecs, k=60, scan_mode="planner_auto", ef_search=80
                )
                exact_60, ex_p50_60, ex_p95_60 = exact_cache[(modality, "unfiltered", 60)]
                auto_recalls = [compute_recall_at_k(a, e, 60) for a, e in zip(auto_ids, exact_60)]
                auto_p50 = round(compute_percentile(auto_lats, 50), 3)
                summary.sweep_rows.append(
                    AnnSweepRow(
                        modality=modality,
                        mode="planner_auto",
                        filter_label="unfiltered",
                        m=m,
                        ef_construction=ef_con,
                        ef_search=80,
                        iterative_scan="off",
                        k=60,
                        recall_mean=round(sum(auto_recalls) / len(auto_recalls), 5),
                        recall_min=round(min(auto_recalls), 5),
                        exact_p50_ms=ex_p50_60,
                        exact_p95_ms=ex_p95_60,
                        ann_p50_ms=auto_p50,
                        ann_p95_ms=round(compute_percentile(auto_lats, 95), 3),
                        speedup_p50=round(ex_p50_60 / auto_p50, 2) if auto_p50 > 0 else 0.0,
                        starved_queries=count_starved_queries(auto_ids, exact_60, 60),
                        total_queries=len(queries),
                        index_size_mb=size_mb,
                        build_time_s=build_s,
                        plan_node=auto_plan,
                    )
                )

                # Unfiltered forced HNSW parameter sweep across ef_search x K
                for ef_search in EF_SEARCH_VALUES:
                    # Querying at K=60 once also lets us slice exact latency cleanly at each K
                    for k in K_VALUES:
                        ann_ids, ann_lats, plan_node = _run_search_batch(
                            conn, modality, qvecs, k=k, scan_mode="hnsw_forced", ef_search=ef_search
                        )
                        exact_ids, ex_p50, ex_p95 = exact_cache[(modality, "unfiltered", k)]
                        recalls = [compute_recall_at_k(a, e, k) for a, e in zip(ann_ids, exact_ids)]
                        ann_p50 = round(compute_percentile(ann_lats, 50), 3)
                        summary.sweep_rows.append(
                            AnnSweepRow(
                                modality=modality,
                                mode="hnsw_forced",
                                filter_label="unfiltered",
                                m=m,
                                ef_construction=ef_con,
                                ef_search=ef_search,
                                iterative_scan="off",
                                k=k,
                                recall_mean=round(sum(recalls) / len(recalls), 5),
                                recall_min=round(min(recalls), 5),
                                exact_p50_ms=ex_p50,
                                exact_p95_ms=ex_p95,
                                ann_p50_ms=ann_p50,
                                ann_p95_ms=round(compute_percentile(ann_lats, 95), 3),
                                speedup_p50=round(ex_p50 / ann_p50, 2) if ann_p50 > 0 else 0.0,
                                starved_queries=count_starved_queries(ann_ids, exact_ids, k),
                                total_queries=len(queries),
                                index_size_mb=size_mb,
                                build_time_s=build_s,
                                plan_node=plan_node,
                            )
                        )

                # Filtered multi-tenant selectivity + iterative_scan test on default graph (m=16, ef_con=64)
                if (m, ef_con) == (16, 64):
                    print(f"Running filtered selectivity + iterative_scan ablation [{modality}]...")
                    for label, uid, plat in FILTER_SCENARIOS:
                        exact_f, ex_f_p50, ex_f_p95 = exact_cache[(modality, label, 20)]
                        for iter_mode in ITERATIVE_MODES:
                            ann_f, ann_f_lats, plan_f = _run_search_batch(
                                conn,
                                modality,
                                qvecs,
                                k=20,
                                scan_mode="hnsw_forced",
                                ef_search=40,
                                iterative_scan=iter_mode,
                                filter_user_id=uid,
                                filter_platform=plat,
                            )
                            recalls_f = [compute_recall_at_k(a, e, 20) for a, e in zip(ann_f, exact_f)]
                            ann_f_p50 = round(compute_percentile(ann_f_lats, 50), 3)
                            summary.sweep_rows.append(
                                AnnSweepRow(
                                    modality=modality,
                                    mode="filtered_hnsw",
                                    filter_label=label,
                                    m=m,
                                    ef_construction=ef_con,
                                    ef_search=40,
                                    iterative_scan=iter_mode,
                                    k=20,
                                    recall_mean=round(sum(recalls_f) / len(recalls_f), 5),
                                    recall_min=round(min(recalls_f), 5),
                                    exact_p50_ms=ex_f_p50,
                                    exact_p95_ms=ex_f_p95,
                                    ann_p50_ms=ann_f_p50,
                                    ann_p95_ms=round(compute_percentile(ann_f_lats, 95), 3),
                                    speedup_p50=round(ex_f_p50 / ann_f_p50, 2) if ann_f_p50 > 0 else 0.0,
                                    starved_queries=count_starved_queries(ann_f, exact_f, 20),
                                    total_queries=len(queries),
                                    index_size_mb=size_mb,
                                    build_time_s=build_s,
                                    plan_node=plan_f,
                                )
                            )

                drop_hnsw_indexes(conn)

        if not keep_schema:
            print("Cleaning up isolated `ann_eval` schema...")
            with conn.transaction():
                conn.execute("DROP SCHEMA IF EXISTS ann_eval CASCADE")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown_report(summary)
    output_md.write_text(md_text, encoding="utf-8")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    print(f"Benchmark complete! Report saved to {output_md}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ANN Recall vs Exact Scan pgvector benchmark.")
    parser.add_argument("--num-meetings", type=int, default=250)
    parser.add_argument("--num-queries", type=int, default=50)
    parser.add_argument("--rebuild-corpus", action="store_true")
    parser.add_argument("--keep-schema", action="store_true")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_MD_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON_PATH)
    args = parser.parse_args()

    run_ann_evaluation(
        num_meetings=args.num_meetings,
        num_queries=args.num_queries,
        rebuild_corpus=args.rebuild_corpus,
        output_md=args.output_md,
        output_json=args.output_json,
        keep_schema=args.keep_schema,
    )


if __name__ == "__main__":
    main()
