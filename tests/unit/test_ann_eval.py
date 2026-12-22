"""Pure unit tests for the ANN Recall vs Exact Scan benchmark modules (no DB or GPU required)."""

from dataclasses import dataclass
from uuid import UUID, uuid5

import pytest

from eval.ann.corpus_generator import (
    EVAL_TENANTS,
    NAMESPACE_EVAL,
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
from eval.ann.schema_manager import extract_plan_node, validate_modality


@dataclass
class _StubDraft:
    section_title: str
    content: str
    chunk_index: int


class _StubSectionChunker:
    """Fast deterministic chunker splitting on `## ` headings without HuggingFace."""

    def chunk(self, raw_content: str):
        blocks = [b.strip() for b in raw_content.split("\n## ") if b.strip()]
        drafts = []
        for idx, block in enumerate(blocks):
            title = block.splitlines()[0].lstrip("# ").strip() or "General"
            drafts.append(_StubDraft(section_title=title, content=block, chunk_index=idx))
        return drafts


def test_corpus_generator_produces_1500_chunks_with_skewed_tenants():
    meetings = generate_synthetic_meetings(num_meetings=250, seed=42)
    assert len(meetings) == 250

    chunks = build_chunk_records(meetings, chunker=_StubSectionChunker())
    assert len(chunks) == 1750  # H1 header + 6 H2 sections per meeting
    assert len({c.chunk_id for c in chunks}) == 1750

    # Verify intentional selectivity skew exists (5% smallest tenant vs 50% largest)
    counts = {uid: sum(1 for c in chunks if c.user_id == uid) for _, uid, _ in EVAL_TENANTS}
    smallest_uid = EVAL_TENANTS[0][1]
    largest_uid = EVAL_TENANTS[-1][1]
    assert counts[smallest_uid] < counts[largest_uid]
    assert 30 <= counts[smallest_uid] <= 160

    queries = generate_benchmark_queries(max_queries=50)
    assert len(queries) == 50
    assert len({q.query_id for q in queries}) == 50


def test_ann_recall_percentiles_and_starvation_metrics():
    u = [uuid5(NAMESPACE_EVAL, str(i)) for i in range(6)]
    exact = [u[0], u[1], u[2], u[3], u[4]]
    approx_partial = [u[0], u[2], u[5], u[3]]  # hits 3 of top-4 when k=4; 3 of top-5 when k=5

    assert compute_recall_at_k(approx_partial, exact, k=4) == pytest.approx(0.75)
    assert compute_recall_at_k(approx_partial, exact, k=5) == pytest.approx(0.6)
    assert compute_recall_at_k([], [], k=5) == 1.0
    assert compute_recall_at_k([], exact, k=5) == 0.0

    with pytest.raises(ValueError):
        compute_recall_at_k(approx_partial, exact, k=0)

    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 0.0) == pytest.approx(10.0)
    assert compute_percentile([], 50.0) == 0.0

    starved = count_starved_queries(
        approx_lists=[[u[0], u[1]], [u[0], u[1], u[2]]],
        exact_lists=[[u[0], u[1], u[2]], [u[0], u[1], u[2]]],
        k=3,
    )
    assert starved == 1


def test_schema_helpers_and_markdown_report_rendering():
    assert validate_modality("dense") == "dense"
    assert validate_modality("sparse") == "sparse"
    with pytest.raises(ValueError):
        validate_modality("bm25")

    sample_explain = [
        {
            "Plan": {
                "Node Type": "Limit",
                "Plans": [{"Node Type": "Index Scan", "Index Name": "idx_ann_hnsw_dense"}],
            }
        }
    ]
    assert extract_plan_node(sample_explain) == "Index Scan (idx_ann_hnsw_dense)"

    summary = AnnBenchmarkSummary(
        num_chunks=1500,
        num_queries=50,
        pgvector_version="0.8.6",
        build_stats=[IndexBuildStat("dense", 16, 64, 1.23, 8.4)],
        sweep_rows=[
            AnnSweepRow(
                modality="dense",
                mode="hnsw_forced",
                filter_label="unfiltered",
                m=16,
                ef_construction=64,
                ef_search=40,
                iterative_scan="off",
                k=20,
                recall_mean=0.985,
                recall_min=0.9,
                exact_p50_ms=4.2,
                exact_p95_ms=5.8,
                ann_p50_ms=1.1,
                ann_p95_ms=1.6,
                speedup_p50=3.82,
                starved_queries=0,
                total_queries=50,
                index_size_mb=8.4,
                build_time_s=1.23,
                plan_node="Index Scan (idx_ann_hnsw_dense)",
            )
        ],
    )
    md = render_markdown_report(summary)
    assert "# ANN Recall vs. Exact Scan Benchmark Report" in md
    assert "0.9850" in md
    assert "Index Scan (idx_ann_hnsw_dense)" in md
    assert "HNSW_ITERATIVE_SCAN = relaxed_order" in md


@pytest.mark.asyncio
async def test_postgres_repository_applies_hnsw_gucs_and_single_key_inner_cte():
    from contextlib import asynccontextmanager
    from uuid import uuid4

    from meeting_mind.domain.entities import SparseVector
    from meeting_mind.infrastructure.config import Settings
    from meeting_mind.infrastructure.persistence.postgres.repository import PostgresMeetingRepository

    assert Settings().HNSW_EF_SEARCH == 80
    assert Settings().HNSW_ITERATIVE_SCAN == "relaxed_order"

    executed_sql = []

    class _FakeCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, sql, params=None):
            executed_sql.append((str(sql), params))

        async def fetchall(self):
            return []

    class _FakeConn:
        @asynccontextmanager
        async def transaction(self):
            yield

        def cursor(self):
            return _FakeCursor()

    class _FakePool:
        @asynccontextmanager
        async def connection(self):
            yield _FakeConn()

    with pytest.raises(ValueError):
        PostgresMeetingRepository(pool=_FakePool(), hnsw_ef_search=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PostgresMeetingRepository(pool=_FakePool(), hnsw_iterative_scan="invalid")  # type: ignore[arg-type]

    repo = PostgresMeetingRepository(pool=_FakePool())  # type: ignore[arg-type]
    uid = uuid4()
    await repo.search_chunks(
        user_id=uid,
        query_text="OAuth2 PKCE",
        dense_vector=[0.1, 0.2],
        sparse_vector=SparseVector(weights={1: 1.0}, dimensions=30522),
        branch_limit=60,
    )

    statements = [s for s, _ in executed_sql]
    assert "SET LOCAL hnsw.ef_search = 80" in statements
    assert "SET LOCAL hnsw.iterative_scan = 'relaxed_order'" in statements

    # When branch_limit exceeds configured HNSW_EF_SEARCH, repository raises ef_search automatically
    executed_sql.clear()
    await repo.search_meetings(
        user_id=uid,
        query_text="OAuth2 PKCE",
        dense_vector=[0.1, 0.2],
        sparse_vector=SparseVector(weights={1: 1.0}, dimensions=30522),
        branch_limit=120,
    )
    statements_high_limit = [s for s, _ in executed_sql]
    assert "SET LOCAL hnsw.ef_search = 120" in statements_high_limit

    search_sql = statements_high_limit[-1]
    assert "dense_raw AS (" in search_sql
    assert "sparse_raw AS (" in search_sql
    assert "ORDER BY m.dense_vec <=> %(dense_vec)s::vector ASC\n                LIMIT %(branch_limit)s" in search_sql
