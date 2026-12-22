"""
Pure-Python Metrics, Statistics & Report Formatting for ANN Recall Benchmarks.

All functions in this module are pure math with zero DB or GPU side effects so
they can be thoroughly unit tested.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence
from uuid import UUID


def compute_recall_at_k(
    approx_ids: Sequence[UUID],
    exact_ids: Sequence[UUID],
    k: int,
) -> float:
    """
    Compute Recall@K between an ANN result list and Exact Scan ground truth:
      Recall@K = |approx[:k] ∩ exact[:k]| / min(k, len(exact[:k]))
    Returns 1.0 if both exact and approx top-K are empty (no false starvation).
    """
    if k <= 0:
        raise ValueError("k must be positive.")

    exact_top = list(dict.fromkeys(exact_ids))[:k]
    approx_top = list(dict.fromkeys(approx_ids))[:k]

    if not exact_top:
        return 1.0 if not approx_top else 0.0

    overlap = len(set(approx_top) & set(exact_top))
    return overlap / len(exact_top)


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute interpolated percentile in [0, 100] cleanly."""
    if not values:
        return 0.0
    if not (0.0 <= pct <= 100.0):
        raise ValueError("pct must lie within [0.0, 100.0].")

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def count_starved_queries(
    approx_lists: Sequence[Sequence[UUID]],
    exact_lists: Sequence[Sequence[UUID]],
    k: int,
) -> int:
    """
    Count queries where ANN returned fewer candidates than Exact Scan (typically
    caused by post-filtering with `hnsw.iterative_scan = 'off'`).
    """
    if k <= 0:
        raise ValueError("k must be positive.")
    starved = 0
    for approx, exact in zip(approx_lists, exact_lists):
        expected = min(k, len(exact))
        if len(approx) < expected:
            starved += 1
    return starved


@dataclass(frozen=True)
class AnnSweepRow:
    modality: str                      # "dense" | "sparse"
    mode: str                          # "hnsw_forced" | "planner_auto" | "filtered_hnsw"
    filter_label: str                  # "unfiltered" | "tenant_5pct" | "tenant_15pct" | "tenant_50pct" | "platform_teams"
    m: int
    ef_construction: int
    ef_search: int
    iterative_scan: str                # "off" | "relaxed_order" | "strict_order"
    k: int
    recall_mean: float
    recall_min: float
    exact_p50_ms: float
    exact_p95_ms: float
    ann_p50_ms: float
    ann_p95_ms: float
    speedup_p50: float
    starved_queries: int
    total_queries: int
    index_size_mb: float
    build_time_s: float
    plan_node: str


@dataclass(frozen=True)
class IndexBuildStat:
    modality: str
    m: int
    ef_construction: int
    build_time_s: float
    index_size_mb: float


@dataclass
class AnnBenchmarkSummary:
    num_chunks: int
    num_queries: int
    pgvector_version: str
    build_stats: List[IndexBuildStat] = field(default_factory=list)
    sweep_rows: List[AnnSweepRow] = field(default_factory=list)


def render_markdown_report(summary: AnnBenchmarkSummary) -> str:
    """Render build stats, unfiltered (m, ef_construction) x ef_search x K, and filtered iterative_scan tables."""
    lines: List[str] = [
        "# ANN Recall vs. Exact Scan Benchmark Report (`pgvector` HNSW)",
        "",
        f"- **Corpus Size**: `{summary.num_chunks}` real chunks (`CompositeMeetingChunker` + GTX 1650 `BF16` embeddings)",
        f"- **Query Set**: `{summary.num_queries}` queries (`bge-large-en-v1.5` 1024-d dense + `SPLADE` 30,522-d sparse)",
        f"- **PostgreSQL Extension**: `pgvector v{summary.pgvector_version}` (isolated schema `ann_eval`)",
        "",
        "---",
        "",
        "## 1. Index Build Cost & Footprint (`(m, ef_construction)`)",
        "",
        "| Modality | `m` | `ef_construction` | Build Time (s) | Index Size (MB) |",
        "|---|---:|---:|---:|---:|",
    ]

    for b in summary.build_stats:
        lines.append(
            f"| {b.modality} | {b.m} | {b.ef_construction} | {b.build_time_s:.3f} | {b.index_size_mb:.2f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Unfiltered HNSW Parameter Sweep (Forced HNSW Index vs Exact Seq Scan)",
            "",
            "| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Min Recall@K | Exact p50 (ms) | HNSW p50 (ms) | Plan Node |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    unfiltered = [r for r in summary.sweep_rows if r.mode == "hnsw_forced" and r.filter_label == "unfiltered"]
    for r in unfiltered:
        lines.append(
            f"| {r.modality} | {r.m} | {r.ef_construction} | {r.ef_search} | {r.k} | "
            f"{r.recall_mean:.4f} | {r.recall_min:.4f} | {r.exact_p50_ms:.2f} | {r.ann_p50_ms:.2f} | `{r.plan_node}` |"
        )

    planner_rows = [r for r in summary.sweep_rows if r.mode == "planner_auto"]
    if planner_rows:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Natural PostgreSQL Planner Audit (Without `enable_seqscan = off`)",
                "",
                "| Modality | `m` | `ef_con` | `ef_search` | `K` | Mean Recall@K | Latency p50 (ms) | Planner Chosen Node |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for r in planner_rows:
            lines.append(
                f"| {r.modality} | {r.m} | {r.ef_construction} | {r.ef_search} | {r.k} | "
                f"{r.recall_mean:.4f} | {r.ann_p50_ms:.2f} | `{r.plan_node}` |"
            )

    filtered_rows = [r for r in summary.sweep_rows if r.mode == "filtered_hnsw"]
    if filtered_rows:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Filtered Multi-Tenant Selectivity & `hnsw.iterative_scan` (`pgvector 0.8.6`)",
                "",
                "| Modality | Filter | `m`/`ef_con` | `ef_search` | `iterative_scan` | `K` | Mean Recall@K | Starved Queries | HNSW p50 (ms) | Plan Node |",
                "|---|---|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for r in filtered_rows:
            lines.append(
                f"| {r.modality} | `{r.filter_label}` | `{r.m}/{r.ef_construction}` | {r.ef_search} | "
                f"`{r.iterative_scan}` | {r.k} | {r.recall_mean:.4f} | "
                f"{r.starved_queries}/{r.total_queries} | {r.ann_p50_ms:.2f} | `{r.plan_node}` |"
            )

    lines.append("")
    return "\n".join(lines)
