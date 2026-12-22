"""
Isolated PostgreSQL Schema Manager (`ann_eval`) for HNSW Recall Benchmarks.

All benchmark tables and HNSW indexes live strictly inside the dedicated `ann_eval`
schema so production `public.meetings` and `public.chunks` tables remain untouched.
"""

import time
from typing import Iterable, Tuple

import psycopg
from psycopg import sql

from meeting_mind.domain.entities import SparseVector
from meeting_mind.infrastructure.persistence.postgres.sparse_codec import to_pgvector_sparse


ANN_SCHEMA = "ann_eval"
ANN_TABLE = "chunks"


def validate_modality(modality: str) -> str:
    if modality not in ("dense", "sparse"):
        raise ValueError(f"Unsupported HNSW modality: {modality!r}")
    return modality


def reset_ann_schema(conn: psycopg.Connection) -> str:
    """Create/reset `ann_eval.chunks`, register vector types, and return installed pgvector version."""
    with conn.transaction():
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(ANN_SCHEMA)))
        conn.execute(
            sql.SQL("DROP TABLE IF EXISTS {}.{} CASCADE").format(
                sql.Identifier(ANN_SCHEMA),
                sql.Identifier(ANN_TABLE),
            )
        )
        conn.execute(
            sql.SQL(
                """
                CREATE TABLE {}.{} (
                    chunk_id      UUID PRIMARY KEY,
                    user_id       UUID NOT NULL,
                    platform      TEXT NOT NULL,
                    primary_topic TEXT NOT NULL,
                    dense_vec     vector(1024) NOT NULL,
                    sparse_vec    sparsevec(30522) NOT NULL
                )
                """
            ).format(sql.Identifier(ANN_SCHEMA), sql.Identifier(ANN_TABLE))
        )
        row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    return str(row[0]) if row else "unknown"


def _run_autocommit(conn: psycopg.Connection, stmt: sql.Composable) -> None:
    """Execute maintenance statements (e.g., VACUUM ANALYZE) cleanly outside a transaction."""
    if not conn.autocommit:
        conn.commit()
    prev_autocommit = conn.autocommit
    conn.autocommit = True
    try:
        conn.execute(stmt)
    finally:
        conn.autocommit = prev_autocommit


def insert_ann_rows(
    conn: psycopg.Connection,
    rows: Iterable[Tuple[object, object, str, str, list[float], SparseVector]],
) -> None:
    """Bulk-insert vectorized mock chunks and run VACUUM ANALYZE for accurate planner stats."""
    insert_sql = sql.SQL(
        """
        INSERT INTO {}.{} (chunk_id, user_id, platform, primary_topic, dense_vec, sparse_vec)
        VALUES (%s, %s, %s, %s, %s::vector, %s::sparsevec)
        """
    ).format(sql.Identifier(ANN_SCHEMA), sql.Identifier(ANN_TABLE))

    payload = [
        (chunk_id, user_id, platform, topic, dense_vec, to_pgvector_sparse(sparse_vec))
        for chunk_id, user_id, platform, topic, dense_vec, sparse_vec in rows
    ]
    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(insert_sql, payload)

    _run_autocommit(
        conn,
        sql.SQL("VACUUM ANALYZE {}.{}").format(
            sql.Identifier(ANN_SCHEMA),
            sql.Identifier(ANN_TABLE),
        ),
    )


def drop_hnsw_indexes(conn: psycopg.Connection) -> None:
    """Drop benchmark HNSW indexes cleanly between parameter rounds."""
    with conn.transaction():
        conn.execute(sql.SQL("DROP INDEX IF EXISTS {}.idx_ann_hnsw_dense").format(sql.Identifier(ANN_SCHEMA)))
        conn.execute(sql.SQL("DROP INDEX IF EXISTS {}.idx_ann_hnsw_sparse").format(sql.Identifier(ANN_SCHEMA)))


def build_hnsw_index(
    conn: psycopg.Connection,
    modality: str,
    m: int,
    ef_construction: int,
) -> Tuple[float, float]:
    """
    Create one HNSW index on `ann_eval.chunks` and return (build_time_s, index_size_mb).
    Drops existing benchmark HNSW indexes first so modalities are measured independently.
    """
    validate_modality(modality)
    if m <= 0 or ef_construction <= 0:
        raise ValueError("m and ef_construction must be positive integers.")

    drop_hnsw_indexes(conn)

    if modality == "dense":
        idx_name = "idx_ann_hnsw_dense"
        col_name = "dense_vec"
        opclass = "vector_cosine_ops"
    else:
        idx_name = "idx_ann_hnsw_sparse"
        col_name = "sparse_vec"
        opclass = "sparsevec_ip_ops"

    create_stmt = sql.SQL(
        "CREATE INDEX {} ON {}.{} USING hnsw ({} {}) WITH (m = {}, ef_construction = {})"
    ).format(
        sql.Identifier(idx_name),
        sql.Identifier(ANN_SCHEMA),
        sql.Identifier(ANN_TABLE),
        sql.Identifier(col_name),
        sql.Identifier(opclass),
        sql.Literal(int(m)),
        sql.Literal(int(ef_construction)),
    )

    with conn.transaction():
        conn.execute("SET LOCAL maintenance_work_mem = '512MB'")
        t0 = time.perf_counter()
        conn.execute(create_stmt)
        build_time_s = time.perf_counter() - t0

    _run_autocommit(
        conn,
        sql.SQL("ANALYZE {}.{}").format(
            sql.Identifier(ANN_SCHEMA),
            sql.Identifier(ANN_TABLE),
        ),
    )

    qualified_idx = f"{ANN_SCHEMA}.{idx_name}"
    with conn.transaction():
        size_row = conn.execute("SELECT pg_relation_size(%s::regclass)", (qualified_idx,)).fetchone()
    size_mb = (float(size_row[0]) / (1024.0 * 1024.0)) if size_row else 0.0
    return round(build_time_s, 4), round(size_mb, 3)


def extract_plan_node(explain_json: object) -> str:
    """Walk PostgreSQL EXPLAIN JSON recursively to name the primary vector scan node."""
    if not isinstance(explain_json, list) or not explain_json:
        return "Unknown"
    root = explain_json[0].get("Plan", {})
    nodes: list[str] = []

    def _walk(node: dict) -> None:
        node_type = str(node.get("Node Type", ""))
        index_name = node.get("Index Name")
        if "hnsw" in str(index_name or "") or "Index" in node_type or "Seq Scan" in node_type:
            label = f"{node_type} ({index_name})" if index_name else node_type
            nodes.append(label)
        for child in node.get("Plans", []) or []:
            _walk(child)

    _walk(root)
    return " -> ".join(dict.fromkeys(nodes)) if nodes else str(root.get("Node Type", "Unknown"))
