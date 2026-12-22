"""
PostgreSQL + pgvector Repository Adapter (ADR-003, ADR-004, ADR-005).

Implements:
- Atomic transactional writes (meetings + 3NF participants + chunks)
- Concurrency-safe idempotent deduplication via (user_id, content_hash)
- Tenant-isolated CRUD (get, list, delete, count_chunks)
- Index-eligible 3-CTE search (Dense + non-zero Sparse + OR Keyword)
"""

from collections import defaultdict
import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

import psycopg

from meeting_mind.domain.entities import (
    ChunkSignalHit,
    IndexedChunk,
    IndexedMeeting,
    Meeting,
    MeetingChunk,
    MeetingSignalHit,
    Participant,
    SearchFilter,
    SparseVector,
)
from meeting_mind.domain.exceptions import DuplicateMeetingError, StorageError
from meeting_mind.domain.ports.repository import MeetingRepository
from meeting_mind.infrastructure.persistence.postgres.pool import PostgresPool
from meeting_mind.infrastructure.persistence.postgres.sparse_codec import to_pgvector_sparse

logger = logging.getLogger(__name__)


class PostgresMeetingRepository(MeetingRepository):
    """Concrete MeetingRepository backed by PostgreSQL 16 + pgvector."""

    VALID_ITERATIVE_MODES = ("off", "relaxed_order", "strict_order")

    def __init__(
        self,
        pool: PostgresPool,
        hnsw_ef_search: int = 80,
        hnsw_iterative_scan: str = "relaxed_order",
    ) -> None:
        if hnsw_ef_search < 1:
            raise ValueError("hnsw_ef_search must be >= 1.")
        if hnsw_iterative_scan not in self.VALID_ITERATIVE_MODES:
            raise ValueError(
                f"Invalid hnsw_iterative_scan={hnsw_iterative_scan!r}; expected one of {self.VALID_ITERATIVE_MODES}."
            )
        self._pool = pool
        self._hnsw_ef_search = int(hnsw_ef_search)
        self._hnsw_iterative_scan = hnsw_iterative_scan

    async def _apply_hnsw_session_params(
        self,
        cur: psycopg.AsyncCursor[Any],
        branch_limit: int,
    ) -> None:
        # Ensure ef_search always exceeds branch_limit so sparse/dense K=60 avoids tail collapse,
        # and enable relaxed_order iterative scans so filtered tenant queries do not starve ([ADR-007]).
        eff_ef_search = max(self._hnsw_ef_search, int(branch_limit))
        await cur.execute(f"SET LOCAL hnsw.ef_search = {eff_ef_search}")
        await cur.execute(f"SET LOCAL hnsw.iterative_scan = '{self._hnsw_iterative_scan}'")

    def _build_meeting_filters(
        self,
        filters: Optional[SearchFilter],
        params: Dict[str, Any],
        alias: str = "m",
    ) -> Tuple[str, bool]:
        if filters is None:
            return "", False

        clauses: List[str] = []
        if filters.platform:
            params["filter_platform"] = filters.platform
            clauses.append(f"AND {alias}.platform = %(filter_platform)s")
        if filters.date_from:
            params["filter_date_from"] = filters.date_from
            clauses.append(f"AND {alias}.meeting_date >= %(filter_date_from)s")
        if filters.date_to:
            params["filter_date_to"] = filters.date_to
            clauses.append(f"AND {alias}.meeting_date <= %(filter_date_to)s")
        if filters.tags:
            params["filter_tags"] = list(filters.tags)
            clauses.append(f"AND {alias}.tags && %(filter_tags)s::text[]")
        if filters.participants:
            params["filter_participants"] = [p.lower() for p in filters.participants]
            clauses.append(
                f"AND EXISTS ("
                f"SELECT 1 FROM meeting_participants mp "
                f"JOIN participants p ON mp.participant_id = p.participant_id "
                f"WHERE mp.meeting_id = {alias}.meeting_id "
                f"AND p.owner_user_id = %(user_id)s "
                f"AND lower(p.name) = ANY(%(filter_participants)s::text[])"
                f")"
            )
        return "\n          ".join(clauses), bool(clauses)

    async def _load_participants(
        self,
        conn: psycopg.AsyncConnection,
        meeting_ids: List[UUID],
    ) -> Dict[UUID, Tuple[Participant, ...]]:
        if not meeting_ids:
            return {}
        sql = """
            SELECT mp.meeting_id, p.participant_id, p.owner_user_id, p.name, p.email, p.linked_user_id
            FROM meeting_participants mp
            JOIN participants p ON mp.participant_id = p.participant_id
            WHERE mp.meeting_id = ANY(%s)
            ORDER BY p.name ASC;
        """
        grouped: Dict[UUID, List[Participant]] = defaultdict(list)
        async with conn.cursor() as cur:
            await cur.execute(sql, (meeting_ids,))
            rows = await cur.fetchall()
            for r in rows:
                grouped[r["meeting_id"]].append(
                    Participant(
                        participant_id=r["participant_id"],
                        owner_user_id=r["owner_user_id"],
                        name=r["name"],
                        email=r["email"],
                        linked_user_id=r["linked_user_id"],
                    )
                )
        return {mid: tuple(plist) for mid, plist in grouped.items()}

    def _row_to_meeting(
        self,
        row: Dict[str, Any],
        participants: Tuple[Participant, ...],
    ) -> Meeting:
        return Meeting(
            meeting_id=row["meeting_id"],
            user_id=row["user_id"],
            title=row["title"],
            description=row["description"],
            raw_content=row["raw_content"],
            content_hash=row["content_hash"],
            platform=row["platform"],
            meeting_date=row["meeting_date"],
            participants=participants,
            tags=tuple(row["tags"] or ()),
            created_at=row["created_at"],
        )

    async def find_by_content_hash(
        self,
        user_id: UUID,
        content_hash: str,
    ) -> Optional[Meeting]:
        sql = """
            SELECT meeting_id, user_id, title, description, raw_content, content_hash,
                   platform, meeting_date, tags, created_at
            FROM meetings
            WHERE user_id = %s AND content_hash = %s
            LIMIT 1;
        """
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (user_id, content_hash))
                    row = await cur.fetchone()
                if not row:
                    return None
                pmap = await self._load_participants(conn, [row["meeting_id"]])
                return self._row_to_meeting(row, pmap.get(row["meeting_id"], ()))
        except Exception as exc:
            raise StorageError(f"Failed checking content hash: {exc}") from exc

    async def count_chunks(self, user_id: UUID, meeting_id: UUID) -> int:
        sql = "SELECT COUNT(*) AS cnt FROM chunks WHERE user_id = %s AND meeting_id = %s;"
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (user_id, meeting_id))
                    row = await cur.fetchone()
                    return int(row["cnt"]) if row else 0
        except Exception as exc:
            raise StorageError(f"Failed counting chunks for meeting {meeting_id}: {exc}") from exc

    async def save_meeting(
        self,
        indexed_meeting: IndexedMeeting,
        indexed_chunks: List[IndexedChunk],
    ) -> None:
        m = indexed_meeting.meeting
        participant_names = " ".join(p.name for p in m.participants)
        metadata_text = " ".join(
            part for part in (m.title, m.description or "", participant_names, " ".join(m.tags)) if part
        )

        insert_meeting_sql = """
            INSERT INTO meetings (
                meeting_id, user_id, title, description, raw_content, content_hash,
                platform, meeting_date, tags, dense_vec, sparse_vec, metadata_tsv, created_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s::vector, %s::sparsevec, to_tsvector('english', %s), %s
            );
        """
        upsert_participant_sql = """
            INSERT INTO participants (participant_id, owner_user_id, name, email, linked_user_id)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (owner_user_id, lower(name))
            DO UPDATE SET email = COALESCE(EXCLUDED.email, participants.email)
            RETURNING participant_id;
        """
        link_participant_sql = """
            INSERT INTO meeting_participants (meeting_id, participant_id)
            VALUES (%s, %s)
            ON CONFLICT DO NOTHING;
        """
        insert_chunk_sql = """
            INSERT INTO chunks (
                chunk_id, meeting_id, user_id, section_title, content, context_prefix,
                enrichment_mode, chunk_index, dense_vec, sparse_vec, created_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s::vector, %s::sparsevec, %s
            );
        """

        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await cur.execute(
                            insert_meeting_sql,
                            (
                                m.meeting_id,
                                m.user_id,
                                m.title,
                                m.description,
                                m.raw_content,
                                m.content_hash,
                                m.platform,
                                m.meeting_date,
                                list(m.tags),
                                list(indexed_meeting.dense_vector),
                                to_pgvector_sparse(indexed_meeting.sparse_vector),
                                metadata_text,
                                m.created_at,
                            ),
                        )

                        for p in m.participants:
                            await cur.execute(
                                upsert_participant_sql,
                                (p.participant_id, p.owner_user_id, p.name, p.email, p.linked_user_id),
                            )
                            res = await cur.fetchone()
                            resolved_pid = res["participant_id"]
                            await cur.execute(link_participant_sql, (m.meeting_id, resolved_pid))

                        if indexed_chunks:
                            chunk_rows = [
                                (
                                    ic.chunk.chunk_id,
                                    ic.chunk.meeting_id,
                                    ic.chunk.user_id,
                                    ic.chunk.section_title,
                                    ic.chunk.content,
                                    ic.chunk.context_prefix,
                                    ic.chunk.enrichment_mode,
                                    ic.chunk.chunk_index,
                                    list(ic.dense_vector),
                                    to_pgvector_sparse(ic.sparse_vector),
                                    ic.chunk.created_at,
                                )
                                for ic in indexed_chunks
                            ]
                            await cur.executemany(insert_chunk_sql, chunk_rows)
        except psycopg.errors.UniqueViolation as exc:
            # Handle race condition on (user_id, content_hash) idempotently ([HIGH-6])
            constraint = getattr(getattr(exc, "diag", None), "constraint_name", "") or ""
            if "content_hash" in constraint or "meetings_user_id_content_hash_key" in str(exc):
                raise DuplicateMeetingError(
                    f"Duplicate meeting for content_hash={m.content_hash}"
                ) from exc
            raise StorageError(f"Unique constraint violation saving meeting '{m.title}': {exc}") from exc
        except Exception as exc:
            raise StorageError(f"Failed saving meeting '{m.title}': {exc}") from exc

    async def get_meeting(self, user_id: UUID, meeting_id: UUID) -> Optional[Meeting]:
        sql = """
            SELECT meeting_id, user_id, title, description, raw_content, content_hash,
                   platform, meeting_date, tags, created_at
            FROM meetings
            WHERE user_id = %s AND meeting_id = %s
            LIMIT 1;
        """
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (user_id, meeting_id))
                    row = await cur.fetchone()
                if not row:
                    return None
                pmap = await self._load_participants(conn, [meeting_id])
                return self._row_to_meeting(row, pmap.get(meeting_id, ()))
        except Exception as exc:
            raise StorageError(f"Failed retrieving meeting {meeting_id}: {exc}") from exc

    async def list_meetings(
        self,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Meeting]:
        sql = """
            SELECT meeting_id, user_id, title, description, raw_content, content_hash,
                   platform, meeting_date, tags, created_at
            FROM meetings
            WHERE user_id = %s
            ORDER BY meeting_date DESC, created_at DESC
            LIMIT %s OFFSET %s;
        """
        try:
            async with self._pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (user_id, limit, offset))
                    rows = await cur.fetchall()
                if not rows:
                    return []
                mids = [r["meeting_id"] for r in rows]
                pmap = await self._load_participants(conn, mids)
                return [self._row_to_meeting(r, pmap.get(r["meeting_id"], ())) for r in rows]
        except Exception as exc:
            raise StorageError(f"Failed listing meetings: {exc}") from exc

    async def delete_meeting(self, user_id: UUID, meeting_id: UUID) -> bool:
        sql = "DELETE FROM meetings WHERE user_id = %s AND meeting_id = %s;"
        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await cur.execute(sql, (user_id, meeting_id))
                        return cur.rowcount > 0
        except Exception as exc:
            raise StorageError(f"Failed deleting meeting {meeting_id}: {exc}") from exc

    async def search_meetings(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[MeetingSignalHit]:
        params: Dict[str, Any] = {
            "user_id": user_id,
            "query_text": query_text,
            "dense_vec": list(dense_vector),
            "sparse_vec": to_pgvector_sparse(sparse_vector),
            "has_sparse": bool(sparse_vector.weights),
            "branch_limit": branch_limit,
        }
        filter_sql, _ = self._build_meeting_filters(filters, params, alias="m")

        # Each branch scans meetings directly (no multi-referenced materialized CTE) so GIN/HNSW stay eligible ([HIGH-7])
        sql = f"""
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | '), '')::tsquery AS tsq
            ),
            dense_raw AS (
                SELECT m.meeting_id,
                       (m.dense_vec <=> %(dense_vec)s::vector) AS dist
                FROM meetings m
                WHERE m.user_id = %(user_id)s
                  AND m.dense_vec IS NOT NULL
                  {filter_sql}
                ORDER BY m.dense_vec <=> %(dense_vec)s::vector ASC
                LIMIT %(branch_limit)s
            ),
            dense_hits AS (
                SELECT meeting_id,
                       ROW_NUMBER() OVER (ORDER BY dist ASC, meeting_id ASC) AS dense_rank
                FROM dense_raw
            ),
            sparse_raw AS (
                SELECT m.meeting_id,
                       (m.sparse_vec <#> %(sparse_vec)s::sparsevec) AS dist
                FROM meetings m
                WHERE %(has_sparse)s
                  AND m.user_id = %(user_id)s
                  AND m.sparse_vec IS NOT NULL
                  AND (m.sparse_vec <#> %(sparse_vec)s::sparsevec) < 0
                  {filter_sql}
                ORDER BY m.sparse_vec <#> %(sparse_vec)s::sparsevec ASC
                LIMIT %(branch_limit)s
            ),
            sparse_hits AS (
                SELECT meeting_id,
                       ROW_NUMBER() OVER (ORDER BY dist ASC, meeting_id ASC) AS sparse_rank
                FROM sparse_raw
            ),
            keyword_hits AS (
                SELECT m.meeting_id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(m.metadata_tsv, q.tsq, 32) DESC, m.meeting_id ASC
                       ) AS keyword_rank
                FROM meetings m, q
                WHERE q.tsq IS NOT NULL
                  AND m.user_id = %(user_id)s
                  AND m.metadata_tsv @@ q.tsq
                  {filter_sql}
                ORDER BY ts_rank_cd(m.metadata_tsv, q.tsq, 32) DESC, m.meeting_id ASC
                LIMIT %(branch_limit)s
            ),
            unioned_ids AS (
                SELECT meeting_id FROM dense_hits
                UNION
                SELECT meeting_id FROM sparse_hits
                UNION
                SELECT meeting_id FROM keyword_hits
            )
            SELECT m.meeting_id, m.title, m.meeting_date, m.platform,
                   d.dense_rank, s.sparse_rank, k.keyword_rank
            FROM unioned_ids u
            JOIN meetings m ON u.meeting_id = m.meeting_id
            LEFT JOIN dense_hits d ON u.meeting_id = d.meeting_id
            LEFT JOIN sparse_hits s ON u.meeting_id = s.meeting_id
            LEFT JOIN keyword_hits k ON u.meeting_id = k.meeting_id;
        """

        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await self._apply_hnsw_session_params(cur, branch_limit)
                        await cur.execute(sql, params)
                        rows = await cur.fetchall()
            return [
                MeetingSignalHit(
                    meeting_id=r["meeting_id"],
                    title=r["title"],
                    meeting_date=r["meeting_date"],
                    platform=r["platform"],
                    dense_rank=r["dense_rank"],
                    sparse_rank=r["sparse_rank"],
                    keyword_rank=r["keyword_rank"],
                )
                for r in rows
            ]
        except Exception as exc:
            raise StorageError(f"Level-1 meeting search failed: {exc}") from exc

    async def search_chunks(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[ChunkSignalHit]:
        params: Dict[str, Any] = {
            "user_id": user_id,
            "query_text": query_text,
            "dense_vec": list(dense_vector),
            "sparse_vec": to_pgvector_sparse(sparse_vector),
            "has_sparse": bool(sparse_vector.weights),
            "branch_limit": branch_limit,
        }
        filter_sql, has_meeting_filters = self._build_meeting_filters(filters, params, alias="m")
        meeting_join = "JOIN meetings m ON c.meeting_id = m.meeting_id" if has_meeting_filters else ""

        # Direct branch queries over `chunks` preserve GIN & future HNSW index eligibility ([HIGH-7])
        sql = f"""
            WITH q AS (
                SELECT NULLIF(replace(plainto_tsquery('english', %(query_text)s)::text, ' & ', ' | '), '')::tsquery AS tsq
            ),
            dense_raw AS (
                SELECT c.chunk_id,
                       (c.dense_vec <=> %(dense_vec)s::vector) AS dist
                FROM chunks c
                {meeting_join}
                WHERE c.user_id = %(user_id)s
                  AND c.dense_vec IS NOT NULL
                  {filter_sql}
                ORDER BY c.dense_vec <=> %(dense_vec)s::vector ASC
                LIMIT %(branch_limit)s
            ),
            dense_hits AS (
                SELECT chunk_id,
                       ROW_NUMBER() OVER (ORDER BY dist ASC, chunk_id ASC) AS dense_rank
                FROM dense_raw
            ),
            sparse_raw AS (
                SELECT c.chunk_id,
                       (c.sparse_vec <#> %(sparse_vec)s::sparsevec) AS dist
                FROM chunks c
                {meeting_join}
                WHERE %(has_sparse)s
                  AND c.user_id = %(user_id)s
                  AND c.sparse_vec IS NOT NULL
                  AND (c.sparse_vec <#> %(sparse_vec)s::sparsevec) < 0
                  {filter_sql}
                ORDER BY c.sparse_vec <#> %(sparse_vec)s::sparsevec ASC
                LIMIT %(branch_limit)s
            ),
            sparse_hits AS (
                SELECT chunk_id,
                       ROW_NUMBER() OVER (ORDER BY dist ASC, chunk_id ASC) AS sparse_rank
                FROM sparse_raw
            ),
            keyword_hits AS (
                SELECT c.chunk_id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(c.content_tsv, q.tsq, 32) DESC, c.chunk_id ASC
                       ) AS keyword_rank
                FROM chunks c
                {meeting_join}
                CROSS JOIN q
                WHERE q.tsq IS NOT NULL
                  AND c.user_id = %(user_id)s
                  AND c.content_tsv @@ q.tsq
                  {filter_sql}
                ORDER BY ts_rank_cd(c.content_tsv, q.tsq, 32) DESC, c.chunk_id ASC
                LIMIT %(branch_limit)s
            ),
            unioned_ids AS (
                SELECT chunk_id FROM dense_hits
                UNION
                SELECT chunk_id FROM sparse_hits
                UNION
                SELECT chunk_id FROM keyword_hits
            )
            SELECT c.chunk_id, c.meeting_id, c.user_id, c.section_title, c.content,
                   c.context_prefix, c.enrichment_mode, c.chunk_index, c.created_at,
                   m.title AS meeting_title, m.meeting_date, m.platform,
                   d.dense_rank, s.sparse_rank, k.keyword_rank
            FROM unioned_ids u
            JOIN chunks c ON u.chunk_id = c.chunk_id
            JOIN meetings m ON c.meeting_id = m.meeting_id
            LEFT JOIN dense_hits d ON u.chunk_id = d.chunk_id
            LEFT JOIN sparse_hits s ON u.chunk_id = s.chunk_id
            LEFT JOIN keyword_hits k ON u.chunk_id = k.chunk_id;
        """

        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        await self._apply_hnsw_session_params(cur, branch_limit)
                        await cur.execute(sql, params)
                        rows = await cur.fetchall()
            return [
                ChunkSignalHit(
                    chunk=MeetingChunk(
                        chunk_id=r["chunk_id"],
                        meeting_id=r["meeting_id"],
                        user_id=r["user_id"],
                        section_title=r["section_title"],
                        content=r["content"],
                        context_prefix=r["context_prefix"],
                        enrichment_mode=r["enrichment_mode"],
                        chunk_index=r["chunk_index"],
                        created_at=r["created_at"],
                    ),
                    meeting_title=r["meeting_title"],
                    meeting_date=r["meeting_date"],
                    platform=r["platform"],
                    dense_rank=r["dense_rank"],
                    sparse_rank=r["sparse_rank"],
                    keyword_rank=r["keyword_rank"],
                )
                for r in rows
            ]
        except Exception as exc:
            raise StorageError(f"Level-2 chunk search failed: {exc}") from exc
