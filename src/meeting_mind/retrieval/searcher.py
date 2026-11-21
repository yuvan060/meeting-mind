"""
Hierarchical Hybrid Retrieval & Reranking Engine (ADR-004, ADR-005)

Pipeline:
1. Multi-modal Query Embedding (Dense bge-large + Sparse SPLADE)
2. Coarse Search: Meetings table (dense + sparse + full-text) -> Matched Meeting IDs & Scores
3. Fine Search: Chunks table (dense + sparse + full-text)
4. Score Fusion: Boost chunk score if its parent meeting matched the query
5. Candidate Selection: Top candidate_k chunks
6. Joint Cross-Attention Reranking: bge-reranker-v2-m3 re-scores the top candidates
"""

import logging
from typing import Dict, List, Optional
from uuid import UUID

from meeting_mind.db.connection import db
from meeting_mind.embedding.dense import DenseEmbedder
from meeting_mind.embedding.sparse import SparseEmbedder
from meeting_mind.models.search import ScoredChunk, SearchQuery, SearchResponse
from meeting_mind.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

class HybridSearcher:
    def __init__(
        self,
        dense_embedder: Optional[DenseEmbedder] = None,
        sparse_embedder: Optional[SparseEmbedder] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ):
        self.dense_embedder = dense_embedder or DenseEmbedder()
        self.sparse_embedder = sparse_embedder or SparseEmbedder()
        self.reranker = reranker or CrossEncoderReranker()

    async def search(self, query_params: SearchQuery) -> SearchResponse:
        query = query_params.query

        # Step 1: Embed Query
        logger.info(f"Embedding query: '{query}'")
        dense_vec = self.dense_embedder.embed_query(query)
        sparse_vec = self.sparse_embedder.embed_query(query)

        # Step 2: Coarse Search on Meetings Table (Level 1)
        meeting_scores = await self._search_meetings(
            query=query,
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            user_id=query_params.filter_user_id
        )

        # Step 3: Global Fine Search on Chunks Table (Level 2)
        candidate_chunks = await self._search_chunks(
            query=query,
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            user_id=query_params.filter_user_id,
            limit=query_params.candidate_k
        )

        # Step 4: Score Fusion & Meeting Boosting
        boosted_candidates: List[ScoredChunk] = []
        for chunk in candidate_chunks:
            # Check if parent meeting has a boost score
            parent_meeting_score = meeting_scores.get(chunk.meeting_id, 0.0)
            boost = parent_meeting_score * query_params.meeting_boost_weight
            final_initial_score = chunk.initial_score + boost

            chunk.initial_score = round(final_initial_score, 4)
            chunk.metadata["parent_meeting_boost"] = round(boost, 4)
            boosted_candidates.append(chunk)

        # Sort candidates by initial fused score descending
        boosted_candidates.sort(key=lambda x: x.initial_score, reverse=True)
        top_candidates = boosted_candidates[: query_params.candidate_k]

        if not top_candidates:
            return SearchResponse(query=query, total_candidates=0, results=[])

        # Step 5: Cross-Encoder Reranking
        # We pass full text: context_prefix + content for maximum semantic cross-attention
        texts_to_rerank = [
            f"{c.context_prefix or ''} {c.content}".strip()
            for c in top_candidates
        ]

        logger.info(f"Reranking top {len(top_candidates)} candidates with Cross-Encoder...")
        rerank_scores = self.reranker.rerank(query=query, candidates=texts_to_rerank)

        for chunk, r_score in zip(top_candidates, rerank_scores):
            chunk.rerank_score = round(r_score, 4)

        # Step 6: Final Ordering by Cross-Encoder Score
        top_candidates.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
        final_results = top_candidates[: query_params.top_k]

        return SearchResponse(
            query=query,
            total_candidates=len(candidate_chunks),
            results=final_results
        )

    async def _search_meetings(
        self,
        query: str,
        dense_vec: List[float],
        sparse_vec: str,
        user_id: Optional[UUID] = None,
        limit: int = 10
    ) -> Dict[UUID, float]:
        """
        Retrieves top relevant meetings using dense + sparse + keyword fusion.
        Returns a mapping of {meeting_id: normalized_score}.
        """
        sql = """
            SELECT 
                meeting_id,
                (
                    0.5 * (1 - (dense_vec <=> %s::vector)) +
                    0.3 * (-1 * (sparse_vec <#> %s::sparsevec)) +
                    0.2 * ts_rank_cd(desc_tsv, plainto_tsquery('english', %s))
                ) AS score
            FROM meetings
            WHERE (%s::uuid IS NULL OR user_id = %s::uuid)
              AND dense_vec IS NOT NULL
            ORDER BY score DESC
            LIMIT %s;
        """
        meeting_scores: Dict[UUID, float] = {}
        try:
            async with db.get_connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (dense_vec, sparse_vec, query, user_id, user_id, limit))
                    rows = await cur.fetchall()
                    for row in rows:
                        meeting_scores[row["meeting_id"]] = max(0.0, float(row["score"] or 0.0))
        except Exception as e:
            logger.warning(f"Meeting-level search fallback notice: {e}")

        return meeting_scores

    async def _search_chunks(
        self,
        query: str,
        dense_vec: List[float],
        sparse_vec: str,
        user_id: Optional[UUID] = None,
        limit: int = 30
    ) -> List[ScoredChunk]:
        """
        Retrieves candidate chunks using hybrid dense + sparse + keyword search.
        """
        sql = """
            SELECT 
                c.chunk_id,
                c.meeting_id,
                m.title AS meeting_title,
                c.section_title,
                c.content,
                c.context_prefix,
                (
                    0.5 * (1 - (c.dense_vec <=> %s::vector)) +
                    0.3 * (-1 * (c.sparse_vec <#> %s::sparsevec)) +
                    0.2 * ts_rank_cd(c.content_tsv, plainto_tsquery('english', %s))
                ) AS base_score
            FROM chunks c
            JOIN meetings m ON c.meeting_id = m.meeting_id
            WHERE (%s::uuid IS NULL OR c.user_id = %s::uuid)
              AND c.dense_vec IS NOT NULL
            ORDER BY base_score DESC
            LIMIT %s;
        """
        candidates: List[ScoredChunk] = []
        try:
            async with db.get_connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute(sql, (dense_vec, sparse_vec, query, user_id, user_id, limit))
                    rows = await cur.fetchall()
                    for r in rows:
                        candidates.append(
                            ScoredChunk(
                                chunk_id=r["chunk_id"],
                                meeting_id=r["meeting_id"],
                                meeting_title=r["meeting_title"],
                                section_title=r["section_title"],
                                content=r["content"],
                                context_prefix=r["context_prefix"],
                                initial_score=max(0.0, float(r["base_score"] or 0.0))
                            )
                        )
        except Exception as e:
            logger.error(f"Error querying candidate chunks: {e}")

        return candidates
