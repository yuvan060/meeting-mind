"""Hierarchical Hybrid Search & Cross-Encoder Reranking Use Case (ADR-004)."""

import asyncio
from collections import Counter
from typing import Dict, List, Optional
from uuid import UUID

from meeting_mind.application.dto import SearchMeetingsInput, SearchMeetingsOutput
from meeting_mind.application.use_cases._gpu import GpuExecutor
from meeting_mind.domain.entities import SearchResult
from meeting_mind.domain.exceptions import EmbeddingError, ValidationError
from meeting_mind.domain.ports.embedder import DenseEmbedder, SparseEmbedder
from meeting_mind.domain.ports.fusion import ScoreFusionStrategy
from meeting_mind.domain.ports.repository import MeetingRepository
from meeting_mind.domain.ports.reranker import Reranker


class SearchMeetingsUseCase:
    """
    Orchestrates 1-Step Parallel Hierarchical Search + 4-Way RRF + Cross-Encoder Reranking:
    embed query once -> parallel Level-1 & Level-2 DB search -> RRF fuse -> rerank top-K -> cap diversity.
    """

    def __init__(
        self,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        repository: MeetingRepository,
        fusion: ScoreFusionStrategy,
        reranker: Reranker,
        gpu_semaphore: Optional[asyncio.Semaphore] = None,
    ) -> None:
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._repository = repository
        self._fusion = fusion
        self._reranker = reranker
        self._gpu = GpuExecutor(gpu_semaphore)

    async def execute(self, cmd: SearchMeetingsInput) -> SearchMeetingsOutput:
        query = cmd.query.strip()
        if not query:
            raise ValidationError("Search query cannot be empty.")
        if cmd.top_k <= 0:
            raise ValidationError("top_k must be positive.")
        if cmd.candidate_k < cmd.top_k:
            raise ValidationError("candidate_k must be >= top_k.")
        if cmd.max_chunks_per_meeting is not None and cmd.max_chunks_per_meeting <= 0:
            raise ValidationError("max_chunks_per_meeting must be positive when set.")

        # Embed query once and reuse across Level-1 & Level-2 retrieval
        query_dense = await self._gpu.run(self._dense_embedder.embed_query, query)
        query_sparse = await self._gpu.run(self._sparse_embedder.embed_query, query)

        meeting_hits, chunk_hits = await asyncio.gather(
            self._repository.search_meetings(
                user_id=cmd.user_id,
                query_text=query,
                dense_vector=query_dense,
                sparse_vector=query_sparse,
                filters=cmd.filters,
                branch_limit=cmd.branch_limit,
            ),
            self._repository.search_chunks(
                user_id=cmd.user_id,
                query_text=query,
                dense_vector=query_dense,
                sparse_vector=query_sparse,
                filters=cmd.filters,
                branch_limit=cmd.branch_limit,
            ),
        )

        if not chunk_hits:
            return SearchMeetingsOutput(query=query, total_candidates=0, results=())

        fused_chunks = self._fusion.fuse(chunk_hits=chunk_hits, meeting_hits=meeting_hits)
        top_candidates = fused_chunks[: cmd.candidate_k]

        candidate_texts = [fc.hit.chunk.full_text_for_embedding() for fc in top_candidates]
        rerank_scores = await self._gpu.run(self._reranker.rerank, query, candidate_texts)
        if len(rerank_scores) != len(top_candidates):
            raise EmbeddingError(
                f"Reranker score count mismatch: expected {len(top_candidates)}, got {len(rerank_scores)}."
            )

        scored_results: List[SearchResult] = []
        for fc, score in zip(top_candidates, rerank_scores):
            hit = fc.hit
            scored_results.append(
                SearchResult(
                    chunk=hit.chunk,
                    meeting_title=hit.meeting_title,
                    meeting_date=hit.meeting_date,
                    platform=hit.platform,
                    rrf_score=fc.rrf_score,
                    rerank_score=round(float(score), 6),
                    signal_ranks={
                        "dense": hit.dense_rank,
                        "sparse": hit.sparse_rank,
                        "keyword": hit.keyword_rank,
                        "meeting": fc.parent_meeting_rank,
                    },
                )
            )

        scored_results.sort(key=lambda r: (-r.rerank_score, -r.rrf_score))

        # Apply optional diversity cap so one meeting cannot saturate all result slots
        if cmd.max_chunks_per_meeting is None:
            final_results = scored_results[: cmd.top_k]
        else:
            per_meeting_counts: Dict[UUID, int] = Counter()
            final_results = []
            for res in scored_results:
                mid = res.chunk.meeting_id
                if per_meeting_counts[mid] >= cmd.max_chunks_per_meeting:
                    continue
                per_meeting_counts[mid] += 1
                final_results.append(res)
                if len(final_results) >= cmd.top_k:
                    break

        return SearchMeetingsOutput(
            query=query,
            total_candidates=len(chunk_hits),
            results=tuple(final_results),
        )
