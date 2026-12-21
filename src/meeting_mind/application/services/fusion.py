"""
4-Way Reciprocal Rank Fusion (ADR-004).

Combines incompatible retrieval signal scales (cosine [0, 1], SPLADE [0, 25+],
ts_rank_cd [0, ~1]) using rank positions rather than raw numerical scores.
"""

from typing import Dict, List, Optional
from uuid import UUID

from meeting_mind.domain.entities import (
    ChunkSignalHit,
    FusedChunk,
    MeetingSignalHit,
)
from meeting_mind.domain.ports.fusion import ScoreFusionStrategy


class FourWayRRFFusion(ScoreFusionStrategy):
    """
    1. Level-1: Rank meetings purely from metadata signals (3-way RRF) to avoid circular MaxP.
    2. Level-2: Fuse chunk dense_rank, sparse_rank, keyword_rank, plus inherited parent_meeting_rank.
    """

    def __init__(
        self,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        keyword_weight: float = 0.7,
        meeting_weight: float = 0.4,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.keyword_weight = keyword_weight
        self.meeting_weight = meeting_weight

    def _rrf_term(self, rank: Optional[int], weight: float) -> float:
        if rank is None or rank <= 0 or weight <= 0.0:
            return 0.0
        return weight / (self.rrf_k + rank)

    def _rank_meetings(self, meeting_hits: List[MeetingSignalHit]) -> Dict[UUID, int]:
        """Compute 3-way RRF ranks across Level-1 meeting hits."""
        scored_meetings = []
        for hit in meeting_hits:
            score = (
                self._rrf_term(hit.dense_rank, self.dense_weight)
                + self._rrf_term(hit.sparse_rank, self.sparse_weight)
                + self._rrf_term(hit.keyword_rank, self.keyword_weight)
            )
            if score > 0.0:
                scored_meetings.append((score, str(hit.meeting_id), hit.meeting_id))

        # Sort descending by score; deterministic tie-break by UUID string
        scored_meetings.sort(key=lambda item: (-item[0], item[1]))
        return {meeting_id: idx for idx, (_, _, meeting_id) in enumerate(scored_meetings, start=1)}

    def fuse(
        self,
        chunk_hits: List[ChunkSignalHit],
        meeting_hits: List[MeetingSignalHit],
    ) -> List[FusedChunk]:
        if not chunk_hits:
            return []

        parent_ranks = self._rank_meetings(meeting_hits)
        fused: List[FusedChunk] = []

        for hit in chunk_hits:
            parent_rank = parent_ranks.get(hit.chunk.meeting_id)
            rrf_score = (
                self._rrf_term(hit.dense_rank, self.dense_weight)
                + self._rrf_term(hit.sparse_rank, self.sparse_weight)
                + self._rrf_term(hit.keyword_rank, self.keyword_weight)
                + self._rrf_term(parent_rank, self.meeting_weight)
            )
            fused.append(
                FusedChunk(
                    hit=hit,
                    parent_meeting_rank=parent_rank,
                    rrf_score=round(rrf_score, 8),
                )
            )

        fused.sort(key=lambda fc: (-fc.rrf_score, str(fc.hit.chunk.chunk_id)))
        return fused
