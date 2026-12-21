"""Score Fusion Port (Strategy Pattern)."""

from abc import ABC, abstractmethod
from typing import List

from meeting_mind.domain.entities import (
    ChunkSignalHit,
    FusedChunk,
    MeetingSignalHit,
)


class ScoreFusionStrategy(ABC):
    """
    Contract for fusing Level-1 meeting hits and Level-2 chunk signal hits.

    Why separate chunk_hits and meeting_hits?
    Allows Python strategies (e.g., 4-Way RRF, Normalized Weighted Sum, or Beta MaxP)
    to operate cleanly on independent per-retriever ranks without SQL coupling.
    """

    @abstractmethod
    def fuse(
        self,
        chunk_hits: List[ChunkSignalHit],
        meeting_hits: List[MeetingSignalHit],
    ) -> List[FusedChunk]:
        """Fuse signals and return FusedChunk candidates sorted descending by rrf_score."""
