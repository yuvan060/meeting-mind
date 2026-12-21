"""Context Enrichment Port (Strategy / Fallback Pattern)."""

from abc import ABC, abstractmethod
from typing import List

from meeting_mind.domain.entities import Meeting, MeetingChunk


class ContextEnricher(ABC):
    """Contract for adding global meeting framing (`context_prefix`) to chunks."""

    @abstractmethod
    def enrich(self, meeting: Meeting, chunks: List[MeetingChunk]) -> List[MeetingChunk]:
        """
        Return chunks enriched with contextual framing prefixes and `enrichment_mode`.
        Implementations must respect the configured prefix token budget.
        """
