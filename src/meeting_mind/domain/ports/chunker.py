"""Chunking Strategy Port (Strategy + Composite Patterns)."""

from abc import ABC, abstractmethod
from typing import List

from meeting_mind.domain.entities import ChunkDraft


class ChunkingStrategy(ABC):
    """
    Contract for splitting raw meeting text into ordered ChunkDraft segments.

    Pure text transformation: knows nothing about user_id or database IDs.
    """

    @abstractmethod
    def chunk(self, raw_content: str) -> List[ChunkDraft]:
        """Split raw meeting content into ordered ChunkDraft items."""
