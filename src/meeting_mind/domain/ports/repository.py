"""Repository Port (Repository Pattern)."""

from abc import ABC, abstractmethod
from typing import List, Optional
from uuid import UUID

from meeting_mind.domain.entities import (
    ChunkSignalHit,
    IndexedChunk,
    IndexedMeeting,
    Meeting,
    MeetingSignalHit,
    SearchFilter,
    SparseVector,
)


class MeetingRepository(ABC):
    """
    Persistence contract for Meetings, Participants, and Chunks.

    All methods enforce explicit `user_id: UUID` tenant scoping (ADR-003).
    """

    @abstractmethod
    async def find_by_content_hash(
        self,
        user_id: UUID,
        content_hash: str,
    ) -> Optional[Meeting]:
        """Return an existing Meeting matching `(user_id, content_hash)` for idempotency."""

    @abstractmethod
    async def count_chunks(self, user_id: UUID, meeting_id: UUID) -> int:
        """Return the number of stored chunks for a meeting owned by `user_id`."""

    @abstractmethod
    async def save_meeting(
        self,
        indexed_meeting: IndexedMeeting,
        indexed_chunks: List[IndexedChunk],
    ) -> None:
        """
        Atomically persist a meeting, normalized participants, and indexed chunks.
        Raises DuplicateMeetingError if `(user_id, content_hash)` already exists.
        """

    @abstractmethod
    async def get_meeting(
        self,
        user_id: UUID,
        meeting_id: UUID,
    ) -> Optional[Meeting]:
        """Retrieve a single meeting owned by `user_id`, or None if not found."""

    @abstractmethod
    async def list_meetings(
        self,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Meeting]:
        """List meetings owned by `user_id` ordered by meeting_date descending."""

    @abstractmethod
    async def delete_meeting(
        self,
        user_id: UUID,
        meeting_id: UUID,
    ) -> bool:
        """Delete a meeting owned by `user_id` (cascading chunks & links). Return True if deleted."""

    @abstractmethod
    async def search_meetings(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[MeetingSignalHit]:
        """Level-1 search returning per-signal ranks across meeting metadata."""

    @abstractmethod
    async def search_chunks(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[ChunkSignalHit]:
        """Level-2 search returning per-signal ranks across chunk vectors & text."""
