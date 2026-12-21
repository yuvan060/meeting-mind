"""Application Data Transfer Objects (DTOs)."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Tuple
from uuid import UUID

from meeting_mind.domain.entities import Meeting, SearchFilter, SearchResult, utc_now


@dataclass(frozen=True)
class ParticipantInput:
    """Input representation of a meeting participant."""

    name: str
    email: Optional[str] = None


@dataclass(frozen=True)
class IngestMeetingInput:
    """Input DTO for IngestMeetingUseCase."""

    user_id: UUID
    title: str
    raw_content: str
    description: Optional[str] = None
    platform: str = "unknown"
    meeting_date: datetime = field(default_factory=utc_now)
    participants: Tuple[ParticipantInput, ...] = ()
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class IngestMeetingOutput:
    """Output DTO for IngestMeetingUseCase."""

    meeting: Meeting
    chunk_count: int
    duplicate: bool = False


@dataclass(frozen=True)
class SearchMeetingsInput:
    """Input DTO for SearchMeetingsUseCase."""

    user_id: UUID
    query: str
    top_k: int = 5
    candidate_k: int = 20
    branch_limit: int = 60
    max_chunks_per_meeting: Optional[int] = None
    filters: Optional[SearchFilter] = None


@dataclass(frozen=True)
class SearchMeetingsOutput:
    """Output DTO for SearchMeetingsUseCase."""

    query: str
    total_candidates: int
    results: Tuple[SearchResult, ...]
