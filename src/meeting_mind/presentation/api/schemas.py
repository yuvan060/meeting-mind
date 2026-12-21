"""Pydantic v2 HTTP boundary schemas (isolated to Presentation layer)."""

from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class ParticipantPayload(BaseModel):
    name: str = Field(..., min_length=1)
    email: Optional[str] = None


class MeetingIngestHttpRequest(BaseModel):
    title: str = Field(..., min_length=1, description="Meeting title or subject")
    raw_content: str = Field(..., min_length=1, description="Full meeting summary or notes")
    description: Optional[str] = Field(None, description="High-level meeting overview")
    platform: str = Field("unknown", description="gmeet | zoom | teams | unknown")
    meeting_date: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    participants: List[ParticipantPayload] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)


class MeetingHttpResponse(BaseModel):
    meeting_id: UUID
    user_id: UUID
    title: str
    description: Optional[str] = None
    platform: str
    meeting_date: datetime
    participants: List[ParticipantPayload]
    tags: List[str]
    created_at: datetime


class MeetingIngestHttpResponse(BaseModel):
    meeting: MeetingHttpResponse
    chunk_count: int
    duplicate: bool


class SearchFilterPayload(BaseModel):
    platform: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    participants: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)


class SearchHttpRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=100)
    branch_limit: int = Field(60, ge=10, le=200)
    max_chunks_per_meeting: Optional[int] = Field(None, ge=1, le=20)
    filters: Optional[SearchFilterPayload] = None


class SearchResultHttpItem(BaseModel):
    chunk_id: UUID
    meeting_id: UUID
    meeting_title: str
    meeting_date: datetime
    platform: str
    section_title: Optional[str] = None
    context_prefix: Optional[str] = None
    enrichment_mode: str
    content: str
    rrf_score: float
    rerank_score: float
    signal_ranks: Dict[str, Optional[int]]


class SearchHttpResponse(BaseModel):
    query: str
    total_candidates: int
    results: List[SearchResultHttpItem]
