from datetime import datetime, timezone
from typing import List, Optional
from uuid import UUID, uuid4
from pydantic import BaseModel, ConfigDict, Field

def get_utc_now() -> datetime:
    return datetime.now(timezone.utc)

class ChunkBase(BaseModel):
    section_title: Optional[str] = Field(None, description="Section heading under which this chunk falls")
    content: str = Field(..., description="The main text content of the chunk")
    context_prefix: Optional[str] = Field(None, description="Contextual summary prepended by LLM (Contextual Retrieval)")
    chunk_index: int = Field(..., description="Zero-based ordering index of this chunk within the meeting")

class ChunkCreate(ChunkBase):
    pass

class Chunk(ChunkBase):
    chunk_id: UUID = Field(default_factory=uuid4)
    meeting_id: UUID
    user_id: Optional[UUID] = None
    created_at: datetime = Field(default_factory=get_utc_now)

    model_config = ConfigDict(from_attributes=True)

class MeetingBase(BaseModel):
    title: str = Field(..., description="Meeting title or subject")
    description: Optional[str] = Field(None, description="High-level meeting overview/description")
    platform: str = Field("unknown", description="Meeting platform: gmeet, zoom, teams, unknown")
    meeting_date: Optional[datetime] = Field(default_factory=get_utc_now, description="When the meeting occurred")
    participants: List[str] = Field(default_factory=list, description="List of participant names/emails")
    tags: List[str] = Field(default_factory=list, description="Categorization tags e.g. sprint, architecture, 1-on-1")

class MeetingIngestRequest(MeetingBase):
    raw_content: str = Field(..., description="Full text summary or notes of the meeting to be parsed and chunked")

class Meeting(MeetingBase):
    meeting_id: UUID = Field(default_factory=uuid4)
    user_id: Optional[UUID] = None
    created_at: datetime = Field(default_factory=get_utc_now)
    chunks: List[Chunk] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)
