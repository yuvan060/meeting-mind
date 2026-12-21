"""
Domain Entities and Value Objects.

Why dataclasses instead of Pydantic here?
The domain layer must stay 100% pure Python with zero dependencies on web frameworks,
validation libraries, ML libraries, or database drivers (Clean Architecture Dependency Rule).
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Tuple
from uuid import UUID, uuid4


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def compute_content_hash(title: str, raw_content: str) -> str:
    """Compute a deterministic SHA-256 hash for meeting idempotency per user."""
    normalized = f"{title.strip()}\n{raw_content.strip()}"
    return sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SparseVector:
    """
    Immutable Value Object representing a learned sparse vector (e.g., SPLADE).

    Why a Value Object?
    Isolates ML representations from PostgreSQL `sparsevec` string syntax ('{1:0.5}/30522').
    """

    weights: Mapping[int, float]
    dimensions: int = 30522

    def __post_init__(self) -> None:
        if self.dimensions <= 0:
            raise ValueError("SparseVector dimensions must be positive.")

        cleaned: Dict[int, float] = {}
        for token_id, weight in self.weights.items():
            if not (0 <= token_id < self.dimensions):
                raise ValueError(
                    f"Token index {token_id} out of bounds for dimensions={self.dimensions}."
                )
            if weight <= 0.0:
                raise ValueError(
                    f"SparseVector weights must be strictly positive (got {weight} for {token_id})."
                )
            cleaned[int(token_id)] = float(weight)

        # Freeze dictionary view so frozen dataclass cannot be mutated via dict reference
        object.__setattr__(self, "weights", MappingProxyType(cleaned))


@dataclass(frozen=True)
class Participant:
    """Normalized participant entity (Phase 1 contact -> Phase 2 optional linked_user_id)."""

    owner_user_id: UUID
    name: str
    email: Optional[str] = None
    linked_user_id: Optional[UUID] = None
    participant_id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        clean_name = self.name.strip()
        if not clean_name:
            raise ValueError("Participant name cannot be empty.")
        object.__setattr__(self, "name", clean_name)
        if self.email is not None:
            clean_email = self.email.strip()
            object.__setattr__(self, "email", clean_email or None)


@dataclass(frozen=True)
class Meeting:
    """Core Meeting aggregate root."""

    user_id: UUID
    title: str
    raw_content: str
    content_hash: str = ""
    description: Optional[str] = None
    platform: str = "unknown"
    meeting_date: datetime = field(default_factory=utc_now)
    participants: Tuple[Participant, ...] = ()
    tags: Tuple[str, ...] = ()
    meeting_id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        clean_title = self.title.strip()
        clean_content = self.raw_content.strip()
        if not clean_title:
            raise ValueError("Meeting title cannot be empty.")
        if not clean_content:
            raise ValueError("Meeting raw_content cannot be empty.")

        object.__setattr__(self, "title", clean_title)
        object.__setattr__(self, "raw_content", clean_content)
        if not self.content_hash.strip():
            object.__setattr__(
                self,
                "content_hash",
                compute_content_hash(clean_title, clean_content),
            )
        if self.description is not None:
            clean_desc = self.description.strip()
            object.__setattr__(self, "description", clean_desc or None)

    def summary_text_for_embedding(self) -> str:
        """
        Build Level-1 meeting representation from title, description, participants, and tags.
        Length-bounded downstream by TokenCounter before hitting the 512-token model limit.
        """
        parts = [self.title]
        if self.description:
            parts.append(self.description)
        if self.participants:
            names = ", ".join(p.name for p in self.participants)
            parts.append(f"Participants: {names}")
        if self.tags:
            parts.append(f"Tags: {', '.join(self.tags)}")
        return ". ".join(parts).strip()


@dataclass(frozen=True)
class ChunkDraft:
    """
    Pure text segment output by ChunkingStrategy before persistence/tenancy metadata is attached.

    Why separate ChunkDraft from MeetingChunk?
    Single Responsibility Principle: text splitters do not need to know about meeting_id or user_id.
    """

    content: str
    chunk_index: int
    section_title: Optional[str] = None

    def __post_init__(self) -> None:
        clean_content = self.content.strip()
        if not clean_content:
            raise ValueError("ChunkDraft content cannot be empty.")
        if self.chunk_index < 0:
            raise ValueError("chunk_index must be non-negative.")
        object.__setattr__(self, "content", clean_content)


@dataclass(frozen=True)
class MeetingChunk:
    """Persisted/enriched logical segment belonging to a Meeting."""

    meeting_id: UUID
    user_id: UUID
    content: str
    chunk_index: int
    section_title: Optional[str] = None
    context_prefix: Optional[str] = None
    enrichment_mode: str = "fallback"
    chunk_id: UUID = field(default_factory=uuid4)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        clean_content = self.content.strip()
        if not clean_content:
            raise ValueError("MeetingChunk content cannot be empty.")
        if self.chunk_index < 0:
            raise ValueError("chunk_index must be non-negative.")
        if self.enrichment_mode not in ("gemini", "fallback"):
            raise ValueError(
                f"enrichment_mode must be 'gemini' or 'fallback', got '{self.enrichment_mode}'."
            )
        object.__setattr__(self, "content", clean_content)

    def with_enrichment(self, prefix: str, mode: str) -> "MeetingChunk":
        """Return an immutable copy enriched with a contextual prefix and provenance mode."""
        return MeetingChunk(
            meeting_id=self.meeting_id,
            user_id=self.user_id,
            content=self.content,
            chunk_index=self.chunk_index,
            section_title=self.section_title,
            context_prefix=prefix.strip() or None,
            enrichment_mode=mode,
            chunk_id=self.chunk_id,
            created_at=self.created_at,
        )

    def full_text_for_embedding(self) -> str:
        """Combine contextual framing with raw chunk content for embedding and reranking."""
        if self.context_prefix:
            return f"{self.context_prefix.strip()}\n{self.content}".strip()
        return self.content


@dataclass(frozen=True)
class IndexedMeeting:
    """Composition pairing a Meeting entity with its Level-1 hybrid vectors."""

    meeting: Meeting
    dense_vector: Tuple[float, ...]
    sparse_vector: SparseVector


@dataclass(frozen=True)
class IndexedChunk:
    """Composition pairing a MeetingChunk entity with its Level-2 hybrid vectors."""

    chunk: MeetingChunk
    dense_vector: Tuple[float, ...]
    sparse_vector: SparseVector


@dataclass(frozen=True)
class SearchFilter:
    """Optional structured filters applied across meeting & chunk retrieval."""

    platform: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    participants: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MeetingSignalHit:
    """Level-1 retrieval hit carrying per-branch ranks from PostgreSQL CTEs."""

    meeting_id: UUID
    title: str
    meeting_date: datetime
    platform: str
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


@dataclass(frozen=True)
class ChunkSignalHit:
    """Level-2 retrieval hit carrying per-branch ranks from PostgreSQL CTEs."""

    chunk: MeetingChunk
    meeting_title: str
    meeting_date: datetime
    platform: str
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    keyword_rank: Optional[int] = None


@dataclass(frozen=True)
class FusedChunk:
    """Intermediate output of ScoreFusionStrategy before cross-encoder reranking."""

    hit: ChunkSignalHit
    parent_meeting_rank: Optional[int]
    rrf_score: float


@dataclass(frozen=True)
class SearchResult:
    """Final ranked search result delivered to Use Case callers."""

    chunk: MeetingChunk
    meeting_title: str
    meeting_date: datetime
    platform: str
    rrf_score: float
    rerank_score: float
    signal_ranks: Mapping[str, Optional[int]]
