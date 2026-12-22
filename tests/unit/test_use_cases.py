"""Unit tests for Application Use Cases using pure in-memory fake ports (zero DB/GPU)."""

from datetime import datetime, timezone
from typing import Dict, List, Optional
from uuid import UUID, uuid4
import pytest

from meeting_mind.application.dto import (
    IngestMeetingInput,
    ParticipantInput,
    SearchMeetingsInput,
)
from meeting_mind.application.services.fusion import FourWayRRFFusion
from meeting_mind.application.use_cases.ingest_meeting import IngestMeetingUseCase
from meeting_mind.application.use_cases.manage_meetings import ManageMeetingsUseCase
from meeting_mind.application.use_cases.search_meetings import SearchMeetingsUseCase
from meeting_mind.domain.entities import (
    ChunkDraft,
    ChunkSignalHit,
    IndexedChunk,
    IndexedMeeting,
    Meeting,
    MeetingChunk,
    MeetingSignalHit,
    SearchFilter,
    SparseVector,
)
from meeting_mind.domain.exceptions import DuplicateMeetingError, EmptyContentError, ValidationError
from meeting_mind.domain.ports.chunker import ChunkingStrategy
from meeting_mind.domain.ports.embedder import DenseEmbedder, SparseEmbedder
from meeting_mind.domain.ports.enricher import ContextEnricher
from meeting_mind.domain.ports.repository import MeetingRepository
from meeting_mind.domain.ports.reranker import Reranker
from meeting_mind.domain.ports.token_counter import TokenCounter


class FakeTokenCounter(TokenCounter):
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        words = text.split()
        return " ".join(words[:max_tokens])

    def split_by_tokens(self, text: str, max_tokens: int) -> List[str]:
        clean = text.strip()
        if not clean or max_tokens <= 0:
            return []
        if " " not in clean:
            step = max(1, max_tokens * 4)
            return [clean[i : i + step] for i in range(0, len(clean), step)]
        words = clean.split()
        return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]


class FakeChunker(ChunkingStrategy):
    def __init__(self, empty: bool = False) -> None:
        self.empty = empty

    def chunk(self, raw_content: str) -> List[ChunkDraft]:
        if self.empty:
            return []
        return [
            ChunkDraft(section_title="Decisions", content="We picked OAuth2 PKCE.", chunk_index=0),
            ChunkDraft(section_title="Actions", content="Bob implements PKCE by Friday.", chunk_index=1),
        ]


class FakeEnricher(ContextEnricher):
    def enrich(self, meeting: Meeting, chunks: List[MeetingChunk]) -> List[MeetingChunk]:
        return [
            c.with_enrichment(f"Meeting '{meeting.title}', section {c.section_title}.", mode="fallback")
            for c in chunks
        ]


class FakeDenseEmbedder(DenseEmbedder):
    def __init__(self) -> None:
        self.query_calls = 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1] * 4 for _ in texts]

    def embed_query(self, query: str) -> List[float]:
        self.query_calls += 1
        return [0.1] * 4


class FakeSparseEmbedder(SparseEmbedder):
    def embed_documents(self, texts: List[str]) -> List[SparseVector]:
        return [SparseVector(weights={1: 1.5}) for _ in texts]

    def embed_query(self, query: str) -> SparseVector:
        return SparseVector(weights={1: 1.5})


class FakeReranker(Reranker):
    def __init__(self, scores_by_substring: Optional[Dict[str, float]] = None) -> None:
        self.calls = 0
        self.scores_by_substring = scores_by_substring or {}

    def rerank(self, query: str, candidate_texts: List[str]) -> List[float]:
        self.calls += 1
        out = []
        for text in candidate_texts:
            matched = 0.2
            for substr, score in self.scores_by_substring.items():
                if substr in text:
                    matched = score
                    break
            out.append(matched)
        return out


class InMemoryMeetingRepository(MeetingRepository):
    def __init__(self) -> None:
        self.meetings: Dict[UUID, IndexedMeeting] = {}
        self.chunks: List[IndexedChunk] = []

    async def find_by_content_hash(self, user_id: UUID, content_hash: str) -> Optional[Meeting]:
        for im in self.meetings.values():
            if im.meeting.user_id == user_id and im.meeting.content_hash == content_hash:
                return im.meeting
        return None

    async def count_chunks(self, user_id: UUID, meeting_id: UUID) -> int:
        return sum(1 for c in self.chunks if c.chunk.user_id == user_id and c.chunk.meeting_id == meeting_id)

    async def save_meeting(
        self,
        indexed_meeting: IndexedMeeting,
        indexed_chunks: List[IndexedChunk],
    ) -> None:
        for im in self.meetings.values():
            if (
                im.meeting.user_id == indexed_meeting.meeting.user_id
                and im.meeting.content_hash == indexed_meeting.meeting.content_hash
            ):
                raise DuplicateMeetingError("Duplicate content hash")
        self.meetings[indexed_meeting.meeting.meeting_id] = indexed_meeting
        self.chunks.extend(indexed_chunks)

    async def get_meeting(self, user_id: UUID, meeting_id: UUID) -> Optional[Meeting]:
        im = self.meetings.get(meeting_id)
        if im and im.meeting.user_id == user_id:
            return im.meeting
        return None

    async def list_meetings(self, user_id: UUID, limit: int = 20, offset: int = 0) -> List[Meeting]:
        user_meetings = [
            im.meeting for im in self.meetings.values() if im.meeting.user_id == user_id
        ]
        user_meetings.sort(key=lambda m: m.meeting_date, reverse=True)
        return user_meetings[offset : offset + limit]

    async def delete_meeting(self, user_id: UUID, meeting_id: UUID) -> bool:
        im = self.meetings.get(meeting_id)
        if not im or im.meeting.user_id != user_id:
            return False
        del self.meetings[meeting_id]
        self.chunks = [c for c in self.chunks if c.chunk.meeting_id != meeting_id]
        return True

    async def search_meetings(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[MeetingSignalHit]:
        hits = []
        for idx, im in enumerate(self.meetings.values(), start=1):
            if im.meeting.user_id != user_id:
                continue
            hits.append(
                MeetingSignalHit(
                    meeting_id=im.meeting.meeting_id,
                    title=im.meeting.title,
                    meeting_date=im.meeting.meeting_date,
                    platform=im.meeting.platform,
                    dense_rank=idx,
                    sparse_rank=idx,
                    keyword_rank=idx,
                )
            )
        return hits

    async def search_chunks(
        self,
        user_id: UUID,
        query_text: str,
        dense_vector: List[float],
        sparse_vector: SparseVector,
        filters: Optional[SearchFilter] = None,
        branch_limit: int = 60,
    ) -> List[ChunkSignalHit]:
        hits = []
        for idx, ic in enumerate(self.chunks, start=1):
            if ic.chunk.user_id != user_id:
                continue
            im = self.meetings[ic.chunk.meeting_id]
            hits.append(
                ChunkSignalHit(
                    chunk=ic.chunk,
                    meeting_title=im.meeting.title,
                    meeting_date=im.meeting.meeting_date,
                    platform=im.meeting.platform,
                    dense_rank=idx,
                    sparse_rank=idx,
                    keyword_rank=idx,
                )
            )
        return hits


@pytest.mark.asyncio
async def test_ingest_meeting_is_idempotent_and_persists_chunks():
    repo = InMemoryMeetingRepository()
    use_case = IngestMeetingUseCase(
        chunker=FakeChunker(),
        enricher=FakeEnricher(),
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        token_counter=FakeTokenCounter(),
        repository=repo,
    )
    uid = uuid4()
    cmd = IngestMeetingInput(
        user_id=uid,
        title="Auth Sync",
        raw_content="We picked OAuth2 PKCE.",
        participants=(ParticipantInput(name="Alice"),),
        tags=("auth",),
    )

    first = await use_case.execute(cmd)
    assert first.duplicate is False
    assert first.chunk_count == 2
    assert len(repo.chunks) == 2

    # Second identical upload returns existing meeting with actual stored chunk_count
    second = await use_case.execute(cmd)
    assert second.duplicate is True
    assert second.meeting.meeting_id == first.meeting.meeting_id
    assert second.chunk_count == 2
    assert len(repo.chunks) == 2


@pytest.mark.asyncio
async def test_ingest_handles_concurrent_unique_violation_race_idempotently():
    repo = InMemoryMeetingRepository()
    existing_meeting = Meeting(user_id=uuid4(), title="Race Sync", raw_content="Same content")
    await repo.save_meeting(
        IndexedMeeting(existing_meeting, (0.1,), SparseVector({1: 1.0})),
        [IndexedChunk(MeetingChunk(existing_meeting.meeting_id, existing_meeting.user_id, "C0", 0), (0.1,), SparseVector({1: 1.0}))],
    )

    # Simulate race: pre-check misses, then save_meeting raises DuplicateMeetingError
    original_find = repo.find_by_content_hash
    call_counter = {"n": 0}

    async def racing_find(user_id: UUID, content_hash: str):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return None
        return await original_find(user_id, content_hash)

    repo.find_by_content_hash = racing_find  # type: ignore[method-assign]

    use_case = IngestMeetingUseCase(
        chunker=FakeChunker(),
        enricher=FakeEnricher(),
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        token_counter=FakeTokenCounter(),
        repository=repo,
    )
    out = await use_case.execute(
        IngestMeetingInput(
            user_id=existing_meeting.user_id,
            title="Race Sync",
            raw_content="Same content",
        )
    )
    assert out.duplicate is True
    assert out.meeting.meeting_id == existing_meeting.meeting_id
    assert out.chunk_count == 1


@pytest.mark.asyncio
async def test_ingest_validation_errors():
    repo = InMemoryMeetingRepository()
    use_case = IngestMeetingUseCase(
        chunker=FakeChunker(empty=True),
        enricher=FakeEnricher(),
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        token_counter=FakeTokenCounter(),
        repository=repo,
    )
    uid = uuid4()

    with pytest.raises(ValidationError):
        await use_case.execute(IngestMeetingInput(user_id=uid, title="  ", raw_content="abc"))

    with pytest.raises(EmptyContentError):
        await use_case.execute(IngestMeetingInput(user_id=uid, title="Ok", raw_content="abc"))


@pytest.mark.asyncio
async def test_search_meetings_reranks_and_applies_diversity_cap():
    repo = InMemoryMeetingRepository()
    uid = uuid4()
    now = datetime.now(timezone.utc)

    m1 = Meeting(user_id=uid, title="Auth Sync", raw_content="content 1", meeting_date=now)
    m2 = Meeting(user_id=uid, title="Security Review", raw_content="content 2", meeting_date=now)
    await repo.save_meeting(
        IndexedMeeting(m1, (0.1,), SparseVector({1: 1.0})),
        [
            IndexedChunk(MeetingChunk(m1.meeting_id, uid, "First auth note", 0), (0.1,), SparseVector({1: 1.0})),
            IndexedChunk(MeetingChunk(m1.meeting_id, uid, "Second auth note", 1), (0.1,), SparseVector({1: 1.0})),
        ],
    )
    await repo.save_meeting(
        IndexedMeeting(m2, (0.1,), SparseVector({1: 1.0})),
        [
            IndexedChunk(MeetingChunk(m2.meeting_id, uid, "Followup OAuth note", 0), (0.1,), SparseVector({1: 1.0})),
        ],
    )

    dense = FakeDenseEmbedder()
    reranker = FakeReranker({"First auth": 0.95, "Second auth": 0.90, "Followup OAuth": 0.80})
    search_uc = SearchMeetingsUseCase(
        dense_embedder=dense,
        sparse_embedder=FakeSparseEmbedder(),
        repository=repo,
        fusion=FourWayRRFFusion(),
        reranker=reranker,
    )

    # With max_chunks_per_meeting=1, top_k=2 must include 1 from m1 and 1 from m2
    out = await search_uc.execute(
        SearchMeetingsInput(
            user_id=uid,
            query="OAuth note",
            top_k=2,
            candidate_k=5,
            max_chunks_per_meeting=1,
        )
    )
    assert dense.query_calls == 1
    assert reranker.calls == 1
    assert len(out.results) == 2
    assert {r.chunk.meeting_id for r in out.results} == {m1.meeting_id, m2.meeting_id}
    assert out.results[0].rerank_score == 0.95


@pytest.mark.asyncio
async def test_search_empty_repository_skips_reranker():
    repo = InMemoryMeetingRepository()
    reranker = FakeReranker()
    search_uc = SearchMeetingsUseCase(
        dense_embedder=FakeDenseEmbedder(),
        sparse_embedder=FakeSparseEmbedder(),
        repository=repo,
        fusion=FourWayRRFFusion(),
        reranker=reranker,
    )

    out = await search_uc.execute(SearchMeetingsInput(user_id=uuid4(), query="anything"))
    assert out.total_candidates == 0
    assert out.results == ()
    assert reranker.calls == 0


@pytest.mark.asyncio
async def test_manage_meetings_crud_and_tenant_isolation():
    repo = InMemoryMeetingRepository()
    uid1, uid2 = uuid4(), uuid4()
    m1 = Meeting(user_id=uid1, title="User 1 Meeting", raw_content="Notes")
    await repo.save_meeting(IndexedMeeting(m1, (0.1,), SparseVector({1: 1.0})), [])

    manage = ManageMeetingsUseCase(repository=repo)
    assert await manage.get_meeting(uid1, m1.meeting_id) is not None
    assert await manage.get_meeting(uid2, m1.meeting_id) is None  # cross-tenant blocked
    assert len(await manage.list_meetings(uid1)) == 1
    assert await manage.delete_meeting(uid2, m1.meeting_id) is False
    assert await manage.delete_meeting(uid1, m1.meeting_id) is True
    assert await manage.get_meeting(uid1, m1.meeting_id) is None
