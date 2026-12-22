"""Meeting Ingestion Use Case (ADR-001, ADR-002, ADR-003)."""

import asyncio
from typing import List, Optional

from meeting_mind.application.dto import IngestMeetingInput, IngestMeetingOutput
from meeting_mind.application.use_cases._gpu import GpuExecutor
from meeting_mind.domain.entities import (
    IndexedChunk,
    IndexedMeeting,
    Meeting,
    MeetingChunk,
    Participant,
    compute_content_hash,
)
from meeting_mind.domain.exceptions import (
    DuplicateMeetingError,
    EmptyContentError,
    ValidationError,
)
from meeting_mind.domain.ports.chunker import ChunkingStrategy
from meeting_mind.domain.ports.embedder import DenseEmbedder, SparseEmbedder
from meeting_mind.domain.ports.enricher import ContextEnricher
from meeting_mind.domain.ports.repository import MeetingRepository
from meeting_mind.domain.ports.token_counter import TokenCounter


class IngestMeetingUseCase:
    """
    Orchestrates idempotent meeting ingestion:
    validate -> deduplicate -> chunk -> batch enrich -> token-guard -> dual embed -> save atomically.
    """

    def __init__(
        self,
        chunker: ChunkingStrategy,
        enricher: ContextEnricher,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        token_counter: TokenCounter,
        repository: MeetingRepository,
        max_embed_tokens: int = 510,
        gpu_semaphore: Optional[asyncio.Semaphore] = None,
    ) -> None:
        self._chunker = chunker
        self._enricher = enricher
        self._dense_embedder = dense_embedder
        self._sparse_embedder = sparse_embedder
        self._token_counter = token_counter
        self._repository = repository
        self._max_embed_tokens = max_embed_tokens
        self._gpu = GpuExecutor(gpu_semaphore)

    async def _duplicate_output(self, existing: Meeting) -> IngestMeetingOutput:
        chunk_count = await self._repository.count_chunks(existing.user_id, existing.meeting_id)
        return IngestMeetingOutput(
            meeting=existing,
            chunk_count=chunk_count,
            duplicate=True,
        )

    async def execute(self, cmd: IngestMeetingInput) -> IngestMeetingOutput:
        clean_title = cmd.title.strip()
        clean_content = cmd.raw_content.strip()
        if not clean_title:
            raise ValidationError("Meeting title cannot be empty.")
        if not clean_content:
            raise ValidationError("Meeting raw_content cannot be empty.")

        content_hash = compute_content_hash(clean_title, clean_content)

        # Idempotent pre-check per tenant/user
        existing = await self._repository.find_by_content_hash(cmd.user_id, content_hash)
        if existing is not None:
            return await self._duplicate_output(existing)

        try:
            participants = tuple(
                Participant(owner_user_id=cmd.user_id, name=p.name, email=p.email)
                for p in cmd.participants
            )
            meeting = Meeting(
                user_id=cmd.user_id,
                title=clean_title,
                raw_content=clean_content,
                content_hash=content_hash,
                description=cmd.description,
                platform=cmd.platform,
                meeting_date=cmd.meeting_date,
                participants=participants,
                tags=cmd.tags,
            )
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

        drafts = self._chunker.chunk(meeting.raw_content)
        if not drafts:
            raise EmptyContentError("Unable to extract meaningful chunks from meeting content.")

        raw_chunks: List[MeetingChunk] = [
            MeetingChunk(
                meeting_id=meeting.meeting_id,
                user_id=meeting.user_id,
                section_title=draft.section_title,
                content=draft.content,
                chunk_index=draft.chunk_index,
            )
            for draft in drafts
        ]

        # Offload remote Gemini HTTP or template enrichment off the async event loop
        enriched_chunks = await asyncio.to_thread(self._enricher.enrich, meeting, raw_chunks)

        # Enforce hard WordPiece ceiling before sending text to bge-large / SPLADE
        meeting_text = self._token_counter.truncate(
            meeting.summary_text_for_embedding(),
            self._max_embed_tokens,
        )
        chunk_texts = [
            self._token_counter.truncate(
                chunk.full_text_for_embedding(),
                self._max_embed_tokens,
            )
            for chunk in enriched_chunks
        ]

        meeting_dense = await self._gpu.run(self._dense_embedder.embed_documents, [meeting_text])
        meeting_sparse = await self._gpu.run(self._sparse_embedder.embed_documents, [meeting_text])
        chunk_dense_list = await self._gpu.run(self._dense_embedder.embed_documents, chunk_texts)
        chunk_sparse_list = await self._gpu.run(self._sparse_embedder.embed_documents, chunk_texts)

        indexed_meeting = IndexedMeeting(
            meeting=meeting,
            dense_vector=tuple(meeting_dense[0]),
            sparse_vector=meeting_sparse[0],
        )
        indexed_chunks = [
            IndexedChunk(
                chunk=chunk,
                dense_vector=tuple(d_vec),
                sparse_vector=s_vec,
            )
            for chunk, d_vec, s_vec in zip(enriched_chunks, chunk_dense_list, chunk_sparse_list)
        ]

        try:
            await self._repository.save_meeting(indexed_meeting, indexed_chunks)
        except DuplicateMeetingError:
            # Handle race condition when two identical uploads arrive concurrently ([HIGH-6])
            concurrent_existing = await self._repository.find_by_content_hash(
                cmd.user_id,
                content_hash,
            )
            if concurrent_existing is not None:
                return await self._duplicate_output(concurrent_existing)
            raise

        return IngestMeetingOutput(
            meeting=meeting,
            chunk_count=len(indexed_chunks),
            duplicate=False,
        )
