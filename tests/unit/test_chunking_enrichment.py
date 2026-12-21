"""Unit tests for Token-Budgeted Composite Chunker, Batched Enricher, and Sparse Codec."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from meeting_mind.domain.entities import Meeting, MeetingChunk, Participant, SparseVector
from meeting_mind.domain.ports.token_counter import TokenCounter
from meeting_mind.infrastructure.chunking.composite import CompositeMeetingChunker
from meeting_mind.infrastructure.enrichment.gemini import GeminiBatchedContextEnricher
from meeting_mind.infrastructure.enrichment.metadata_fallback import DeterministicMetadataEnricher
from meeting_mind.infrastructure.persistence.postgres.sparse_codec import to_pgvector_sparse


class WordTokenCounter(TokenCounter):
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        return " ".join(text.split()[:max_tokens])


def test_composite_chunker_respects_sections_and_token_budget():
    tc = WordTokenCounter()
    chunker = CompositeMeetingChunker(token_counter=tc, max_chunk_tokens=15)

    doc = (
        "# Sprint Auth\n"
        "## Decision\n"
        "Team selected OAuth2 with PKCE.\n\n"
        "## Long Notes\n"
        "Sentence one has eight distinct words in total. "
        "Sentence two adds another eight words right here. "
        "Sentence three finishes the section cleanly."
    )
    drafts = chunker.chunk(doc)

    assert drafts[0].section_title == "Decision"
    assert drafts[0].content == "Team selected OAuth2 with PKCE."
    assert len(drafts) >= 3
    for idx, d in enumerate(drafts):
        assert d.chunk_index == idx
        assert tc.count_tokens(d.content) <= 15


def test_batched_enricher_falls_back_cleanly_when_disabled_or_partial():
    tc = WordTokenCounter()
    fallback = DeterministicMetadataEnricher(token_counter=tc, max_prefix_tokens=20)
    uid = uuid4()
    meeting = Meeting(
        user_id=uid,
        title="Weekly Architecture",
        raw_content="notes",
        participants=(Participant(owner_user_id=uid, name="Alice"),),
    )
    chunks = [
        MeetingChunk(meeting_id=meeting.meeting_id, user_id=uid, content="Chunk 0", chunk_index=0, section_title="Auth"),
        MeetingChunk(meeting_id=meeting.meeting_id, user_id=uid, content="Chunk 1", chunk_index=1, section_title="DB"),
    ]

    # Disabled toggle uses deterministic fallback
    disabled_enricher = GeminiBatchedContextEnricher(
        fallback=fallback,
        token_counter=tc,
        api_key="fake-key",
        enabled=False,
    )
    out_disabled = disabled_enricher.enrich(meeting, chunks)
    assert all(c.enrichment_mode == "fallback" for c in out_disabled)
    assert "Weekly Architecture" in (out_disabled[0].context_prefix or "")

    # Mock partial JSON response from Gemini (chunk 0 present, chunk 1 missing -> per-chunk fallback)
    partial_enricher = GeminiBatchedContextEnricher(
        fallback=fallback,
        token_counter=tc,
        api_key=None,
        enabled=True,
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text='{"prefixes": [{"chunk_index": 0, "prefix": "Gemini framing for auth decision."}]}'
    )
    partial_enricher._client = fake_client

    out_partial = partial_enricher.enrich(meeting, chunks)
    assert out_partial[0].enrichment_mode == "gemini"
    assert out_partial[0].context_prefix == "Gemini framing for auth decision."
    assert out_partial[1].enrichment_mode == "fallback"
    assert "DB" in (out_partial[1].context_prefix or "")
    assert fake_client.models.generate_content.call_count == 1  # Single batched call!


def test_sparse_codec_uses_1_based_pgvector_indices():
    sv = SparseVector(weights={0: 1.5, 42: 0.75}, dimensions=30522)
    assert to_pgvector_sparse(sv) == "{1:1.5,43:0.75}/30522"
    assert to_pgvector_sparse(SparseVector(weights={}, dimensions=30522)) == "{}/30522"
