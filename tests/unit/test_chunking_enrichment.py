"""Unit tests for Token-Budgeted Composite Chunker, Batched Enricher, and Sparse Codec."""

from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from meeting_mind.domain.entities import Meeting, MeetingChunk, Participant, SparseVector
from meeting_mind.domain.ports.token_counter import TokenCounter
from meeting_mind.infrastructure.chunking.composite import CompositeMeetingChunker
from meeting_mind.infrastructure.chunking.recursive import TokenBudgetedRecursiveSplitter
from meeting_mind.infrastructure.chunking.section_aware import MarkdownSectionParser
from meeting_mind.infrastructure.chunking.token_counter import HuggingFaceTokenCounter
from meeting_mind.infrastructure.enrichment.gemini import GeminiBatchedContextEnricher
from meeting_mind.infrastructure.enrichment.metadata_fallback import DeterministicMetadataEnricher
from meeting_mind.infrastructure.persistence.postgres.sparse_codec import to_pgvector_sparse


class WordTokenCounter(TokenCounter):
    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        return " ".join(text.split()[:max_tokens])

    def split_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        clean = text.strip()
        if not clean or max_tokens <= 0:
            return []
        if " " not in clean:
            step = max(1, max_tokens * 4)
            return [clean[i : i + step] for i in range(0, len(clean), step)]
        words = clean.split()
        return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]


def test_recursive_splitter_does_not_double_sentence_punctuation():
    tc = WordTokenCounter()
    splitter = TokenBudgetedRecursiveSplitter(token_counter=tc, max_tokens=15)

    text = "First sentence here. Second sentence follows. Third sentence ends it."
    chunks = splitter.split_text(text)

    assert len(chunks) == 1
    assert chunks[0] == text
    assert ".." not in chunks[0]

    q_text = "Did Alice agree? Did Bob agree? Should we ship Friday!"
    q_chunks = splitter.split_text(q_text)
    assert "??" not in " ".join(q_chunks)
    assert "!!" not in " ".join(q_chunks)


def test_huggingface_token_counter_offset_slicing_preserves_urls():
    tc = HuggingFaceTokenCounter(model_name="BAAI/bge-large-en-v1.5")
    url_text = "https://internal.example.com/auth/oauth2/callback?client_id=PROJ-4821&scope=openid_profile_email"
    pieces = tc.split_by_tokens(url_text, max_tokens=8)

    assert len(pieces) >= 2
    assert "".join(pieces) == url_text  # Zero lowercasing or lost characters!
    assert all(tc.count_tokens(p) <= 8 for p in pieces)


def test_markdown_section_parser_ignores_fenced_code_comments_and_defaults_to_general():
    parser = MarkdownSectionParser()

    plain = parser.parse("Just a plain summary without headings.")
    assert plain == [("General", "Just a plain summary without headings.")]

    with_code = parser.parse(
        "## Deployment\n"
        "Run these steps:\n"
        "```bash\n"
        "# This is a bash comment, NOT a section header\n"
        "meeting-mind init-db\n"
        "```\n"
        "## Wrap Up\nDone."
    )
    assert [title for title, _ in with_code] == ["Deployment", "Wrap Up"]
    assert "# This is a bash comment" in with_code[0][1]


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
        assert ".." not in d.content


def test_batched_enricher_sub_batches_and_falls_back_per_chunk():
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
        MeetingChunk(meeting_id=meeting.meeting_id, user_id=uid, content="Chunk 2", chunk_index=2, section_title="QA"),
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

    # Sub-batching with batch_size=2 + partial JSON + bool rejection
    partial_enricher = GeminiBatchedContextEnricher(
        fallback=fallback,
        token_counter=tc,
        api_key=None,
        enabled=True,
        batch_size=2,
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text='{"prefixes": [{"chunk_index": 0, "prefix": "Gemini auth context."}, {"chunk_index": true, "prefix": "Must be ignored"}]}'
        ),
        SimpleNamespace(
            text='{"prefixes": [{"chunk_index": 2, "prefix": "Gemini QA context."}]}'
        ),
    ]
    partial_enricher._client = fake_client

    out_partial = partial_enricher.enrich(meeting, chunks)
    assert out_partial[0].enrichment_mode == "gemini"
    assert out_partial[1].enrichment_mode == "fallback"
    assert out_partial[2].enrichment_mode == "gemini"
    assert fake_client.models.generate_content.call_count == 2


def test_sparse_codec_uses_1_based_pgvector_indices():
    sv = SparseVector(weights={0: 1.5, 42: 0.75}, dimensions=30522)
    assert to_pgvector_sparse(sv) == "{1:1.5,43:0.75}/30522"
    assert to_pgvector_sparse(SparseVector(weights={}, dimensions=30522)) == "{}/30522"
