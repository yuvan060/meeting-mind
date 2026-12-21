"""Domain invariant tests (entities, value objects, immutability, hash determinism)."""

from uuid import uuid4
import pytest

from meeting_mind.domain.entities import (
    ChunkDraft,
    Meeting,
    MeetingChunk,
    Participant,
    SparseVector,
    compute_content_hash,
)


def test_sparse_vector_validates_bounds_and_immutability():
    sv = SparseVector(weights={0: 1.2, 500: 0.8}, dimensions=30522)
    assert sv.weights[0] == 1.2

    with pytest.raises(TypeError):
        sv.weights[1] = 2.0  # type: ignore[index]

    with pytest.raises(ValueError):
        SparseVector(weights={-1: 1.0}, dimensions=30522)

    with pytest.raises(ValueError):
        SparseVector(weights={30522: 1.0}, dimensions=30522)

    with pytest.raises(ValueError):
        SparseVector(weights={10: 0.0}, dimensions=30522)


def test_meeting_validates_and_computes_deterministic_hash():
    uid = uuid4()
    p = Participant(owner_user_id=uid, name="  Alice  ")
    m1 = Meeting(
        user_id=uid,
        title="  Sprint Planning ",
        raw_content="Decided OAuth2 with PKCE.",
        participants=(p,),
        tags=("auth",),
    )
    m2 = Meeting(
        user_id=uid,
        title="Sprint Planning",
        raw_content="  Decided OAuth2 with PKCE.  ",
    )

    assert m1.title == "Sprint Planning"
    assert m1.content_hash == m2.content_hash
    assert m1.content_hash == compute_content_hash("Sprint Planning", "Decided OAuth2 with PKCE.")
    assert "Alice" in m1.summary_text_for_embedding()
    assert "auth" in m1.summary_text_for_embedding()

    with pytest.raises(ValueError):
        Meeting(user_id=uid, title="   ", raw_content="valid")

    with pytest.raises(ValueError):
        Meeting(user_id=uid, title="Valid", raw_content="   ")


def test_chunk_draft_and_meeting_chunk_invariants():
    draft = ChunkDraft(content="  Action item: Bob  ", chunk_index=0, section_title="Actions")
    assert draft.content == "Action item: Bob"

    with pytest.raises(ValueError):
        ChunkDraft(content="ok", chunk_index=-1)

    mid, uid = uuid4(), uuid4()
    chunk = MeetingChunk(
        meeting_id=mid,
        user_id=uid,
        content="Decided OAuth2.",
        chunk_index=0,
        section_title="Auth",
    )
    assert chunk.enrichment_mode == "fallback"
    assert chunk.full_text_for_embedding() == "Decided OAuth2."

    enriched = chunk.with_enrichment("From Sprint Planning.", mode="gemini")
    assert enriched.enrichment_mode == "gemini"
    assert enriched.full_text_for_embedding() == "From Sprint Planning.\nDecided OAuth2."

    with pytest.raises(ValueError):
        MeetingChunk(
            meeting_id=mid,
            user_id=uid,
            content="Decided OAuth2.",
            chunk_index=0,
            enrichment_mode="invalid",
        )
