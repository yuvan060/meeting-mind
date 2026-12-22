"""Unit tests for 4-Way Reciprocal Rank Fusion (ADR-004)."""

from datetime import datetime, timezone
import pytest
from uuid import uuid4

from meeting_mind.application.services.fusion import FourWayRRFFusion
from meeting_mind.domain.entities import (
    ChunkSignalHit,
    MeetingChunk,
    MeetingSignalHit,
)


def test_four_way_rrf_handles_empty_and_none_ranks_and_invalid_k():
    with pytest.raises(ValueError):
        FourWayRRFFusion(rrf_k=0)

    fusion = FourWayRRFFusion(rrf_k=60)
    assert fusion.fuse([], []) == []

    uid, mid = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    c_only_keyword = ChunkSignalHit(
        chunk=MeetingChunk(meeting_id=mid, user_id=uid, content="PROJ-4821", chunk_index=0),
        meeting_title="Standup",
        meeting_date=now,
        platform="zoom",
        dense_rank=None,
        sparse_rank=None,
        keyword_rank=1,
    )
    fused = fusion.fuse([c_only_keyword], [])
    assert len(fused) == 1
    assert fused[0].parent_meeting_rank is None
    assert fused[0].rrf_score == round(0.7 / 61, 8)


def test_four_way_rrf_boosts_matching_meeting_chunks_without_coattail_takeover():
    uid = uuid4()
    m_auth = uuid4()
    m_training = uuid4()
    now = datetime.now(timezone.utc)

    # Meeting m_auth wins Level-1 metadata search; m_training is #2
    meeting_hits = [
        MeetingSignalHit(
            meeting_id=m_auth,
            title="Sprint Planning - Auth",
            meeting_date=now,
            platform="zoom",
            dense_rank=1,
            sparse_rank=1,
            keyword_rank=1,
        ),
        MeetingSignalHit(
            meeting_id=m_training,
            title="Security Onboarding",
            meeting_date=now,
            platform="gmeet",
            dense_rank=2,
            sparse_rank=2,
            keyword_rank=None,
        ),
    ]

    # Chunk from m_auth and chunk from m_training tied at chunk level -> m_auth must win via parent rank #1
    c_auth = ChunkSignalHit(
        chunk=MeetingChunk(meeting_id=m_auth, user_id=uid, content="OAuth2 PKCE decision", chunk_index=0),
        meeting_title="Sprint Planning - Auth",
        meeting_date=now,
        platform="zoom",
        dense_rank=1,
        sparse_rank=1,
        keyword_rank=1,
    )
    c_training = ChunkSignalHit(
        chunk=MeetingChunk(meeting_id=m_training, user_id=uid, content="OAuth2 overview slide", chunk_index=0),
        meeting_title="Security Onboarding",
        meeting_date=now,
        platform="gmeet",
        dense_rank=1,
        sparse_rank=1,
        keyword_rank=1,
    )
    # Irrelevant chunk in m_auth (low ranks #40/#50) must NOT beat c_training just by riding m_auth coattails
    c_noise_in_auth = ChunkSignalHit(
        chunk=MeetingChunk(meeting_id=m_auth, user_id=uid, content="Coffee machine broken", chunk_index=5),
        meeting_title="Sprint Planning - Auth",
        meeting_date=now,
        platform="zoom",
        dense_rank=40,
        sparse_rank=50,
        keyword_rank=None,
    )

    fusion = FourWayRRFFusion(rrf_k=60)
    fused = fusion.fuse([c_noise_in_auth, c_training, c_auth], meeting_hits)

    assert [f.hit.chunk.content for f in fused] == [
        "OAuth2 PKCE decision",
        "OAuth2 overview slide",
        "Coffee machine broken",
    ]
    assert fused[0].parent_meeting_rank == 1
    assert fused[1].parent_meeting_rank == 2
