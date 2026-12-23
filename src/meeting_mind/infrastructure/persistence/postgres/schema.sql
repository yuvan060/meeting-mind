-- Meeting Mind PostgreSQL Schema (ADR-003, ADR-004, ADR-005, ADR-007)
-- Normalized participants (3NF), idempotent content_hash, non-nullable user_id,
-- hybrid dense (1024-d) + sparse (30522-d) + full-text tsvector search.
-- HNSW vector indexes stay intentionally deferred below ~5k-10k chunks (see bottom DDL & ADR-007).

CREATE EXTENSION IF NOT EXISTS "vector";

-- Level 1: Meetings
CREATE TABLE IF NOT EXISTS meetings (
    meeting_id   UUID PRIMARY KEY,
    user_id      UUID NOT NULL,
    title        TEXT NOT NULL,
    description  TEXT,
    raw_content  TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    platform     TEXT NOT NULL DEFAULT 'unknown',
    meeting_date TIMESTAMPTZ NOT NULL,
    tags         TEXT[] NOT NULL DEFAULT '{}',
    dense_vec    vector(1024),
    sparse_vec   sparsevec(30522),
    -- Populated explicitly on write so participant names are included cleanly
    metadata_tsv tsvector NOT NULL DEFAULT ''::tsvector,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_meetings_user_date ON meetings (user_id, meeting_date DESC);
CREATE INDEX IF NOT EXISTS idx_meetings_tsv ON meetings USING gin(metadata_tsv);
CREATE INDEX IF NOT EXISTS idx_meetings_tags ON meetings USING gin(tags);

-- Normalized Participants (scoped per workspace user; Phase 2 supports linked_user_id)
CREATE TABLE IF NOT EXISTS participants (
    participant_id UUID PRIMARY KEY,
    owner_user_id  UUID NOT NULL,
    name           TEXT NOT NULL,
    email          TEXT,
    linked_user_id UUID,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_participants_owner_lower_name
    ON participants (owner_user_id, lower(name));

CREATE TABLE IF NOT EXISTS meeting_participants (
    meeting_id     UUID NOT NULL REFERENCES meetings(meeting_id) ON DELETE CASCADE,
    participant_id UUID NOT NULL REFERENCES participants(participant_id) ON DELETE CASCADE,
    PRIMARY KEY (meeting_id, participant_id)
);

CREATE INDEX IF NOT EXISTS idx_meeting_participants_pid ON meeting_participants (participant_id);

-- Level 2: Chunks
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        UUID PRIMARY KEY,
    meeting_id      UUID NOT NULL REFERENCES meetings(meeting_id) ON DELETE CASCADE,
    user_id         UUID NOT NULL,
    section_title   TEXT,
    content         TEXT NOT NULL,
    context_prefix  TEXT,
    enrichment_mode TEXT NOT NULL DEFAULT 'fallback',
    chunk_index     INT NOT NULL,
    dense_vec       vector(1024),
    sparse_vec      sparsevec(30522),
    -- Excludes context_prefix per [MEDIUM-2] so title keywords do not match unrelated chunks
    content_tsv     tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_title, '') || ' ' || content)
    ) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_meeting ON chunks (meeting_id);
CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks (user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING gin(content_tsv);

-- Deferred HNSW Vector Indexes (ADR-005, ADR-007):
-- Keep deferred below ~5k-10k chunks: at 1,750 chunks exact Seq Scan (~7.6 ms dense / ~2.3 ms sparse)
-- outperformed forced HNSW (~14.2 ms dense) with 100% recall. When scaling beyond ~5k-10k chunks,
-- build with (m = 16, ef_construction = 64) and keep HNSW_EF_SEARCH >= 80 + HNSW_ITERATIVE_SCAN=relaxed_order:
--
-- CREATE INDEX IF NOT EXISTS idx_chunks_dense_hnsw
--     ON chunks USING hnsw (dense_vec vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- CREATE INDEX IF NOT EXISTS idx_chunks_sparse_hnsw
--     ON chunks USING hnsw (sparse_vec sparsevec_ip_ops) WITH (m = 16, ef_construction = 64);
