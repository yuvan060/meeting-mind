-- Meeting Mind Database Schema (ADR-004, ADR-005)
-- Supports PostgreSQL with pgvector extension

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "vector";

-- Meetings Table (Hierarchical Level 1)
CREATE TABLE IF NOT EXISTS meetings (
    meeting_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID,
    title TEXT NOT NULL,
    description TEXT,
    platform TEXT NOT NULL DEFAULT 'unknown',
    meeting_date TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    participants TEXT[] DEFAULT '{}',
    tags TEXT[] DEFAULT '{}',
    dense_vec vector(1024),
    sparse_vec sparsevec(30522),
    desc_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(description, ''))
    ) STORED,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_meetings_tsv ON meetings USING gin(desc_tsv);
CREATE INDEX IF NOT EXISTS idx_meetings_user ON meetings(user_id);
CREATE INDEX IF NOT EXISTS idx_meetings_date ON meetings(meeting_date DESC);

-- Chunks Table (Hierarchical Level 2)
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    meeting_id UUID NOT NULL REFERENCES meetings(meeting_id) ON DELETE CASCADE,
    user_id UUID,
    section_title TEXT,
    content TEXT NOT NULL,
    context_prefix TEXT,
    chunk_index INT NOT NULL,
    dense_vec vector(1024),
    sparse_vec sparsevec(30522),
    content_tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_title, '') || ' ' || coalesce(context_prefix, '') || ' ' || content)
    ) STORED,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_meeting ON chunks(meeting_id);
CREATE INDEX IF NOT EXISTS idx_chunks_user ON chunks(user_id);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING gin(content_tsv);
