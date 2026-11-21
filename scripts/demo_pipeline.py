"""
End-to-End Demo Pipeline
Ingests a sample meeting and runs hierarchical hybrid search with cross-encoder reranking.
"""

import asyncio
import os
import sys

# Ensure project src is in path
sys.path.insert(0, "D:/workspace/meeting-mind/src")
os.chdir("D:/workspace/meeting-mind")

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from meeting_mind.api.routes.meetings import ingest_meeting
from meeting_mind.models.meeting import MeetingIngestRequest
from meeting_mind.models.search import SearchQuery
from meeting_mind.retrieval.searcher import HybridSearcher
from meeting_mind.db.connection import db

SAMPLE_MEETING_CONTENT = """# Sprint Planning: Auth & API Security
**Date**: Nov 21, 2026 | **Participants**: Alice (Lead), Bob (Backend), Carol (DevOps)

## Authentication Decisions
The engineering team evaluated OAuth2 with PKCE against basic JWT session cookies and Keycloak.
Bob presented the security audit results: basic cookies are vulnerable to XSS and CSRF without token rotation.
Decision: The team unanimously agreed to implement OAuth2 with PKCE.
All tokens will use HTTP-only SameSite cookies with automated refresh token rotation.
Keycloak was evaluated as an identity broker but deferred to Q2 due to infrastructure overhead.

## Database Migration
Carol confirmed the PostgreSQL upgrade to version 16 with pgvector extension.
pgvector will store 1024-dimensional dense vectors and SPLADE sparse representations.
Zero-downtime blue-green deployment is scheduled for Sunday 02:00 UTC.

## Action Items & Ownership
- Alice: Update the OpenAPI documentation and auth spec by Wednesday.
- Bob: Implement PKCE verification middleware in FastAPI by Friday.
- Carol: Run staging migration tests on the PostgreSQL 16 cluster.
"""

async def run_demo():
    print("=" * 60)
    print("1. Connecting to PostgreSQL 16 (meeting_mind)...")
    await db.connect()

    print("\n2. Ingesting Meeting: 'Sprint Planning: Auth & API Security'...")
    req = MeetingIngestRequest(
        title="Sprint Planning: Auth & API Security",
        description="Quarterly planning meeting deciding on OAuth2 with PKCE and PostgreSQL 16 migration.",
        platform="zoom",
        participants=["Alice", "Bob", "Carol"],
        tags=["sprint", "auth", "security", "database"],
        raw_content=SAMPLE_MEETING_CONTENT
    )

    meeting = await ingest_meeting(req)
    print(f"✓ Ingested meeting ID: {meeting.meeting_id}")
    print(f"✓ Created {len(meeting.chunks)} chunks with dense & sparse embeddings:")
    for c in meeting.chunks:
        print(f"   - [{c.chunk_index}] Section: '{c.section_title}' (prefix: {c.context_prefix.strip()[:40]}...)")

    print("\n" + "=" * 60)
    search_query = "What did the team decide about OAuth and authentication?"
    print(f"3. Running Hierarchical Hybrid Search for:\n   >> '{search_query}'\n")

    searcher = HybridSearcher()
    response = await searcher.search(SearchQuery(query=search_query, top_k=3, candidate_k=10))

    print(f"✓ Retrieved {response.total_candidates} candidates. Top {len(response.results)} after Cross-Encoder Reranking:\n")
    for idx, r in enumerate(response.results, 1):
        print(f"--- Rank {idx} ---")
        print(f"Meeting: {r.meeting_title} | Section: {r.section_title}")
        print(f"Initial Hybrid Score: {r.initial_score} | Parent Boost: {r.metadata.get('parent_meeting_boost', 0.0)}")
        print(f"Cross-Encoder Relevance Score: {r.rerank_score}")
        print(f"Excerpt: {r.content[:160]}...")
        print()

    await db.disconnect()
    print("✓ Demo completed successfully!")

if __name__ == "__main__":
    asyncio.run(run_demo())
