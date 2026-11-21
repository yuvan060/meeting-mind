import unittest
from meeting_mind.ingestion.chunker import MeetingChunker, RecursiveTextSplitter

SAMPLE_MEETING = """# Sprint Planning: Auth Service
**Date**: Nov 21, 2026 | **Participants**: Alice, Bob, Carol

## Authentication Decisions
The team evaluated OAuth2 with PKCE against basic JWT session cookies.
Bob confirmed that PKCE flow is required for public clients to mitigate authorization code interception attacks.
Refresh token rotation will be enforced with HTTP-only SameSite cookies.

## Database Strategy
Carol presented the PostgreSQL schema upgrade.
We are moving to PostgreSQL 19 with pgvector for storing embedding vectors and full-text indexes.
Downtime is scheduled for Sunday at 02:00 UTC.

## Action Items
- Alice: Update OpenAPI specification for auth endpoints by Wednesday.
- Bob: Implement PKCE verification middleware in FastAPI.
- Carol: Run staging migration test on PostgreSQL 19.
"""

class TestChunker(unittest.TestCase):
    def test_recursive_splitter_within_limit(self):
        splitter = RecursiveTextSplitter(max_chars=500, overlap_chars=50)
        text = "Short paragraph. Another sentence here."
        chunks = splitter.split_text(text)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_recursive_splitter_splits_on_paragraphs(self):
        splitter = RecursiveTextSplitter(max_chars=60, overlap_chars=10)
        p1 = "First paragraph with some text."
        p2 = "Second paragraph with more text."
        text = f"{p1}\n\n{p2}"
        chunks = splitter.split_text(text)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0], p1)
        self.assertEqual(chunks[1], p2)

    def test_chunker_section_aware(self):
        chunker = MeetingChunker(max_chunk_chars=1000)
        chunks = chunker.chunk_meeting(SAMPLE_MEETING)
        
        self.assertGreaterEqual(len(chunks), 3)
        titles = [c.section_title for c in chunks]
        self.assertIn("Authentication Decisions", titles)
        self.assertIn("Database Strategy", titles)
        self.assertIn("Action Items", titles)

        # Ensure ordering is preserved
        for idx, c in enumerate(chunks):
            self.assertEqual(c.chunk_index, idx)

if __name__ == "__main__":
    unittest.main()
