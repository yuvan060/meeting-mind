import unittest
from meeting_mind.ingestion.enricher import ContextualEnricher
from meeting_mind.models.meeting import ChunkCreate, MeetingBase

class TestEnricher(unittest.TestCase):
    def test_contextual_enricher_deterministic_fallback(self):
        enricher = ContextualEnricher(api_key=None)
        meeting = MeetingBase(
            title="Weekly Sync",
            description="Reviewing quarterly roadmap",
            participants=["Alice", "Bob"]
        )
        chunks = [
            ChunkCreate(
                section_title="Architecture Review",
                content="Moving to hybrid search with dense and sparse embeddings.",
                chunk_index=0
            )
        ]

        enriched = enricher.enrich_chunks(meeting, chunks)
        self.assertIsNotNone(enriched[0].context_prefix)
        self.assertIn("Weekly Sync", enriched[0].context_prefix)
        self.assertIn("Architecture Review", enriched[0].context_prefix)
        self.assertIn("Alice", enriched[0].context_prefix)

if __name__ == "__main__":
    unittest.main()
