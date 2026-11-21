"""
Contextual Enrichment Implementation (ADR-002)

Anthropic's Contextual Retrieval technique:
Prepends 1-2 sentences of global meeting context to each individual chunk before embedding.
This dramatically boosts vector search recall because chunks inherit document-level semantic clues.
"""

import logging
from typing import List, Optional

try:
    from google import genai
except ImportError:
    genai = None

from meeting_mind.config import settings
from meeting_mind.models.meeting import ChunkCreate, MeetingBase

logger = logging.getLogger(__name__)

class ContextualEnricher:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.client = None
        if self.api_key and genai is not None:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {e}")

    def generate_context_prefix_offline(self, meeting: MeetingBase, chunk: ChunkCreate) -> str:
        """
        Deterministic, zero-latency fallback when Gemini API key is not present.
        Synthesizes a descriptive prefix from structured meeting metadata.
        """
        parts = [f"Meeting: {meeting.title}"]
        if meeting.description:
            parts.append(f"Topic: {meeting.description}")
        if chunk.section_title and chunk.section_title != "General":
            parts.append(f"Section: {chunk.section_title}")
        if meeting.participants:
            parts.append(f"Participants: {', '.join(meeting.participants)}")
        
        return " | ".join(parts) + ".\n"

    def enrich_chunks(self, meeting: MeetingBase, chunks: List[ChunkCreate]) -> List[ChunkCreate]:
        """
        Generates and attaches context_prefix to each ChunkCreate item in-place.
        """
        if not self.client:
            # Fallback to metadata-based context
            for chunk in chunks:
                chunk.context_prefix = self.generate_context_prefix_offline(meeting, chunk)
            return chunks

        # LLM-based contextual enrichment via Gemini
        meeting_overview = (
            f"Meeting Title: {meeting.title}\n"
            f"Overview: {meeting.description or 'N/A'}\n"
            f"Participants: {', '.join(meeting.participants) if meeting.participants else 'N/A'}\n"
        )

        for chunk in chunks:
            prompt = (
                f"You are assisting a search indexing system. Below is a meeting summary and one specific section/chunk from it.\n\n"
                f"{meeting_overview}\n"
                f"Section: {chunk.section_title or 'General'}\n"
                f"Chunk Content:\n\"\"\"{chunk.content}\"\"\"\n\n"
                f"Provide a 1-2 sentence context prefix explaining what this chunk is discussing within the broader context of this meeting. "
                f"Do not repeat the chunk text; provide only the contextual framing sentences."
            )
            try:
                response = self.client.models.generate_content(
                    model=settings.GEMINI_MODEL,
                    contents=prompt
                )
                prefix = response.text.strip() if response.text else ""
                chunk.context_prefix = prefix + "\n" if prefix else self.generate_context_prefix_offline(meeting, chunk)
            except Exception as e:
                logger.warning(f"Gemini API contextual enrichment failed, falling back to deterministic: {e}")
                chunk.context_prefix = self.generate_context_prefix_offline(meeting, chunk)

        return chunks
