"""Deterministic Offline Metadata Context Enricher (Zero-Latency Fallback)."""

from typing import List

from meeting_mind.domain.entities import Meeting, MeetingChunk
from meeting_mind.domain.ports.enricher import ContextEnricher
from meeting_mind.domain.ports.token_counter import TokenCounter


class DeterministicMetadataEnricher(ContextEnricher):
    """Synthesizes a bounded framing prefix purely from meeting & section metadata."""

    def __init__(
        self,
        token_counter: TokenCounter,
        max_prefix_tokens: int = 100,
    ) -> None:
        self._token_counter = token_counter
        self._max_prefix_tokens = max_prefix_tokens

    def build_prefix(self, meeting: Meeting, chunk: MeetingChunk) -> str:
        date_str = meeting.meeting_date.strftime("%Y-%m-%d")
        parts = [f"Meeting: {meeting.title} ({date_str})"]
        if meeting.description:
            parts.append(f"Overview: {meeting.description}")
        if chunk.section_title and chunk.section_title != "General":
            parts.append(f"Section: {chunk.section_title}")
        if meeting.participants:
            names = ", ".join(p.name for p in meeting.participants[:8])
            parts.append(f"Participants: {names}")

        raw_prefix = " | ".join(parts) + "."
        return self._token_counter.truncate(raw_prefix, self._max_prefix_tokens)

    def enrich(self, meeting: Meeting, chunks: List[MeetingChunk]) -> List[MeetingChunk]:
        return [
            chunk.with_enrichment(
                prefix=self.build_prefix(meeting, chunk),
                mode="fallback",
            )
            for chunk in chunks
        ]
