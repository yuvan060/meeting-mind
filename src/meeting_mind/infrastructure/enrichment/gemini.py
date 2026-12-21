"""
Batched Google Gemini Contextual Enricher ([MEDIUM-6] + Decorator/Fallback Pattern).

Issues ONE structured JSON call per meeting for all chunks and falls back cleanly
per-chunk to DeterministicMetadataEnricher if cloud enrichment is disabled, unconfigured,
rate-limited, or returns incomplete JSON.
"""

import json
import logging
from typing import Dict, List, Optional

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

from meeting_mind.domain.entities import Meeting, MeetingChunk
from meeting_mind.domain.ports.enricher import ContextEnricher
from meeting_mind.domain.ports.token_counter import TokenCounter
from meeting_mind.infrastructure.enrichment.metadata_fallback import DeterministicMetadataEnricher

logger = logging.getLogger(__name__)


class GeminiBatchedContextEnricher(ContextEnricher):
    """Decorator/Fallback ContextEnricher wrapping DeterministicMetadataEnricher."""

    def __init__(
        self,
        fallback: DeterministicMetadataEnricher,
        token_counter: TokenCounter,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        enabled: bool = True,
        max_prefix_tokens: int = 100,
    ) -> None:
        self._fallback = fallback
        self._token_counter = token_counter
        self._model_name = model_name
        self._max_prefix_tokens = max_prefix_tokens
        self._enabled = enabled
        self._client = None

        if self._enabled and api_key and genai is not None:
            try:
                self._client = genai.Client(api_key=api_key)
            except Exception as exc:
                logger.warning("Failed to initialize Gemini client; using fallback: %s", exc)

    def _build_batch_prompt(self, meeting: Meeting, chunks: List[MeetingChunk]) -> str:
        participants_str = ", ".join(p.name for p in meeting.participants) or "N/A"
        chunks_payload = [
            {
                "chunk_index": c.chunk_index,
                "section_title": c.section_title or "General",
                "content": c.content,
            }
            for c in chunks
        ]
        return (
            "You are assisting a semantic search indexer for meeting notes.\n"
            "For EACH chunk below, write a concise 1-2 sentence contextual framing prefix "
            "(under 60 words) explaining what this chunk discusses inside the broader meeting.\n"
            "Do NOT copy the chunk text verbatim; provide only framing context.\n\n"
            f"Meeting Title: {meeting.title}\n"
            f"Date: {meeting.meeting_date.strftime('%Y-%m-%d')}\n"
            f"Platform: {meeting.platform}\n"
            f"Participants: {participants_str}\n"
            f"Overview: {meeting.description or 'N/A'}\n\n"
            f"Chunks JSON:\n{json.dumps(chunks_payload, ensure_ascii=False)}\n\n"
            'Return ONLY valid JSON of the form: {"prefixes": [{"chunk_index": 0, "prefix": "..."}]}'
        )

    def _parse_prefixes(self, raw_text: str) -> Dict[int, str]:
        data = json.loads(raw_text)
        items = data.get("prefixes", []) if isinstance(data, dict) else []
        parsed: Dict[int, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            idx = item.get("chunk_index")
            prefix = item.get("prefix")
            if isinstance(idx, int) and isinstance(prefix, str) and prefix.strip():
                parsed[idx] = self._token_counter.truncate(prefix.strip(), self._max_prefix_tokens)
        return parsed

    def enrich(self, meeting: Meeting, chunks: List[MeetingChunk]) -> List[MeetingChunk]:
        if not chunks:
            return []
        if self._client is None:
            return self._fallback.enrich(meeting, chunks)

        prompt = self._build_batch_prompt(meeting, chunks)
        try:
            config = None
            if genai_types is not None:
                config = genai_types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                )
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=config,
            )
            prefix_map = self._parse_prefixes(response.text or "")
        except Exception as exc:
            logger.warning("Gemini batched enrichment failed; falling back to metadata: %s", exc)
            return self._fallback.enrich(meeting, chunks)

        enriched: List[MeetingChunk] = []
        for chunk in chunks:
            llm_prefix = prefix_map.get(chunk.chunk_index)
            if llm_prefix:
                enriched.append(chunk.with_enrichment(prefix=llm_prefix, mode="gemini"))
            else:
                enriched.append(
                    chunk.with_enrichment(
                        prefix=self._fallback.build_prefix(meeting, chunk),
                        mode="fallback",
                    )
                )
        return enriched
