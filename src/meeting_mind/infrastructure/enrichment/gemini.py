"""
Batched Google Gemini Contextual Enricher ([MEDIUM-6] + [MEDIUM-13] Decorator/Fallback Pattern).

Depends strictly on the ContextEnricher port for fallback (DIP), sub-batches large
meetings to stay under output-token limits, and falls back per-chunk on missing/failed items.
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

logger = logging.getLogger(__name__)


class GeminiBatchedContextEnricher(ContextEnricher):
    """Decorator/Fallback ContextEnricher wrapping any ContextEnricher fallback port."""

    def __init__(
        self,
        fallback: ContextEnricher,
        token_counter: TokenCounter,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.0-flash",
        enabled: bool = True,
        max_prefix_tokens: int = 100,
        batch_size: int = 15,
    ) -> None:
        self._fallback = fallback
        self._token_counter = token_counter
        self._model_name = model_name
        self._max_prefix_tokens = max_prefix_tokens
        self._batch_size = max(1, batch_size)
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
            if (
                isinstance(idx, int)
                and not isinstance(idx, bool)
                and isinstance(prefix, str)
                and prefix.strip()
            ):
                parsed[idx] = self._token_counter.truncate(prefix.strip(), self._max_prefix_tokens)
        return parsed

    def _enrich_sub_batch(self, meeting: Meeting, sub_batch: List[MeetingChunk]) -> List[MeetingChunk]:
        assert self._client is not None
        prompt = self._build_batch_prompt(meeting, sub_batch)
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
            return self._fallback.enrich(meeting, sub_batch)

        missing_chunks = [c for c in sub_batch if c.chunk_index not in prefix_map]
        fallback_by_idx: Dict[int, MeetingChunk] = {}
        if missing_chunks:
            for fb_chunk in self._fallback.enrich(meeting, missing_chunks):
                fallback_by_idx[fb_chunk.chunk_index] = fb_chunk

        result: List[MeetingChunk] = []
        for chunk in sub_batch:
            llm_prefix = prefix_map.get(chunk.chunk_index)
            if llm_prefix:
                result.append(chunk.with_enrichment(prefix=llm_prefix, mode="gemini"))
            else:
                result.append(fallback_by_idx[chunk.chunk_index])
        return result

    def enrich(self, meeting: Meeting, chunks: List[MeetingChunk]) -> List[MeetingChunk]:
        if not chunks:
            return []
        if self._client is None:
            return self._fallback.enrich(meeting, chunks)

        enriched: List[MeetingChunk] = []
        for start in range(0, len(chunks), self._batch_size):
            sub_batch = chunks[start : start + self._batch_size]
            enriched.extend(self._enrich_sub_batch(meeting, sub_batch))
        return enriched
