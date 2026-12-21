"""Composite Meeting Chunker combining Section-Aware + Token-Budgeted Recursive Split."""

from typing import List

from meeting_mind.domain.entities import ChunkDraft
from meeting_mind.domain.ports.chunker import ChunkingStrategy
from meeting_mind.domain.ports.token_counter import TokenCounter
from meeting_mind.infrastructure.chunking.recursive import TokenBudgetedRecursiveSplitter
from meeting_mind.infrastructure.chunking.section_aware import MarkdownSectionParser


class CompositeMeetingChunker(ChunkingStrategy):
    """
    Design Pattern: Composite + Strategy.
    1. Splits structured Markdown summaries along heading boundaries.
    2. Splits oversized sections (or unstructured text) using TokenBudgetedRecursiveSplitter
       to stay strictly inside `max_chunk_tokens` (reserving headroom for context_prefix).
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        max_chunk_tokens: int = 380,
    ) -> None:
        self._token_counter = token_counter
        self._max_chunk_tokens = max_chunk_tokens
        self._section_parser = MarkdownSectionParser()
        self._recursive_splitter = TokenBudgetedRecursiveSplitter(
            token_counter=token_counter,
            max_tokens=max_chunk_tokens,
        )

    def chunk(self, raw_content: str) -> List[ChunkDraft]:
        sections = self._section_parser.parse(raw_content)
        drafts: List[ChunkDraft] = []
        chunk_idx = 0

        for section_title, body in sections:
            if self._token_counter.count_tokens(body) <= self._max_chunk_tokens:
                drafts.append(
                    ChunkDraft(
                        section_title=section_title,
                        content=body,
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1
            else:
                for sub_text in self._recursive_splitter.split_text(body):
                    drafts.append(
                        ChunkDraft(
                            section_title=section_title,
                            content=sub_text,
                            chunk_index=chunk_idx,
                        )
                    )
                    chunk_idx += 1

        return drafts
