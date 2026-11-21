"""
Chunking Strategy Implementation (ADR-002)

Contains:
1. Section-aware chunking: parses markdown / structured text into headings + content blocks.
2. Recursive text splitter: progressively splits text on largest available natural boundaries
   (\n\n -> \n -> . -> space) when sections exceed max_chunk_size.
"""

import re
from typing import List, Tuple
from meeting_mind.models.meeting import ChunkCreate

class RecursiveTextSplitter:
    """
    Recursively splits text into chunks under max_chars while respecting natural linguistic boundaries.
    """
    def __init__(self, max_chars: int = 1500, overlap_chars: int = 200):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.max_chars:
            return [text]

        if not separators:
            # Fallback: slice by characters
            chunks = []
            start = 0
            while start < len(text):
                end = min(start + self.max_chars, len(text))
                chunks.append(text[start:end])
                start += self.max_chars - self.overlap_chars
            return chunks

        sep = separators[0]
        remaining_separators = separators[1:]

        if sep == "":
            splits = list(text)
        elif sep in [". ", "? ", "! "]:
            # Keep punctuation attached
            pattern = f"({re.escape(sep)})"
            raw_parts = re.split(pattern, text)
            splits = []
            for i in range(0, len(raw_parts) - 1, 2):
                splits.append(raw_parts[i] + raw_parts[i+1])
            if len(raw_parts) % 2 != 0 and raw_parts[-1]:
                splits.append(raw_parts[-1])
        else:
            splits = text.split(sep)

        # Merge splits into chunks under max_chars
        chunks = []
        current_chunk = []
        current_len = 0

        for piece in splits:
            piece_len = len(piece)
            if piece_len > self.max_chars:
                # If a single piece is too large, recursively split it with finer separators
                if current_chunk:
                    merged = sep.join(current_chunk).strip()
                    if merged:
                        chunks.append(merged)
                    current_chunk = []
                    current_len = 0
                sub_chunks = self._split(piece, remaining_separators)
                chunks.extend(sub_chunks)
            elif current_len + piece_len + len(sep) > self.max_chars:
                merged = sep.join(current_chunk).strip()
                if merged:
                    chunks.append(merged)
                current_chunk = [piece]
                current_len = piece_len
            else:
                current_chunk.append(piece)
                current_len += piece_len + len(sep)

        if current_chunk:
            merged = sep.join(current_chunk).strip()
            if merged:
                chunks.append(merged)

        return chunks

class MeetingChunker:
    """
    Handles structured and semi-structured meeting summaries.
    - Extracts sections denoted by Markdown headers (e.g. ## Action Items).
    - Uses RecursiveTextSplitter for oversized sections.
    """
    def __init__(self, max_chunk_chars: int = 1500, overlap_chars: int = 200):
        self.splitter = RecursiveTextSplitter(max_chars=max_chunk_chars, overlap_chars=overlap_chars)

    def parse_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        Splits text by markdown headings (#, ##, ###).
        Returns list of (section_title, section_body).
        """
        lines = text.split("\n")
        sections: List[Tuple[str, str]] = []
        current_title = "Overview"
        current_lines: List[str] = []

        header_pattern = re.compile(r"^(#{1,6})\s+(.+)$")

        for line in lines:
            match = header_pattern.match(line.strip())
            if match:
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((current_title, body))
                current_title = match.group(2).strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))

        if not sections and text.strip():
            sections.append(("General", text.strip()))

        return sections

    def chunk_meeting(self, raw_content: str) -> List[ChunkCreate]:
        """
        Takes raw meeting summary text and produces an ordered list of ChunkCreate objects.
        """
        sections = self.parse_sections(raw_content)
        chunk_objects: List[ChunkCreate] = []
        chunk_idx = 0

        for section_title, section_body in sections:
            # If section body is small, keep it intact
            if len(section_body) <= self.splitter.max_chars:
                chunk_objects.append(
                    ChunkCreate(
                        section_title=section_title,
                        content=section_body,
                        chunk_index=chunk_idx
                    )
                )
                chunk_idx += 1
            else:
                # Recursively split large sections
                sub_texts = self.splitter.split_text(section_body)
                for sub_text in sub_texts:
                    chunk_objects.append(
                        ChunkCreate(
                            section_title=section_title,
                            content=sub_text,
                            chunk_index=chunk_idx
                        )
                    )
                    chunk_idx += 1

        return chunk_objects
