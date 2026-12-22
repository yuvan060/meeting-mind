"""Markdown Section Parser (ADR-002)."""

import re
from typing import List, Tuple

_HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")
_FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})")


class MarkdownSectionParser:
    """
    Splits Markdown-structured meeting summaries into (section_title, body) tuples
    while ignoring `#` lines inside fenced code blocks (``` or ~~~).
    """

    def parse(self, text: str) -> List[Tuple[str, str]]:
        lines = text.split("\n")
        sections: List[Tuple[str, str]] = []
        current_title = "General"
        current_lines: List[str] = []
        active_fence_char: str | None = None

        for line in lines:
            stripped = line.strip()
            fence_match = _FENCE_PATTERN.match(stripped)
            if fence_match:
                fence_char = fence_match.group(1)[0]
                if active_fence_char is None:
                    active_fence_char = fence_char
                elif active_fence_char == fence_char:
                    active_fence_char = None
                current_lines.append(line)
                continue

            if active_fence_char is None:
                match = _HEADER_PATTERN.match(stripped)
                if match:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((current_title, body))
                    current_title = match.group(2).strip()
                    current_lines = []
                    continue

            current_lines.append(line)

        trailing_body = "\n".join(current_lines).strip()
        if trailing_body:
            sections.append((current_title, trailing_body))

        return sections
