"""Markdown Section Parser (ADR-002)."""

import re
from typing import List, Tuple

_HEADER_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")


class MarkdownSectionParser:
    """Splits Markdown-structured meeting summaries into (section_title, body) tuples."""

    def parse(self, text: str) -> List[Tuple[str, str]]:
        lines = text.split("\n")
        sections: List[Tuple[str, str]] = []
        current_title = "Overview"
        current_lines: List[str] = []

        for line in lines:
            match = _HEADER_PATTERN.match(line.strip())
            if match:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_title, body))
                current_title = match.group(2).strip()
                current_lines = []
            else:
                current_lines.append(line)

        trailing_body = "\n".join(current_lines).strip()
        if trailing_body:
            sections.append((current_title, trailing_body))

        if not sections and text.strip():
            sections.append(("General", text.strip()))

        return sections
