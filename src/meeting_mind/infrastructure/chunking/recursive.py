"""Token-Budgeted Recursive Text Splitter (ADR-002 + [HIGH-4])."""

import re
from typing import List

from meeting_mind.domain.ports.token_counter import TokenCounter


class TokenBudgetedRecursiveSplitter:
    """
    Splits text along progressively finer linguistic boundaries while strictly
    enforcing `TokenCounter.count_tokens(chunk) <= max_tokens`.
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        max_tokens: int = 380,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        self._token_counter = token_counter
        self._max_tokens = max_tokens
        self._separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        return self._split(cleaned, self._separators)

    def _split_piece_list(self, text: str, sep: str) -> List[str]:
        if sep == "":
            return list(text)
        if sep in (". ", "? ", "! "):
            # Keep sentence punctuation attached to the preceding sentence
            raw_parts = re.split(f"({re.escape(sep)})", text)
            pieces: List[str] = []
            for i in range(0, len(raw_parts) - 1, 2):
                pieces.append(raw_parts[i] + raw_parts[i + 1])
            if len(raw_parts) % 2 != 0 and raw_parts[-1]:
                pieces.append(raw_parts[-1])
            return pieces
        return text.split(sep)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if self._token_counter.count_tokens(text) <= self._max_tokens:
            return [text]

        if not separators:
            # Last resort: hard token-window truncation loop (never loses text)
            chunks: List[str] = []
            remaining = text
            while remaining:
                head = self._token_counter.truncate(remaining, self._max_tokens)
                if not head:
                    break
                chunks.append(head)
                if len(head) >= len(remaining):
                    break
                remaining = remaining[len(head) :].strip()
            return chunks

        sep = separators[0]
        next_seps = separators[1:]
        pieces = self._split_piece_list(text, sep)

        chunks: List[str] = []
        current_parts: List[str] = []

        for piece in pieces:
            piece_clean = piece.strip()
            if not piece_clean:
                continue

            if self._token_counter.count_tokens(piece_clean) > self._max_tokens:
                if current_parts:
                    merged = sep.join(current_parts).strip()
                    if merged:
                        chunks.append(merged)
                    current_parts = []
                chunks.extend(self._split(piece_clean, next_seps))
                continue

            candidate = sep.join([*current_parts, piece_clean]).strip() if current_parts else piece_clean
            if self._token_counter.count_tokens(candidate) <= self._max_tokens:
                current_parts.append(piece_clean)
            else:
                merged = sep.join(current_parts).strip()
                if merged:
                    chunks.append(merged)
                current_parts = [piece_clean]

        if current_parts:
            merged = sep.join(current_parts).strip()
            if merged:
                chunks.append(merged)

        return chunks
