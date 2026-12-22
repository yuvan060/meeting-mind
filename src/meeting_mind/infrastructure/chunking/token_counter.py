"""BERT WordPiece TokenCounter Adapter with thread-safe lazy init and offset slicing."""

import threading
from typing import List
from transformers import AutoTokenizer

from meeting_mind.domain.ports.token_counter import TokenCounter


class HuggingFaceTokenCounter(TokenCounter):
    """
    Thread-safe WordPiece tokenizer matching `bge-large-en-v1.5` and `SPLADE`.

    Why model_max_length=1_000_000 for counting?
    Suppresses spurious HuggingFace >512 warnings when counting full meeting documents
    prior to splitting; downstream ML embedders still enforce truncation at 512.
    """

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5") -> None:
        self._model_name = model_name
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    tok = AutoTokenizer.from_pretrained(self._model_name)
                    tok.model_max_length = 1_000_000
                    self._tokenizer = tok
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False, truncation=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        clean = text.strip()
        if not clean or max_tokens <= 0:
            return ""
        parts = self.split_by_tokens(clean, max_tokens)
        return parts[0] if parts else ""

    def split_by_tokens(self, text: str, max_tokens: int) -> List[str]:
        """
        Slice `text` into non-empty original substrings using exact character offsets
        (zero WordPiece lowercase/punctuation corruption).
        """
        clean = text.strip()
        if not clean or max_tokens <= 0:
            return []

        tok = self.tokenizer
        if getattr(tok, "is_fast", False):
            encoded = tok(
                clean,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )
            offsets = encoded["offset_mapping"]
            if len(offsets) <= max_tokens:
                return [clean]

            slices: List[str] = []
            start_token = 0
            while start_token < len(offsets):
                end_token = min(start_token + max_tokens, len(offsets))
                # Expand slice if a split landed inside the same original character span
                char_start = offsets[start_token][0]
                char_end = offsets[end_token - 1][1]
                if char_end <= char_start:
                    # Degenerate zero-width offset guard: advance at least 1 character
                    char_end = min(char_start + 1, len(clean))
                piece = clean[char_start:char_end].strip()
                if piece:
                    slices.append(piece)
                start_token = end_token
            return slices

        # Slow-tokenizer fallback: binary search character boundaries via count_tokens
        slices = []
        pos = 0
        n = len(clean)
        while pos < n:
            while pos < n and clean[pos].isspace():
                pos += 1
            if pos >= n:
                break
            lo, hi = pos + 1, n
            best = pos + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.count_tokens(clean[pos:mid]) <= max_tokens:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            piece = clean[pos:best].strip()
            if piece:
                slices.append(piece)
            pos = best
        return slices
