"""BERT WordPiece TokenCounter Adapter."""

from typing import Optional
from transformers import AutoTokenizer

from meeting_mind.domain.ports.token_counter import TokenCounter


class HuggingFaceTokenCounter(TokenCounter):
    """
    Lazy-loaded WordPiece tokenizer matching `bge-large-en-v1.5` and `SPLADE`.

    Why add_special_tokens=False when measuring/truncating?
    BERT models reserve 2 slots ([CLS] and [SEP]) out of 512. Using MAX_EMBED_TOKENS=510
    content tokens ensures the final tokenized tensor never overflows 512.
    """

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5") -> None:
        self._model_name = model_name
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def truncate(self, text: str, max_tokens: int) -> str:
        if not text or max_tokens <= 0:
            return ""
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text.strip()
        truncated_ids = token_ids[:max_tokens]
        return self.tokenizer.decode(truncated_ids, skip_special_tokens=True).strip()
