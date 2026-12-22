"""Token Counting Port for Enforcing Model Sequence Ceilings (<= 512 Tokens)."""

from abc import ABC, abstractmethod
from typing import List


class TokenCounter(ABC):
    """
    Contract for measuring, truncating, and cleanly slicing text against the embedding
    model's tokenizer without importing `transformers` in domain or application layers.
    """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return exact token count for the target tokenizer."""

    @abstractmethod
    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text cleanly to at most `max_tokens` tokens."""

    @abstractmethod
    def split_by_tokens(self, text: str, max_tokens: int) -> List[str]:
        """
        Split unbreakable text into exact non-empty substrings from `text`,
        each having `count_tokens(piece) <= max_tokens`, without WordPiece decode corruption.
        """
