"""Token Counting Port for Enforcing Model Sequence Ceilings (<= 512 Tokens)."""

from abc import ABC, abstractmethod


class TokenCounter(ABC):
    """
    Contract for measuring and truncating text against the embedding model's tokenizer.

    Why a Port?
    Allows chunking & use cases to enforce the 512-token WordPiece budget without
    directly importing `transformers.AutoTokenizer` in domain or application layers.
    """

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return exact token count for the target tokenizer."""

    @abstractmethod
    def truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text cleanly to at most `max_tokens` tokens."""
