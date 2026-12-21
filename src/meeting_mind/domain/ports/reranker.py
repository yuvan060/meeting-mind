"""Cross-Encoder Reranking Port."""

from abc import ABC, abstractmethod
from typing import List


class Reranker(ABC):
    """
    Contract for scoring (query, candidate_text) pairs via joint cross-attention.

    Contract notes:
    - `rerank(query, [])` must return `[]`.
    - Returned scores are normalized to `[0.0, 1.0]` (e.g., via sigmoid).
    """

    @abstractmethod
    def rerank(self, query: str, candidate_texts: List[str]) -> List[float]:
        """Return relevance scores in [0.0, 1.0] aligned with candidate_texts."""
