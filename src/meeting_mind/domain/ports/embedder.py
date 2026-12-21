"""Embedding Ports (Interface Segregation Principle)."""

from abc import ABC, abstractmethod
from typing import List

from meeting_mind.domain.entities import SparseVector


class DenseEmbedder(ABC):
    """
    Focused port for dense semantic embeddings (e.g., BAAI/bge-large-en-v1.5).

    Contract notes:
    - `embed_documents([])` must return `[]`.
    - Implementations handle any model-specific query instruction prefix inside `embed_query`.
    """

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Encode document chunks into dense vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Encode a search query into a dense vector."""


class SparseEmbedder(ABC):
    """
    Focused port for learned sparse embeddings (e.g., SPLADE).

    Contract notes:
    - `embed_documents([])` must return `[]`.
    """

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[SparseVector]:
        """Encode document chunks into SparseVector value objects."""

    @abstractmethod
    def embed_query(self, query: str) -> SparseVector:
        """Encode a search query into a SparseVector value object."""
