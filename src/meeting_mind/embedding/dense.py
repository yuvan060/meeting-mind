"""
Dense Embedding Wrapper (ADR-005)
Uses BAAI/bge-large-en-v1.5 via sentence-transformers.
"""

import logging
from typing import List, Union
import torch
from sentence_transformers import SentenceTransformer

from meeting_mind.config import settings

logger = logging.getLogger(__name__)

class DenseEmbedder:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.DENSE_MODEL_NAME
        # Fallback to CPU if CUDA is requested but not available
        requested_device = device or settings.DENSE_DEVICE
        self.device = requested_device if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._model = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info(f"Loading dense model {self.model_name} on {self.device}...")
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Encodes document chunks into normalized 1024-d dense vectors.
        """
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Encodes search query with BGE instruction prefix.
        """
        prefixed_query = self.QUERY_PREFIX + query
        embedding = self.model.encode(
            prefixed_query,
            normalize_embeddings=True,
            device=self.device
        )
        return embedding.tolist()
