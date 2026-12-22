"""Dense Embedding Adapter using BAAI/bge-large-en-v1.5 (1024-d, GTX 1650 BF16)."""

import logging
from typing import List
import torch
from sentence_transformers import SentenceTransformer

from meeting_mind.domain.exceptions import EmbeddingError
from meeting_mind.domain.ports.embedder import DenseEmbedder
from meeting_mind.infrastructure.ml.dtype_utils import resolve_device_and_dtype

logger = logging.getLogger(__name__)


class BgeLargeDenseEmbedder(DenseEmbedder):
    """Encodes passages and queries into L2-normalized 1024-dim vectors."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "cuda",
        dtype_name: str = "bfloat16",
        batch_size: int = 8,
    ) -> None:
        self._model_name = model_name
        self._device_name = device
        self._dtype_name = dtype_name
        self._batch_size = max(1, batch_size)
        self._model: SentenceTransformer | None = None
        self._resolved_device: str | None = None

    def _ensure_loaded(self) -> SentenceTransformer:
        if self._model is None:
            device, dtype = resolve_device_and_dtype(self._device_name, self._dtype_name)
            self._resolved_device = device
            logger.info("Loading DenseEmbedder %s on %s (%s)...", self._model_name, device, dtype)
            self._model = SentenceTransformer(
                self._model_name,
                device=device,
                model_kwargs={"dtype": dtype},
            )
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        try:
            model = self._ensure_loaded()
            with torch.inference_mode():
                # convert_to_tensor=True avoids BFloat16->NumPy errors and exposes .float() ([CRITICAL-1])
                embeddings = model.encode(
                    texts,
                    batch_size=self._batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_tensor=True,
                    device=self._resolved_device,
                )
            return embeddings.detach().cpu().float().tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Dense document embedding failed: {exc}") from exc

    def embed_query(self, query: str) -> List[float]:
        try:
            model = self._ensure_loaded()
            prefixed = f"{self.QUERY_PREFIX}{query}"
            with torch.inference_mode():
                embedding = model.encode(
                    prefixed,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_tensor=True,
                    device=self._resolved_device,
                )
            return embedding.detach().cpu().float().tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Dense query embedding failed: {exc}") from exc
