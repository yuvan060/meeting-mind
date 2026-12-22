"""Sparse Embedding Adapter using SPLADE (30,522-d WordPiece sparse vectors, GTX 1650 BF16)."""

import logging
from typing import Dict, List
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from meeting_mind.domain.entities import SparseVector
from meeting_mind.domain.exceptions import EmbeddingError
from meeting_mind.domain.ports.embedder import SparseEmbedder
from meeting_mind.infrastructure.ml.dtype_utils import resolve_device_and_dtype

logger = logging.getLogger(__name__)


class SpladeSparseEmbedder(SparseEmbedder):
    """
    Computes learned sparse term-expansion vectors as domain SparseVector value objects.

    Memory optimization ([HIGH-3]):
    Masks padding logits and pools max across seq_len BEFORE casting to float32,
    shrinking peak activation footprint on 4 GB VRAM from ~2 GB to ~1 MB.
    """

    VOCAB_SIZE = 30522

    def __init__(
        self,
        model_name: str = "naver/splade-cocondenser-ensembledistil",
        device: str = "cuda",
        dtype_name: str = "bfloat16",
        min_weight: float = 0.05,
        batch_size: int = 8,
    ) -> None:
        self._model_name = model_name
        self._device_name = device
        self._dtype_name = dtype_name
        self._min_weight = min_weight
        self._batch_size = max(1, batch_size)
        self._tokenizer = None
        self._model = None
        self._resolved_device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            device, dtype = resolve_device_and_dtype(self._device_name, self._dtype_name)
            self._resolved_device = device
            logger.info("Loading SparseEmbedder %s on %s (%s)...", self._model_name, device, dtype)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = (
                AutoModelForMaskedLM.from_pretrained(self._model_name, dtype=dtype)
                .to(device)
                .eval()
            )

    def _encode_batch(self, texts: List[str]) -> List[SparseVector]:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None and self._resolved_device is not None

        results: List[SparseVector] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            tokens = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self._resolved_device)

            with torch.inference_mode():
                logits = self._model(**tokens).logits
                mask = tokens["attention_mask"].bool().unsqueeze(-1)
                masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
                # Reduce seq_len BEFORE float32 cast & move once to CPU
                pooled = torch.log1p(
                    torch.relu(torch.max(masked_logits, dim=1).values.float())
                ).cpu()

            for row in pooled:
                active = torch.nonzero(row > self._min_weight, as_tuple=False).view(-1)
                idx_list = active.tolist()
                val_list = row[active].tolist()
                weights: Dict[int, float] = {
                    int(idx): round(float(val), 4)
                    for idx, val in zip(idx_list, val_list)
                }
                results.append(SparseVector(weights=weights, dimensions=self.VOCAB_SIZE))

        return results

    def embed_documents(self, texts: List[str]) -> List[SparseVector]:
        if not texts:
            return []
        try:
            return self._encode_batch(texts)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Sparse document embedding failed: {exc}") from exc

    def embed_query(self, query: str) -> SparseVector:
        try:
            return self._encode_batch([query])[0]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Sparse query embedding failed: {exc}") from exc
