"""Cross-Encoder Reranker Adapter using BAAI/bge-reranker-v2-m3 (GTX 1650 BF16, bs=4)."""

import logging
from typing import List
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from meeting_mind.domain.exceptions import EmbeddingError
from meeting_mind.domain.ports.reranker import Reranker
from meeting_mind.infrastructure.ml.dtype_utils import resolve_device_and_dtype

logger = logging.getLogger(__name__)


class BgeCrossEncoderReranker(Reranker):
    """
    Re-scores (query, candidate_text) pairs in bounded mini-batches using BF16 GPU inference.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda",
        dtype_name: str = "bfloat16",
        batch_size: int = 4,
        max_length: int = 1024,
    ) -> None:
        self._model_name = model_name
        self._device_name = device
        self._dtype_name = dtype_name
        self._batch_size = max(1, batch_size)
        self._max_length = max_length
        self._tokenizer = None
        self._model = None
        self._resolved_device: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            device, dtype = resolve_device_and_dtype(self._device_name, self._dtype_name)
            self._resolved_device = device
            logger.info("Loading Reranker %s on %s (%s)...", self._model_name, device, dtype)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = (
                AutoModelForSequenceClassification.from_pretrained(self._model_name, dtype=dtype)
                .to(device)
                .eval()
            )

    def rerank(self, query: str, candidate_texts: List[str]) -> List[float]:
        if not candidate_texts:
            return []
        try:
            self._ensure_loaded()
            assert self._tokenizer is not None and self._model is not None and self._resolved_device is not None

            all_scores: List[float] = []
            for start in range(0, len(candidate_texts), self._batch_size):
                batch_texts = candidate_texts[start : start + self._batch_size]
                pairs = [[query, text] for text in batch_texts]

                inputs = self._tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._resolved_device)

                with torch.inference_mode():
                    logits = self._model(**inputs, return_dict=True).logits
                    if logits.ndim == 2 and logits.shape[1] == 1:
                        logits_1d = logits.squeeze(1)
                    elif logits.ndim == 1:
                        logits_1d = logits
                    else:
                        raise EmbeddingError(
                            f"Expected single-logit cross-encoder output, got shape {tuple(logits.shape)}."
                        )
                    probs = torch.sigmoid(logits_1d.float()).detach().cpu().tolist()

                all_scores.extend(round(float(p), 6) for p in probs)

            return all_scores
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Cross-encoder reranking failed: {exc}") from exc
