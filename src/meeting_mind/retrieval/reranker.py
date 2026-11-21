"""
Cross-Encoder Reranker (ADR-004, ADR-005)
Uses BAAI/bge-reranker-v2-m3 to re-score query-candidate pairs.
Runs on CPU by default (Option A) to prevent VRAM competition with bge-large.
"""

import logging
import math
from typing import List, Tuple
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from meeting_mind.config import settings

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.device = device or settings.RERANKER_DEVICE
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            logger.info(f"Loading Cross-Encoder {self.model_name} on {self.device}...")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    def rerank(self, query: str, candidates: List[str]) -> List[float]:
        """
        Computes relevance scores for (query, document) pairs using joint cross-attention.
        Returns sigmoid-normalized relevance scores between 0.0 and 1.0.
        """
        if not candidates:
            return []

        self._load()
        pairs = [[query, text] for text in candidates]

        with torch.no_grad():
            inputs = self._tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            scores = self._model(**inputs, return_dict=True).logits.view(-1).float()

        # Apply sigmoid to normalize logit scores to [0.0, 1.0]
        sigmoid_scores = [1.0 / (1.0 + math.exp(-s.item())) for s in scores]
        return sigmoid_scores
