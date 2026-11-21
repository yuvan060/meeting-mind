"""
Sparse Embedding Wrapper (ADR-005)
Uses SPLADE (naver/splade-cocondenser-ensembledistil) for learned sparse representations with term expansion.
Runs on CPU by default (Option A) to preserve GPU VRAM for bge-large.
"""

import logging
from typing import Dict, List, Tuple
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from meeting_mind.config import settings

logger = logging.getLogger(__name__)

class SparseEmbedder:
    VOCAB_SIZE = 30522

    def __init__(self, model_name: str = None, device: str = None):
        self.model_name = model_name or settings.SPARSE_MODEL_NAME
        self.device = device or settings.SPARSE_DEVICE
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            logger.info(f"Loading SPLADE sparse model {self.model_name} on {self.device}...")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()

    def _encode_text(self, text: str) -> Dict[int, float]:
        """
        Computes SPLADE token weights via max-pooling over log(1 + ReLU(logits)).
        Returns a dict of {token_id: float_weight} for non-zero weights.
        """
        self._load()
        tokens = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            output = self._model(**tokens)
            logits = output.logits
            # Log(1 + ReLU(x)) formulation
            relu_log = torch.log(1 + torch.relu(logits))
            # Max pooling across sequence length dimension (dim 1)
            sparse_vec = torch.max(relu_log * tokens.attention_mask.unsqueeze(-1), dim=1)[0].squeeze()

        # Extract non-zero weights
        non_zero_indices = torch.nonzero(sparse_vec).squeeze()
        if non_zero_indices.ndim == 0:
            non_zero_indices = non_zero_indices.unsqueeze(0)

        weights = {}
        for idx in non_zero_indices:
            token_id = int(idx.item())
            weight = float(sparse_vec[idx].item())
            if weight > 0.05:  # threshold small noise values
                weights[token_id] = round(weight, 4)

        return weights

    def embed_documents(self, texts: List[str]) -> List[str]:
        """
        Encodes texts into pgvector-compatible sparsevec string representations.
        Format: '{index:value,index:value}/dim' (Note: pgvector uses 1-based indexing for sparsevec)
        """
        results = []
        for text in texts:
            weights_dict = self._encode_text(text)
            pg_sparse = self.to_pgvector_sparse(weights_dict)
            results.append(pg_sparse)
        return results

    def embed_query(self, query: str) -> str:
        """
        Encodes query string into pgvector-compatible sparsevec format.
        """
        weights_dict = self._encode_text(query)
        return self.to_pgvector_sparse(weights_dict)

    @classmethod
    def to_pgvector_sparse(cls, weights: Dict[int, float]) -> str:
        """
        Converts 0-based {token_id: weight} to pgvector 1-based sparse string:
        '{1:0.5,23:1.2}/30522'
        """
        if not weights:
            return f"{{}}/{cls.VOCAB_SIZE}"
        # pgvector sparsevec uses 1-based indexing: (token_id + 1)
        pairs = [f"{token_id + 1}:{weight}" for token_id, weight in sorted(weights.items())]
        return f"{{{','.join(pairs)}}}/{cls.VOCAB_SIZE}"
