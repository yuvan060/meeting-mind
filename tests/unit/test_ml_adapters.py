"""Unit tests for ML adapters (BGE Dense, SPLADE, CrossEncoder, dtype_utils) using mocks."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
import torch

from meeting_mind.domain.entities import SparseVector
from meeting_mind.domain.exceptions import EmbeddingError
from meeting_mind.infrastructure.ml.bge_dense import BgeLargeDenseEmbedder
from meeting_mind.infrastructure.ml.bge_reranker import BgeCrossEncoderReranker
from meeting_mind.infrastructure.ml.dtype_utils import resolve_device_and_dtype
from meeting_mind.infrastructure.ml.splade_sparse import SpladeSparseEmbedder


def test_resolve_device_and_dtype_guards_cuda_and_indexed_devices():
    with patch("meeting_mind.infrastructure.ml.dtype_utils.torch.cuda.is_available", return_value=False):
        with pytest.raises(EmbeddingError):
            resolve_device_and_dtype("cuda", "bfloat16")
        with pytest.raises(EmbeddingError):
            resolve_device_and_dtype("cuda:0", "bfloat16")

    assert resolve_device_and_dtype("cpu", "bfloat16") == ("cpu", torch.float32)

    with patch("meeting_mind.infrastructure.ml.dtype_utils.torch.cuda.is_available", return_value=True):
        assert resolve_device_and_dtype("cuda:0", "bfloat16") == ("cuda:0", torch.bfloat16)


def test_bge_dense_embedder_requests_tensor_and_casts_bfloat16():
    mock_model = MagicMock()
    mock_model.encode.side_effect = [
        torch.tensor([[0.6, 0.8], [1.0, 0.0]], dtype=torch.bfloat16),
        torch.tensor([0.5, 0.5], dtype=torch.bfloat16),
    ]

    embedder = BgeLargeDenseEmbedder(device="cpu", dtype_name="float32", batch_size=4)
    embedder._model = mock_model
    embedder._resolved_device = "cpu"

    assert embedder.embed_documents([]) == []

    docs = embedder.embed_documents(["hello", "world"])
    assert len(docs) == 2
    assert isinstance(docs[0][0], float)
    _, kwargs = mock_model.encode.call_args_list[0]
    assert kwargs["convert_to_tensor"] is True
    assert kwargs["batch_size"] == 4

    q = embedder.embed_query("auth")
    assert isinstance(q, list) and len(q) == 2
    q_args, q_kwargs = mock_model.encode.call_args_list[1]
    assert q_args[0].startswith(BgeLargeDenseEmbedder.QUERY_PREFIX)
    assert q_kwargs["convert_to_tensor"] is True


def test_splade_embedder_masks_padding_before_pool_and_returns_sparse_vector():
    embedder = SpladeSparseEmbedder(device="cpu", dtype_name="float32", min_weight=0.1)

    def fake_tokenizer(batch, **kwargs):
        # 2 tokens in seq: token 0 active, token 1 padding
        enc = {
            "input_ids": torch.tensor([[101, 0]] * len(batch)),
            "attention_mask": torch.tensor([[1, 0]] * len(batch)),
        }
        return SimpleNamespace(**enc, to=lambda dev: enc)

    class FakeTokenBatch(dict):
        def to(self, dev):
            return self

    def fake_tok_callable(batch, **kwargs):
        return FakeTokenBatch(
            {
                "input_ids": torch.tensor([[101, 0]] * len(batch)),
                "attention_mask": torch.tensor([[1, 0]] * len(batch)),
            }
        )

    fake_logits = torch.zeros((1, 2, 30522), dtype=torch.float32)
    fake_logits[0, 0, 42] = 2.0   # active token -> log1p(2.0) ~= 1.0986
    fake_logits[0, 1, 99] = 10.0  # padding token -> MUST be masked out!

    mock_model = MagicMock(return_value=SimpleNamespace(logits=fake_logits))
    embedder._tokenizer = fake_tok_callable
    embedder._model = mock_model
    embedder._resolved_device = "cpu"

    assert embedder.embed_documents([]) == []
    sv = embedder.embed_query("test")
    assert isinstance(sv, SparseVector)
    assert 42 in sv.weights
    assert 99 not in sv.weights  # padding token never leaks!


def test_reranker_validates_logit_shape_and_applies_sigmoid():
    reranker = BgeCrossEncoderReranker(device="cpu", dtype_name="float32", batch_size=2)

    class FakeBatch(dict):
        def to(self, dev):
            return self

    reranker._tokenizer = lambda pairs, **kw: FakeBatch({"input_ids": torch.ones((len(pairs), 4), dtype=torch.long)})
    reranker._resolved_device = "cpu"
    reranker._model = MagicMock(
        return_value=SimpleNamespace(logits=torch.tensor([[2.0], [-2.0]], dtype=torch.float32))
    )

    assert reranker.rerank("q", []) == []
    scores = reranker.rerank("q", ["doc1", "doc2"])
    assert len(scores) == 2
    assert scores[0] > 0.85 and scores[1] < 0.15

    # Reject multi-class logits (>1 column)
    reranker._model = MagicMock(
        return_value=SimpleNamespace(logits=torch.tensor([[1.0, 2.0]], dtype=torch.float32))
    )
    with pytest.raises(EmbeddingError):
        reranker.rerank("q", ["doc1"])
