"""
Composition Root (Dependency Injection Container).

The single module in the application that knows concrete adapters and wires them
into pure Application Use Cases. Zero business logic lives here.
"""

import asyncio
from typing import Optional

from meeting_mind.application.services.fusion import FourWayRRFFusion
from meeting_mind.application.use_cases.ingest_meeting import IngestMeetingUseCase
from meeting_mind.application.use_cases.manage_meetings import ManageMeetingsUseCase
from meeting_mind.application.use_cases.search_meetings import SearchMeetingsUseCase
from meeting_mind.infrastructure.chunking.composite import CompositeMeetingChunker
from meeting_mind.infrastructure.chunking.token_counter import HuggingFaceTokenCounter
from meeting_mind.infrastructure.config import Settings
from meeting_mind.infrastructure.enrichment.gemini import GeminiBatchedContextEnricher
from meeting_mind.infrastructure.enrichment.metadata_fallback import DeterministicMetadataEnricher
from meeting_mind.infrastructure.ml.bge_dense import BgeLargeDenseEmbedder
from meeting_mind.infrastructure.ml.bge_reranker import BgeCrossEncoderReranker
from meeting_mind.infrastructure.ml.splade_sparse import SpladeSparseEmbedder
from meeting_mind.infrastructure.persistence.postgres.pool import PostgresPool
from meeting_mind.infrastructure.persistence.postgres.repository import PostgresMeetingRepository


class AppContainer:
    """Holds wired application services and manages infrastructure lifecycle."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        self.pool = PostgresPool(database_url=self.settings.DATABASE_URL)
        self.repository = PostgresMeetingRepository(
            pool=self.pool,
            hnsw_ef_search=self.settings.HNSW_EF_SEARCH,
            hnsw_iterative_scan=self.settings.HNSW_ITERATIVE_SCAN,
        )

        self.token_counter = HuggingFaceTokenCounter(model_name=self.settings.DENSE_MODEL_NAME)
        self.chunker = CompositeMeetingChunker(
            token_counter=self.token_counter,
            max_chunk_tokens=self.settings.MAX_CHUNK_TOKENS,
        )

        self.fallback_enricher = DeterministicMetadataEnricher(
            token_counter=self.token_counter,
            max_prefix_tokens=self.settings.MAX_PREFIX_TOKENS,
        )
        self.enricher = GeminiBatchedContextEnricher(
            fallback=self.fallback_enricher,
            token_counter=self.token_counter,
            api_key=self.settings.GEMINI_API_KEY,
            model_name=self.settings.GEMINI_MODEL,
            enabled=self.settings.ENABLE_CLOUD_ENRICHMENT,
            max_prefix_tokens=self.settings.MAX_PREFIX_TOKENS,
        )

        self.dense_embedder = BgeLargeDenseEmbedder(
            model_name=self.settings.DENSE_MODEL_NAME,
            device=self.settings.DENSE_DEVICE,
            dtype_name=self.settings.TORCH_DTYPE,
            batch_size=self.settings.DENSE_BATCH_SIZE,
        )
        self.sparse_embedder = SpladeSparseEmbedder(
            model_name=self.settings.SPARSE_MODEL_NAME,
            device=self.settings.SPARSE_DEVICE,
            dtype_name=self.settings.TORCH_DTYPE,
        )
        self.reranker = BgeCrossEncoderReranker(
            model_name=self.settings.RERANKER_MODEL_NAME,
            device=self.settings.RERANKER_DEVICE,
            dtype_name=self.settings.TORCH_DTYPE,
            batch_size=self.settings.RERANKER_BATCH_SIZE,
        )

        self.fusion = FourWayRRFFusion()
        # Shared GPU semaphore prevents concurrent ingestion & search CUDA OOM on 4 GB VRAM
        self.gpu_semaphore = asyncio.Semaphore(1)

        self.ingest_use_case = IngestMeetingUseCase(
            chunker=self.chunker,
            enricher=self.enricher,
            dense_embedder=self.dense_embedder,
            sparse_embedder=self.sparse_embedder,
            token_counter=self.token_counter,
            repository=self.repository,
            max_embed_tokens=self.settings.MAX_EMBED_TOKENS,
            gpu_semaphore=self.gpu_semaphore,
        )
        self.search_use_case = SearchMeetingsUseCase(
            dense_embedder=self.dense_embedder,
            sparse_embedder=self.sparse_embedder,
            repository=self.repository,
            fusion=self.fusion,
            reranker=self.reranker,
            gpu_semaphore=self.gpu_semaphore,
        )
        self.manage_use_case = ManageMeetingsUseCase(repository=self.repository)

    async def startup(self) -> None:
        await self.pool.open()

    async def shutdown(self) -> None:
        await self.pool.close()
