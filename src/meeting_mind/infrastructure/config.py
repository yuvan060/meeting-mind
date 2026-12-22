"""Application Settings loaded from .env (Infrastructure boundary)."""

from typing import List, Literal, Optional
from uuid import UUID
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # PostgreSQL + pgvector
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/meeting_mind"

    # Phase 1 non-nullable tenant owner UUID
    DEFAULT_USER_ID: UUID = UUID("00000000-0000-0000-0000-000000000001")

    # Contextual Enrichment (Batched Gemini + Privacy Toggle)
    ENABLE_CLOUD_ENRICHMENT: bool = True
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # ML Models & Verified GTX 1650 BF16 Configuration
    DENSE_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"
    SPARSE_MODEL_NAME: str = "naver/splade-cocondenser-ensembledistil"
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"

    DENSE_DEVICE: str = "cuda"
    SPARSE_DEVICE: str = "cuda"
    RERANKER_DEVICE: str = "cuda"
    TORCH_DTYPE: str = "bfloat16"
    DENSE_BATCH_SIZE: int = 8
    RERANKER_BATCH_SIZE: int = 4

    # WordPiece Token Budgets (leaving room for [CLS]/[SEP] inside 512 ceiling)
    MAX_CHUNK_TOKENS: int = 380
    MAX_PREFIX_TOKENS: int = 100
    MAX_EMBED_TOKENS: int = 510

    # pgvector HNSW Query Tuning (ADR-007 empirical defaults: ef_search >= branch_limit, iterative_scan on)
    HNSW_EF_SEARCH: int = 80
    HNSW_ITERATIVE_SCAN: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"

    # FastAPI Server, CORS & Thin MCP Client
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    MCP_API_BASE_URL: str = "http://127.0.0.1:8000"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
