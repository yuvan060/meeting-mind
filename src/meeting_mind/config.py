from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Database
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/meeting_mind"

    # LLM (Gemini) for contextual enrichment
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.0-flash"

    # Embedding & Reranking Models
    DENSE_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"
    SPARSE_MODEL_NAME: str = "naver/splade-cocondenser-ensembledistil"
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"

    # Hardware devices (Option A: 4 GB VRAM optimization)
    DENSE_DEVICE: str = "cuda"
    SPARSE_DEVICE: str = "cpu"
    RERANKER_DEVICE: str = "cpu"

    # Server Settings
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
