from typing import List, Optional, Dict, Any
from uuid import UUID
from pydantic import BaseModel, Field

class SearchQuery(BaseModel):
    query: str = Field(..., description="The search query or question")
    top_k: int = Field(5, description="Final number of top reranked chunks to return")
    candidate_k: int = Field(20, description="Number of candidate chunks to retrieve before cross-encoder reranking")
    meeting_boost_weight: float = Field(0.25, description="Score boost multiplier for chunks from meetings matching the query")
    filter_user_id: Optional[UUID] = Field(None, description="Filter results by specific user ID")
    filter_tags: Optional[List[str]] = Field(None, description="Optional tag filters")

class ScoredChunk(BaseModel):
    chunk_id: UUID
    meeting_id: UUID
    meeting_title: str
    section_title: Optional[str] = None
    content: str
    context_prefix: Optional[str] = None
    initial_score: float = Field(..., description="Hybrid search score (dense + sparse + meeting boost)")
    rerank_score: Optional[float] = Field(None, description="Cross-encoder relevance score (0.0 to 1.0)")
    metadata: Dict[str, Any] = Field(default_factory=dict)

class SearchResponse(BaseModel):
    query: str
    total_candidates: int
    results: List[ScoredChunk]
