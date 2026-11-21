"""
Search API Route (ADR-004)
POST /meetings/search: Hierarchical Hybrid Search with Cross-Encoder Reranking
"""

import logging
from fastapi import APIRouter, HTTPException

from meeting_mind.models.search import SearchQuery, SearchResponse
from meeting_mind.retrieval.searcher import HybridSearcher

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/meetings", tags=["search"])
searcher = HybridSearcher()

@router.post("/search", response_model=SearchResponse)
async def search_meetings(query: SearchQuery):
    try:
        response = await searcher.search(query)
        return response
    except Exception as e:
        logger.exception("Error executing meeting search")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
