"""Hierarchical Hybrid Search & Cross-Encoder Reranking HTTP Route."""

from uuid import UUID
from fastapi import APIRouter, Depends

from meeting_mind.application.dto import SearchMeetingsInput
from meeting_mind.application.use_cases.search_meetings import SearchMeetingsUseCase
from meeting_mind.domain.entities import SearchFilter
from meeting_mind.domain.exceptions import ValidationError
from meeting_mind.presentation.api.dependencies import get_current_user_id, get_search_use_case
from meeting_mind.presentation.api.schemas import (
    SearchHttpRequest,
    SearchHttpResponse,
    SearchResultHttpItem,
)

router = APIRouter(prefix="/meetings", tags=["search"])


@router.post("/search", response_model=SearchHttpResponse)
async def search_meetings(
    payload: SearchHttpRequest,
    user_id: UUID = Depends(get_current_user_id),
    use_case: SearchMeetingsUseCase = Depends(get_search_use_case),
):
    domain_filter = None
    if payload.filters is not None:
        try:
            domain_filter = SearchFilter(
                platform=payload.filters.platform,
                date_from=payload.filters.date_from,
                date_to=payload.filters.date_to,
                participants=tuple(payload.filters.participants),
                tags=tuple(payload.filters.tags),
            )
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

    cmd = SearchMeetingsInput(
        user_id=user_id,
        query=payload.query,
        top_k=payload.top_k,
        candidate_k=payload.candidate_k,
        branch_limit=payload.branch_limit,
        max_chunks_per_meeting=payload.max_chunks_per_meeting,
        filters=domain_filter,
    )
    out = await use_case.execute(cmd)

    return SearchHttpResponse(
        query=out.query,
        total_candidates=out.total_candidates,
        results=[
            SearchResultHttpItem(
                chunk_id=r.chunk.chunk_id,
                meeting_id=r.chunk.meeting_id,
                meeting_title=r.meeting_title,
                meeting_date=r.meeting_date,
                platform=r.platform,
                section_title=r.chunk.section_title,
                context_prefix=r.chunk.context_prefix,
                enrichment_mode=r.chunk.enrichment_mode,
                content=r.chunk.content,
                rrf_score=r.rrf_score,
                rerank_score=r.rerank_score,
                signal_ranks=dict(r.signal_ranks),
            )
            for r in out.results
        ],
    )
