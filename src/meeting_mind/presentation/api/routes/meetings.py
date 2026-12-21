"""Meeting Ingestion and Lifecycle CRUD HTTP Routes."""

from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from meeting_mind.application.dto import IngestMeetingInput, ParticipantInput
from meeting_mind.application.use_cases.ingest_meeting import IngestMeetingUseCase
from meeting_mind.application.use_cases.manage_meetings import ManageMeetingsUseCase
from meeting_mind.domain.entities import Meeting
from meeting_mind.presentation.api.dependencies import (
    get_current_user_id,
    get_ingest_use_case,
    get_manage_use_case,
)
from meeting_mind.presentation.api.schemas import (
    MeetingHttpResponse,
    MeetingIngestHttpRequest,
    MeetingIngestHttpResponse,
    ParticipantPayload,
)

router = APIRouter(prefix="/meetings", tags=["meetings"])


def _to_http_meeting(m: Meeting) -> MeetingHttpResponse:
    return MeetingHttpResponse(
        meeting_id=m.meeting_id,
        user_id=m.user_id,
        title=m.title,
        description=m.description,
        platform=m.platform,
        meeting_date=m.meeting_date,
        participants=[ParticipantPayload(name=p.name, email=p.email) for p in m.participants],
        tags=list(m.tags),
        created_at=m.created_at,
    )


@router.post("", response_model=MeetingIngestHttpResponse, status_code=status.HTTP_201_CREATED)
async def ingest_meeting(
    payload: MeetingIngestHttpRequest,
    response: Response,
    user_id: UUID = Depends(get_current_user_id),
    use_case: IngestMeetingUseCase = Depends(get_ingest_use_case),
):
    cmd = IngestMeetingInput(
        user_id=user_id,
        title=payload.title,
        raw_content=payload.raw_content,
        description=payload.description,
        platform=payload.platform,
        meeting_date=payload.meeting_date,
        participants=tuple(ParticipantInput(name=p.name, email=p.email) for p in payload.participants),
        tags=tuple(payload.tags),
    )
    out = await use_case.execute(cmd)
    if out.duplicate:
        response.status_code = status.HTTP_200_OK
    return MeetingIngestHttpResponse(
        meeting=_to_http_meeting(out.meeting),
        chunk_count=out.chunk_count,
        duplicate=out.duplicate,
    )


@router.get("", response_model=List[MeetingHttpResponse])
async def list_meetings(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user_id: UUID = Depends(get_current_user_id),
    use_case: ManageMeetingsUseCase = Depends(get_manage_use_case),
):
    meetings = await use_case.list_meetings(user_id=user_id, limit=limit, offset=offset)
    return [_to_http_meeting(m) for m in meetings]


@router.get("/{meeting_id}", response_model=MeetingHttpResponse)
async def get_meeting(
    meeting_id: UUID,
    user_id: UUID = Depends(get_current_user_id),
    use_case: ManageMeetingsUseCase = Depends(get_manage_use_case),
):
    meeting = await use_case.get_meeting(user_id=user_id, meeting_id=meeting_id)
    if meeting is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Meeting not found.")
    return _to_http_meeting(meeting)


@router.delete("/{meeting_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_meeting(
    meeting_id: UUID,
    user_id: UUID = Depends(get_current_user_id),
    use_case: ManageMeetingsUseCase = Depends(get_manage_use_case),
):
    deleted = await use_case.delete_meeting(user_id=user_id, meeting_id=meeting_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Meeting not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
