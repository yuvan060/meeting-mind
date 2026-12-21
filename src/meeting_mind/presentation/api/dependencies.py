"""FastAPI Dependency Injection helpers resolving from app.state.container."""

from uuid import UUID
from fastapi import Request

from meeting_mind.application.use_cases.ingest_meeting import IngestMeetingUseCase
from meeting_mind.application.use_cases.manage_meetings import ManageMeetingsUseCase
from meeting_mind.application.use_cases.search_meetings import SearchMeetingsUseCase
from meeting_mind.container import AppContainer


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_current_user_id(request: Request) -> UUID:
    # Phase 1 single-tenant owner; Phase 2 replaces this with JWT token extraction
    return get_container(request).settings.DEFAULT_USER_ID


def get_ingest_use_case(request: Request) -> IngestMeetingUseCase:
    return get_container(request).ingest_use_case


def get_search_use_case(request: Request) -> SearchMeetingsUseCase:
    return get_container(request).search_use_case


def get_manage_use_case(request: Request) -> ManageMeetingsUseCase:
    return get_container(request).manage_use_case
