"""Meeting Lifecycle Management Use Case (Get / List / Delete)."""

from typing import List, Optional
from uuid import UUID

from meeting_mind.domain.entities import Meeting
from meeting_mind.domain.exceptions import ValidationError
from meeting_mind.domain.ports.repository import MeetingRepository


class ManageMeetingsUseCase:
    """Handles non-search CRUD queries scoped strictly by user_id."""

    def __init__(self, repository: MeetingRepository) -> None:
        self._repository = repository

    async def get_meeting(self, user_id: UUID, meeting_id: UUID) -> Optional[Meeting]:
        return await self._repository.get_meeting(user_id=user_id, meeting_id=meeting_id)

    async def list_meetings(
        self,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Meeting]:
        if limit <= 0 or limit > 100:
            raise ValidationError("limit must be between 1 and 100.")
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        return await self._repository.list_meetings(user_id=user_id, limit=limit, offset=offset)

    async def delete_meeting(self, user_id: UUID, meeting_id: UUID) -> bool:
        return await self._repository.delete_meeting(user_id=user_id, meeting_id=meeting_id)
