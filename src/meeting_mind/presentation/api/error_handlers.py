"""Maps Domain Exceptions cleanly to HTTP status codes without leaking internal traces."""

import logging
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from meeting_mind.domain.exceptions import (
    DuplicateMeetingError,
    EmbeddingError,
    EmptyContentError,
    MeetingMindError,
    StorageError,
    ValidationError,
)

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(EmptyContentError)
    @app.exception_handler(ValidationError)
    async def handle_validation_error(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.exception_handler(DuplicateMeetingError)
    async def handle_duplicate_error(_: Request, exc: DuplicateMeetingError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(StorageError)
    @app.exception_handler(MeetingMindError)
    async def handle_internal_domain_error(_: Request, exc: MeetingMindError) -> JSONResponse:
        logger.exception("Domain/Infrastructure error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal processing or storage error occurred."},
        )
