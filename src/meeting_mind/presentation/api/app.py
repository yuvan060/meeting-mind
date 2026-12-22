"""FastAPI Application Factory (Single ML + DB Daemon)."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from meeting_mind.container import AppContainer
from meeting_mind.presentation.api.error_handlers import register_exception_handlers
from meeting_mind.presentation.api.routes import meetings, search


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    active_container = container or AppContainer()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        await active_container.startup()
        yield
        await active_container.shutdown()

    fastapi_app = FastAPI(
        title="Meeting Mind API",
        description="Meeting intelligence platform with hybrid embeddings, 4-way RRF, and cross-encoder reranking",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.container = active_container

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=active_container.settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    register_exception_handlers(fastapi_app)
    fastapi_app.include_router(meetings.router)
    fastapi_app.include_router(search.router)

    @fastapi_app.get("/health")
    async def health_check():
        return {"status": "ok", "service": "meeting-mind"}

    return fastapi_app
