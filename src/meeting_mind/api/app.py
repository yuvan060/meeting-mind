"""
FastAPI Application Entrypoint
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from meeting_mind.api.routes import meetings, search
from meeting_mind.db.connection import db

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: connect DB
    await db.connect()
    yield
    # Shutdown: close DB
    await db.disconnect()

app = FastAPI(
    title="Meeting Mind API",
    description="Meeting intelligence platform with hybrid embedding storage and cross-encoder reranking",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(meetings.router)
app.include_router(search.router)

@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "meeting-mind"}
