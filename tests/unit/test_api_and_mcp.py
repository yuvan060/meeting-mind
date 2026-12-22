"""Unit tests for FastAPI HTTP routes and thin httpx MCP client using mocked container."""

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
import pytest

from meeting_mind.application.services.fusion import FourWayRRFFusion
from meeting_mind.application.use_cases.ingest_meeting import IngestMeetingUseCase
from meeting_mind.application.use_cases.manage_meetings import ManageMeetingsUseCase
from meeting_mind.application.use_cases.search_meetings import SearchMeetingsUseCase
from meeting_mind.domain.entities import MeetingChunk, SearchFilter
from meeting_mind.domain.exceptions import StorageError
from meeting_mind.infrastructure.config import Settings
from meeting_mind.presentation.api.app import create_app
from meeting_mind.presentation.mcp.server import MeetingMindApiClient, build_mcp_server

from tests.unit.test_use_cases import (
    FakeChunker,
    FakeDenseEmbedder,
    FakeEnricher,
    FakeReranker,
    FakeSparseEmbedder,
    FakeTokenCounter,
    InMemoryMeetingRepository,
)


class FakeAppContainer:
    """Test double matching AppContainer without Postgres or GPU dependencies."""

    def __init__(self) -> None:
        self.settings = Settings(DEFAULT_USER_ID=uuid4())
        self.repository = InMemoryMeetingRepository()
        self.gpu_semaphore = asyncio.Semaphore(1)
        dense = FakeDenseEmbedder()
        sparse = FakeSparseEmbedder()
        tc = FakeTokenCounter()
        reranker = FakeReranker({"OAuth2": 0.96})

        self.ingest_use_case = IngestMeetingUseCase(
            chunker=FakeChunker(),
            enricher=FakeEnricher(),
            dense_embedder=dense,
            sparse_embedder=sparse,
            token_counter=tc,
            repository=self.repository,
            gpu_semaphore=self.gpu_semaphore,
        )
        self.search_use_case = SearchMeetingsUseCase(
            dense_embedder=dense,
            sparse_embedder=sparse,
            repository=self.repository,
            fusion=FourWayRRFFusion(),
            reranker=reranker,
            gpu_semaphore=self.gpu_semaphore,
        )
        self.manage_use_case = ManageMeetingsUseCase(repository=self.repository)

    async def startup(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass


def test_fastapi_crud_idempotency_and_search_flow():
    container = FakeAppContainer()
    app = create_app(container=container)  # type: ignore[arg-type]

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        payload = {
            "title": "Auth Review",
            "raw_content": "We picked OAuth2 PKCE.",
            "platform": "zoom",
            "participants": [{"name": "Alice"}],
            "tags": ["auth"],
        }
        r1 = client.post("/meetings", json=payload)
        assert r1.status_code == 201
        body1 = r1.json()
        assert body1["duplicate"] is False
        assert body1["chunk_count"] == 2
        meeting_id = body1["meeting"]["meeting_id"]

        # Duplicate upload returns 200 OK with duplicate=True and actual stored chunk_count
        r2 = client.post("/meetings", json=payload)
        assert r2.status_code == 200
        assert r2.json()["duplicate"] is True
        assert r2.json()["chunk_count"] == 2
        assert r2.json()["meeting"]["meeting_id"] == meeting_id

        # Invalid candidate_k < top_k returns 400 (no silent clamping)
        bad_search = client.post("/meetings/search", json={"query": "OAuth2", "top_k": 5, "candidate_k": 2})
        assert bad_search.status_code == 400

        # Invalid date_from > date_to returns 400
        bad_dates = client.post(
            "/meetings/search",
            json={
                "query": "OAuth2",
                "filters": {"date_from": "2026-12-25T00:00:00Z", "date_to": "2026-12-01T00:00:00Z"},
            },
        )
        assert bad_dates.status_code == 400

        # List & Get
        listed = client.get("/meetings").json()
        assert len(listed) == 1
        assert client.get(f"/meetings/{meeting_id}").status_code == 200

        # Search
        s = client.post("/meetings/search", json={"query": "OAuth2", "top_k": 2})
        assert s.status_code == 200
        assert s.json()["results"][0]["rerank_score"] == 0.96

        # Delete & verify 404 after delete
        assert client.delete(f"/meetings/{meeting_id}").status_code == 204
        assert client.get(f"/meetings/{meeting_id}").status_code == 404


def test_fastapi_sanitizes_internal_storage_errors():
    container = FakeAppContainer()

    async def broken_list(*args, **kwargs):
        raise StorageError("FATAL: secret pg connection string leaked")

    container.manage_use_case.list_meetings = broken_list  # type: ignore[method-assign]
    app = create_app(container=container)  # type: ignore[arg-type]

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/meetings")
        assert resp.status_code == 500
        assert "secret pg connection" not in resp.json()["detail"]


@pytest.mark.asyncio
async def test_thin_mcp_client_forwards_to_fastapi_asgi_app():
    container = FakeAppContainer()
    app = create_app(container=container)  # type: ignore[arg-type]
    transport = httpx.ASGITransport(app=app)
    api_client = MeetingMindApiClient(base_url="http://testserver", transport=transport)
    mcp_server = build_mcp_server(api_client)

    tools = await mcp_server.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {"search_meetings", "ingest_meeting", "list_meetings", "get_meeting", "delete_meeting"}

    # Invoke tools directly through MCPServer -> httpx -> FastAPI -> UseCase -> Repo
    ingest_res = await mcp_server.call_tool(
        "ingest_meeting",
        {
            "title": "MCP Sync",
            "raw_content": "We picked OAuth2 PKCE.",
            "participants": ["Bob"],
            "tags": ["mcp"],
        },
    )
    assert ingest_res.is_error is False
    assert "Indexed meeting 'MCP Sync'" in ingest_res.content[0].text

    search_res = await mcp_server.call_tool("search_meetings", {"query": "OAuth2", "top_k": 2})
    assert search_res.is_error is False
    assert "0.96" in search_res.content[0].text

    listed = await api_client.list_meetings()
    assert len(listed) == 1
    mid = listed[0]["meeting_id"]

    get_res = await mcp_server.call_tool("get_meeting", {"meeting_id": mid})
    assert get_res.is_error is False
    assert "MCP Sync" in get_res.content[0].text
    assert "Bob" in get_res.content[0].text

    del_res = await mcp_server.call_tool("delete_meeting", {"meeting_id": mid})
    assert del_res.is_error is False
    assert "Deleted meeting" in del_res.content[0].text
    assert await api_client.delete_meeting(mid) is False

    # Verify unreachable FastAPI and read timeouts return is_error=True properly
    def _raise_connect_error(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    def _raise_read_timeout(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("")

    down_client = MeetingMindApiClient(
        base_url="http://testserver-down",
        transport=httpx.MockTransport(_raise_connect_error),
    )
    down_mcp = build_mcp_server(down_client)
    err_res = await down_mcp.call_tool("search_meetings", {"query": "test"})
    assert err_res.is_error is True
    assert "unreachable" in err_res.content[0].text
    await down_client.aclose()

    timeout_client = MeetingMindApiClient(
        base_url="http://testserver-slow",
        transport=httpx.MockTransport(_raise_read_timeout),
    )
    timeout_mcp = build_mcp_server(timeout_client)
    timeout_res = await timeout_mcp.call_tool("search_meetings", {"query": "test"})
    assert timeout_res.is_error is True
    assert "timed out (ReadTimeout)" in timeout_res.content[0].text
    await timeout_client.aclose()
    await api_client.aclose()
