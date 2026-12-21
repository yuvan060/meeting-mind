"""
Thin stdio MCP Server Adapter using MCP SDK v2 (`MCPServer`) (ADR-001, ADR-006).

Why a thin httpx client instead of loading ML models here?
Prevents dual-process GPU VRAM collisions on the 4 GB GTX 1650 and eliminates
multi-second cold starts when LLM agents spawn stdio child processes.
"""

from typing import Any, Dict, List, Optional

import httpx
from mcp.server.mcpserver import MCPServer

from meeting_mind.infrastructure.config import Settings


class MeetingMindApiClient:
    """HTTP client forwarding MCP tool invocations to the FastAPI daemon."""

    def __init__(
        self,
        base_url: str,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            transport=self._transport,
            timeout=self._timeout,
        )

    async def ingest_meeting(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        raw_participants = arguments.get("participants") or []
        participants = [
            {"name": p} if isinstance(p, str) else p
            for p in raw_participants
        ]
        payload = {
            "title": arguments["title"],
            "raw_content": arguments["raw_content"],
            "description": arguments.get("description"),
            "platform": arguments.get("platform", "unknown"),
            "participants": participants,
            "tags": arguments.get("tags") or [],
        }
        async with self._client() as client:
            resp = await client.post("/meetings", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def search_meetings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "query": arguments["query"],
            "top_k": int(arguments.get("top_k", 5)),
        }
        if arguments.get("max_chunks_per_meeting") is not None:
            payload["max_chunks_per_meeting"] = int(arguments["max_chunks_per_meeting"])
        if arguments.get("platform"):
            payload["filters"] = {"platform": arguments["platform"]}

        async with self._client() as client:
            resp = await client.post("/meetings/search", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def list_meetings(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        async with self._client() as client:
            resp = await client.get("/meetings", params={"limit": limit, "offset": offset})
            resp.raise_for_status()
            return resp.json()

    async def get_meeting(self, meeting_id: str) -> Dict[str, Any]:
        async with self._client() as client:
            resp = await client.get(f"/meetings/{meeting_id}")
            resp.raise_for_status()
            return resp.json()

    async def delete_meeting(self, meeting_id: str) -> bool:
        async with self._client() as client:
            resp = await client.delete(f"/meetings/{meeting_id}")
            if resp.status_code == 404:
                return False
            resp.raise_for_status()
            return True


def _format_api_error(base_url: str, exc: Exception) -> str:
    if isinstance(exc, httpx.ConnectError):
        return (
            f"Meeting Mind API server is unreachable at {base_url}. "
            "Start it first with `meeting-mind serve`."
        )
    if isinstance(exc, httpx.HTTPStatusError):
        return f"API error ({exc.response.status_code}): {exc.response.text}"
    return f"Unexpected MCP client error: {exc}"


def build_mcp_server(api_client: MeetingMindApiClient) -> MCPServer:
    mcp_app = MCPServer(
        name="meeting-mind",
        instructions=(
            "Search and manage meeting summaries using hybrid 4-way RRF search "
            "and cross-encoder reranking."
        ),
    )

    @mcp_app.tool(
        description=(
            "Search past meeting summaries using 4-way RRF hybrid search "
            "(dense semantic + SPLADE sparse + keyword + parent meeting) and cross-encoder reranking."
        )
    )
    async def search_meetings(
        query: str,
        top_k: int = 5,
        platform: Optional[str] = None,
        max_chunks_per_meeting: Optional[int] = None,
    ) -> str:
        try:
            data = await api_client.search_meetings(
                {
                    "query": query,
                    "top_k": top_k,
                    "platform": platform,
                    "max_chunks_per_meeting": max_chunks_per_meeting,
                }
            )
        except Exception as exc:
            return _format_api_error(api_client._base_url, exc)

        results = data.get("results", [])
        if not results:
            return "No relevant meeting chunks found."

        lines = [f"Found {len(results)} results (from {data.get('total_candidates', 0)} candidates):\n"]
        for idx, item in enumerate(results, 1):
            lines.append(
                f"### {idx}. {item['meeting_title']} — {item.get('section_title') or 'General'}\n"
                f"- **Platform**: {item['platform']} | **Date**: {item['meeting_date']}\n"
                f"- **Rerank Score**: {item['rerank_score']} | **RRF**: {item['rrf_score']}\n"
                f"- **Context**: {item.get('context_prefix') or 'N/A'}\n"
                f"- **Content**:\n{item['content']}\n"
            )
        return "\n".join(lines)

    @mcp_app.tool(
        description="Store and index a structured meeting summary (idempotent via content hash)."
    )
    async def ingest_meeting(
        title: str,
        raw_content: str,
        description: Optional[str] = None,
        platform: str = "unknown",
        participants: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> str:
        try:
            data = await api_client.ingest_meeting(
                {
                    "title": title,
                    "raw_content": raw_content,
                    "description": description,
                    "platform": platform,
                    "participants": participants or [],
                    "tags": tags or [],
                }
            )
        except Exception as exc:
            return _format_api_error(api_client._base_url, exc)

        m = data["meeting"]
        status_word = "Duplicate detected — returned existing" if data["duplicate"] else "Indexed"
        return (
            f"{status_word} meeting '{m['title']}' "
            f"(ID: {m['meeting_id']}, chunks: {data['chunk_count']})."
        )

    @mcp_app.tool(description="List stored meetings ordered by most recent date.")
    async def list_meetings(limit: int = 20, offset: int = 0) -> str:
        try:
            items = await api_client.list_meetings(limit=limit, offset=offset)
        except Exception as exc:
            return _format_api_error(api_client._base_url, exc)

        if not items:
            return "No meetings stored yet."
        return "\n".join(
            f"- **{m['title']}** (`{m['meeting_id']}`) — {m['platform']} on {m['meeting_date']}"
            for m in items
        )

    @mcp_app.tool(description="Get metadata details for a specific meeting by UUID.")
    async def get_meeting(meeting_id: str) -> str:
        try:
            m = await api_client.get_meeting(meeting_id)
        except Exception as exc:
            return _format_api_error(api_client._base_url, exc)

        participants = ", ".join(p["name"] for p in m.get("participants", [])) or "None"
        return (
            f"**{m['title']}** (`{m['meeting_id']}`)\n"
            f"Platform: {m['platform']} | Date: {m['meeting_date']}\n"
            f"Participants: {participants}\n"
            f"Tags: {', '.join(m.get('tags', [])) or 'None'}\n"
            f"Description: {m.get('description') or 'N/A'}"
        )

    @mcp_app.tool(description="Delete a meeting and its indexed chunks by UUID.")
    async def delete_meeting(meeting_id: str) -> str:
        try:
            deleted = await api_client.delete_meeting(meeting_id)
        except Exception as exc:
            return _format_api_error(api_client._base_url, exc)

        return (
            f"Deleted meeting `{meeting_id}`."
            if deleted
            else f"Meeting `{meeting_id}` not found."
        )

    return mcp_app


def main() -> None:
    settings = Settings()
    api_client = MeetingMindApiClient(base_url=settings.MCP_API_BASE_URL)
    mcp_app = build_mcp_server(api_client)
    mcp_app.run(transport="stdio")


if __name__ == "__main__":
    main()
