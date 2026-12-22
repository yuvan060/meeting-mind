"""
Thin stdio MCP Server Adapter using MCP SDK v2 (`MCPServer`) (ADR-001, ADR-006).

Why a thin httpx client instead of loading ML models here?
Prevents dual-process GPU VRAM collisions on the 4 GB GTX 1650 and eliminates
multi-second cold starts when LLM agents spawn stdio child processes.
"""

from typing import Any, Dict, List, Optional

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from meeting_mind.infrastructure.config import Settings


class MeetingMindApiClient:
    """Persistent HTTP client forwarding MCP tool invocations to the FastAPI daemon."""

    def __init__(
        self,
        base_url: str,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def base_url(self) -> str:
        return self._base_url

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                transport=self._transport,
                timeout=httpx.Timeout(self._timeout, connect=min(self._timeout, 5.0)),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def ingest_meeting(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        raw_participants = arguments.get("participants") or []
        participants = []
        for p in raw_participants:
            if isinstance(p, str):
                clean = p.strip()
                if clean:
                    participants.append({"name": clean})
            elif isinstance(p, dict) and str(p.get("name", "")).strip():
                participants.append({"name": str(p["name"]).strip(), "email": p.get("email")})

        payload: Dict[str, Any] = {
            "title": arguments["title"],
            "raw_content": arguments["raw_content"],
            "description": arguments.get("description"),
            "platform": arguments.get("platform", "unknown"),
            "participants": participants,
            "tags": [t.strip() for t in (arguments.get("tags") or []) if str(t).strip()],
        }
        if arguments.get("meeting_date"):
            payload["meeting_date"] = arguments["meeting_date"]

        resp = await self._get_client().post("/meetings", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def search_meetings(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "query": arguments["query"],
            "top_k": int(arguments.get("top_k", 5)),
        }
        if arguments.get("max_chunks_per_meeting") is not None:
            payload["max_chunks_per_meeting"] = int(arguments["max_chunks_per_meeting"])

        filters: Dict[str, Any] = {}
        if arguments.get("platform"):
            filters["platform"] = arguments["platform"]
        if arguments.get("date_from"):
            filters["date_from"] = arguments["date_from"]
        if arguments.get("date_to"):
            filters["date_to"] = arguments["date_to"]
        if arguments.get("participants"):
            filters["participants"] = arguments["participants"]
        if arguments.get("tags"):
            filters["tags"] = arguments["tags"]
        if filters:
            payload["filters"] = filters

        resp = await self._get_client().post("/meetings/search", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def list_meetings(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        resp = await self._get_client().get("/meetings", params={"limit": limit, "offset": offset})
        resp.raise_for_status()
        return resp.json()

    async def get_meeting(self, meeting_id: str) -> Dict[str, Any]:
        resp = await self._get_client().get(f"/meetings/{meeting_id}")
        resp.raise_for_status()
        return resp.json()

    async def delete_meeting(self, meeting_id: str) -> bool:
        resp = await self._get_client().delete(f"/meetings/{meeting_id}")
        if resp.status_code == 404:
            return False
        resp.raise_for_status()
        return True


def _ok_result(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)


def _error_result(base_url: str, exc: Exception) -> CallToolResult:
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        msg = (
            f"Meeting Mind API server is unreachable at {base_url}. "
            "Start it first with `meeting-mind serve`."
        )
    elif isinstance(exc, httpx.TimeoutException):
        msg = f"Meeting Mind API request timed out ({type(exc).__name__}): {repr(exc)}"
    elif isinstance(exc, httpx.HTTPStatusError):
        msg = f"API error ({exc.response.status_code}): {exc.response.text}"
    else:
        msg = f"Unexpected MCP client error ({type(exc).__name__}): {repr(exc)}"
    return CallToolResult(content=[TextContent(type="text", text=msg)], isError=True)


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
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        participants: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        max_chunks_per_meeting: Optional[int] = None,
    ) -> CallToolResult:
        try:
            data = await api_client.search_meetings(
                {
                    "query": query,
                    "top_k": top_k,
                    "platform": platform,
                    "date_from": date_from,
                    "date_to": date_to,
                    "participants": participants,
                    "tags": tags,
                    "max_chunks_per_meeting": max_chunks_per_meeting,
                }
            )
        except Exception as exc:
            return _error_result(api_client.base_url, exc)

        results = data.get("results", [])
        if not results:
            return _ok_result("No relevant meeting chunks found.")

        lines = [f"Found {len(results)} results (from {data.get('total_candidates', 0)} candidates):\n"]
        for idx, item in enumerate(results, 1):
            lines.append(
                f"### {idx}. {item['meeting_title']} — {item.get('section_title') or 'General'}\n"
                f"- **Platform**: {item['platform']} | **Date**: {item['meeting_date']}\n"
                f"- **Rerank Score**: {item['rerank_score']} | **RRF**: {item['rrf_score']}\n"
                f"- **Context**: {item.get('context_prefix') or 'N/A'}\n"
                f"- **Content**:\n{item['content']}\n"
            )
        return _ok_result("\n".join(lines))

    @mcp_app.tool(
        description="Store and index a structured meeting summary (idempotent via content hash)."
    )
    async def ingest_meeting(
        title: str,
        raw_content: str,
        description: Optional[str] = None,
        platform: str = "unknown",
        meeting_date: Optional[str] = None,
        participants: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ) -> CallToolResult:
        try:
            data = await api_client.ingest_meeting(
                {
                    "title": title,
                    "raw_content": raw_content,
                    "description": description,
                    "platform": platform,
                    "meeting_date": meeting_date,
                    "participants": participants or [],
                    "tags": tags or [],
                }
            )
        except Exception as exc:
            return _error_result(api_client.base_url, exc)

        m = data["meeting"]
        status_word = "Duplicate detected — returned existing" if data["duplicate"] else "Indexed"
        return _ok_result(
            f"{status_word} meeting '{m['title']}' "
            f"(ID: {m['meeting_id']}, chunks: {data['chunk_count']})."
        )

    @mcp_app.tool(description="List stored meetings ordered by most recent date.")
    async def list_meetings(limit: int = 20, offset: int = 0) -> CallToolResult:
        try:
            items = await api_client.list_meetings(limit=limit, offset=offset)
        except Exception as exc:
            return _error_result(api_client.base_url, exc)

        if not items:
            return _ok_result("No meetings stored yet.")
        return _ok_result(
            "\n".join(
                f"- **{m['title']}** (`{m['meeting_id']}`) — {m['platform']} on {m['meeting_date']}"
                for m in items
            )
        )

    @mcp_app.tool(description="Get metadata details for a specific meeting by UUID.")
    async def get_meeting(meeting_id: str) -> CallToolResult:
        try:
            m = await api_client.get_meeting(meeting_id)
        except Exception as exc:
            return _error_result(api_client.base_url, exc)

        participants = ", ".join(p["name"] for p in m.get("participants", [])) or "None"
        return _ok_result(
            f"**{m['title']}** (`{m['meeting_id']}`)\n"
            f"Platform: {m['platform']} | Date: {m['meeting_date']}\n"
            f"Participants: {participants}\n"
            f"Tags: {', '.join(m.get('tags', [])) or 'None'}\n"
            f"Description: {m.get('description') or 'N/A'}"
        )

    @mcp_app.tool(description="Delete a meeting and its indexed chunks by UUID.")
    async def delete_meeting(meeting_id: str) -> CallToolResult:
        try:
            deleted = await api_client.delete_meeting(meeting_id)
        except Exception as exc:
            return _error_result(api_client.base_url, exc)

        return _ok_result(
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
