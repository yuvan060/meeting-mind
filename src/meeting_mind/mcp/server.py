"""
Meeting Mind stdio MCP Server (ADR-001, ADR-005)
Exposes meeting search and ingestion tools to LLM agents via stdio JSON-RPC.
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from meeting_mind.db.connection import db
from meeting_mind.ingestion.chunker import MeetingChunker
from meeting_mind.ingestion.enricher import ContextualEnricher
from meeting_mind.models.meeting import MeetingIngestRequest
from meeting_mind.models.search import SearchQuery
from meeting_mind.retrieval.searcher import HybridSearcher

logger = logging.getLogger(__name__)

mcp_app = Server("meeting-mind")

searcher = HybridSearcher()
chunker = MeetingChunker()
enricher = ContextualEnricher()

@mcp_app.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(
            name="search_meetings",
            description=(
                "Search through meeting summaries and discussions using hierarchical hybrid search "
                "(dense semantic vectors + sparse term weights + full text) with cross-encoder reranking."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language question or search query about past meetings (e.g., 'What was decided about auth?')"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of top results to return (default: 5)",
                        "default": 5
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="ingest_meeting",
            description=(
                "Ingest and index a new meeting summary or transcript notes into Meeting Mind. "
                "Performs section-aware chunking, contextual enrichment, and hybrid embedding storage."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title or subject of the meeting"
                    },
                    "raw_content": {
                        "type": "string",
                        "description": "Markdown summary or raw notes of the meeting"
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief 1-sentence overview of the meeting topic"
                    },
                    "platform": {
                        "type": "string",
                        "description": "Platform e.g. gmeet, zoom, teams",
                        "default": "unknown"
                    },
                    "participants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of participant names"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Categorization tags"
                    }
                },
                "required": ["title", "raw_content"]
            }
        )
    ]

@mcp_app.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
    if name == "search_meetings":
        query = arguments.get("query", "")
        top_k = int(arguments.get("top_k", 5))

        search_query = SearchQuery(query=query, top_k=top_k)
        response = await searcher.search(search_query)

        if not response.results:
            return [TextContent(type="text", text="No relevant meeting chunks found.")]

        output_lines = [f"Found {len(response.results)} relevant meeting results:\n"]
        for idx, res in enumerate(response.results, 1):
            output_lines.append(
                f"### Result {idx} — {res.meeting_title} ({res.section_title or 'General'})\n"
                f"**Relevance Score**: {res.rerank_score or res.initial_score}\n"
                f"**Context**: {res.context_prefix or 'N/A'}\n"
                f"**Excerpt**:\n{res.content}\n"
                f"---\n"
            )

        return [TextContent(type="text", text="\n".join(output_lines))]

    elif name == "ingest_meeting":
        from meeting_mind.api.routes.meetings import ingest_meeting as api_ingest

        req = MeetingIngestRequest(
            title=arguments["title"],
            raw_content=arguments["raw_content"],
            description=arguments.get("description"),
            platform=arguments.get("platform", "unknown"),
            participants=arguments.get("participants", []),
            tags=arguments.get("tags", [])
        )
        meeting = await api_ingest(req)
        return [
            TextContent(
                type="text",
                text=f"Successfully ingested meeting '{meeting.title}' (ID: {meeting.meeting_id}) with {len(meeting.chunks)} chunks indexed."
            )
        ]

    else:
        raise ValueError(f"Unknown tool: {name}")

async def run_server():
    await db.connect()
    try:
        async with stdio_server() as (read_stream, write_stream):
            await mcp_app.run(read_stream, write_stream, mcp_app.create_initialization_options())
    finally:
        await db.disconnect()

def main():
    asyncio.run(run_server())

if __name__ == "__main__":
    main()
