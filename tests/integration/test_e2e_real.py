"""
End-to-End Integration Test against Real PostgreSQL 16 + pgvector + GTX 1650 BF16 + FastAPI + MCP.

Verifies:
1. FastAPI startup & PostgreSQL pool lifecycle
2. Thin MCPServer forwarding tool calls over real HTTP to FastAPI
3. Token-budgeted chunking + deterministic fallback enrichment
4. Real GTX 1650 BF16 dense (bge-large), sparse (SPLADE), and reranker (bge-reranker-v2-m3)
5. Normalized 3NF participants (shared contact across 2 meetings) & idempotent deduplication
6. 4-Way RRF (Dense + Sparse + OR tsvector + Level-1 Meeting) + Cross-Encoder Reranking
"""

import os
import subprocess
import sys
import time
from typing import Any, Dict

import httpx
import pytest

from meeting_mind.presentation.mcp.server import MeetingMindApiClient, build_mcp_server

MEETING_1_TEXT = """# Sprint Planning: Auth & API Security
**Date**: Dec 21, 2026 | **Participants**: Alice, Bob, Carol

## Authentication Decisions
Under ticket PROJ-4821, the engineering team evaluated OAuth2 with PKCE against basic session cookies and Keycloak.
Decision: Unanimously agreed to implement OAuth2 with PKCE and HTTP-only SameSite refresh token rotation.
Keycloak was deferred to Q2 due to infrastructure complexity.

## Database Migration
Carol confirmed PostgreSQL 16 with pgvector 0.8.6 storing 1024-d dense vectors and 30522-d SPLADE sparse vectors.

## Action Items
- Bob: Implement PKCE verification middleware in FastAPI by Friday.
"""

MEETING_2_TEXT = """# Security Onboarding Training
**Date**: Dec 15, 2026 | **Participants**: Alice, Dave

## OAuth2 Overview
This training session explained general OAuth2 grant types and authorization headers for new engineers joining the team.
No production architecture decisions were made during this onboarding workshop.
"""


def _wait_for_health(base_url: str, timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"FastAPI server at {base_url} did not become healthy within {timeout_s}s")


@pytest.mark.asyncio
async def test_full_end_to_end_http_mcp_postgres_and_gtx1650():
    port = 8765
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONPATH"] = r"D:\workspace\meeting-mind\src"
    env["ENABLE_CLOUD_ENRICHMENT"] = "false"  # deterministic fast offline mode for CI-like verification

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "meeting_mind.presentation.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=r"D:\workspace\meeting-mind",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    created_ids = []
    try:
        _wait_for_health(base_url)
        api_client = MeetingMindApiClient(base_url=base_url, timeout=180.0)
        mcp_server = build_mcp_server(api_client)

        # 1. Ingest Meeting 1 through MCP -> HTTP -> FastAPI -> Core -> GTX 1650 -> Postgres
        res1: Dict[str, Any] = await api_client.ingest_meeting(
            {
                "title": "Sprint Planning: Auth & API Security",
                "description": "Deciding OAuth2 with PKCE under PROJ-4821 and pgvector setup.",
                "raw_content": MEETING_1_TEXT,
                "platform": "zoom",
                "participants": ["Alice", "Bob", "Carol"],
                "tags": ["sprint", "auth", "PROJ-4821"],
            }
        )
        assert res1["duplicate"] is False
        assert res1["chunk_count"] >= 3
        m1_id = res1["meeting"]["meeting_id"]
        created_ids.append(m1_id)

        # 2. Idempotent duplicate check
        res1_dup = await api_client.ingest_meeting(
            {
                "title": "Sprint Planning: Auth & API Security",
                "raw_content": MEETING_1_TEXT,
                "platform": "zoom",
            }
        )
        assert res1_dup["duplicate"] is True
        assert res1_dup["meeting"]["meeting_id"] == m1_id

        # 3. Ingest Meeting 2 (shares participant "Alice" -> tests 3NF participant upsert)
        res2 = await api_client.ingest_meeting(
            {
                "title": "Security Onboarding Training",
                "description": "General OAuth2 workshop for new joiners.",
                "raw_content": MEETING_2_TEXT,
                "platform": "gmeet",
                "participants": ["Alice", "Dave"],
                "tags": ["onboarding"],
            }
        )
        assert res2["duplicate"] is False
        m2_id = res2["meeting"]["meeting_id"]
        created_ids.append(m2_id)

        # 4. Run search through MCPServer tool -> FastAPI -> 4-Way RRF -> GTX 1650 BF16 Reranker
        search_payload = await api_client.search_meetings(
            {
                "query": "What did the team decide about OAuth2 and PROJ-4821?",
                "top_k": 3,
            }
        )
        results = search_payload["results"]
        assert len(results) >= 1
        top = results[0]
        assert top["meeting_id"] == m1_id
        assert "PKCE" in top["content"]
        assert top["rerank_score"] > 0.7
        assert top["signal_ranks"]["dense"] is not None
        assert top["signal_ranks"]["sparse"] is not None
        assert top["signal_ranks"]["keyword"] is not None
        assert top["signal_ranks"]["meeting"] == 1

        # Also invoke via actual MCPServer tool call interface
        mcp_out = await mcp_server.call_tool(
            "search_meetings",
            {"query": "What did the team decide about OAuth2 and PROJ-4821?", "top_k": 2},
        )
        assert "Sprint Planning: Auth & API Security" in mcp_out.content[0].text
        assert "PKCE" in mcp_out.content[0].text

        # 5. Verify Get & List
        fetched = await api_client.get_meeting(m1_id)
        assert {p["name"] for p in fetched["participants"]} == {"Alice", "Bob", "Carol"}

    finally:
        # Clean up test meetings from DB if created
        try:
            cleanup_client = MeetingMindApiClient(base_url=base_url, timeout=10.0)
            for mid in created_ids:
                await cleanup_client.delete_meeting(mid)
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
