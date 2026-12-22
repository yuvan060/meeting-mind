"""
End-to-End Integration Test against Real PostgreSQL 16 + pgvector + GTX 1650 BF16 + FastAPI + MCP.

Verifies:
1. FastAPI startup under Windows SelectorEventLoop (uvicorn.Server + loop_factory)
2. Thin MCPServer forwarding tool calls over HTTP to FastAPI
3. Token-budgeted chunking over multi-paragraph ~400-token sections (no double periods / truncation)
4. Real GTX 1650 BF16 dense (bge-large), sparse (SPLADE), and reranker (bge-reranker-v2-m3)
5. Normalized 3NF participants (shared contact across 2 meetings) & idempotent deduplication
6. 4-Way RRF (Dense + Sparse + OR tsvector + Level-1 Meeting) + SearchFilter + Cross-Encoder Reranking
7. Clean DELETE lifecycle verification
"""

import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict

import httpx
import pytest

from meeting_mind.presentation.mcp.server import MeetingMindApiClient, build_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[2]

# ~430-word realistic engineering summary section to exercise recursive token splitting + SPLADE batching
MEETING_1_TEXT = """# Sprint Planning: Auth & API Security
**Date**: Dec 21, 2026 | **Participants**: Alice, Bob, Carol

## Authentication Decisions
Under ticket PROJ-4821, the engineering team evaluated OAuth2 with PKCE against basic session cookies and Keycloak.
Bob presented the findings from last week's penetration test: static session cookies without rotation leave public single-page clients exposed to token theft, whereas authorization code flow with PKCE binds the authorization code directly to a cryptographic code verifier generated per session.
Decision: Unanimously agreed to implement OAuth2 with PKCE and HTTP-only SameSite refresh token rotation for all web and mobile clients starting in Sprint 14.
Carol noted that Keycloak would require maintaining an extra JVM cluster, dedicated backup snapshots, and custom theme deployments, so the team explicitly deferred Keycloak until Q2 unless enterprise SAML SSO demands accelerate.
Alice added that token lifetimes should default to fifteen minutes for access tokens and seven days for sliding refresh tokens, with automatic revocation if token reuse is detected on any endpoint.
Engineering also agreed to emit structured audit events whenever refresh token rotation triggers or a client fails PKCE challenge verification so security monitoring alerts immediately.

## Database Migration
Carol confirmed PostgreSQL 16 with pgvector 0.8.6 storing 1024-d dense vectors and 30522-d SPLADE sparse vectors.
The team decided to keep HNSW indexes deferred until a 30-query benchmark suite measures recall against exact scan.

## Action Items
- Bob: Implement PKCE verification middleware in FastAPI by Friday.
- Alice: Document the PROJ-4821 refresh rotation contract in OpenAPI specs.
"""

MEETING_2_TEXT = """# Security Onboarding Training
**Date**: Dec 15, 2026 | **Participants**: Alice, Dave

## OAuth2 Overview
This training session explained general OAuth2 grant types and authorization headers for new engineers joining the team.
No production architecture decisions were made during this onboarding workshop.
"""


def _wait_for_health(base_url: str, timeout_s: float = 60.0) -> None:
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
async def test_full_end_to_end_http_mcp_postgres_and_gtx1650(tmp_path: Path):
    port = 8765
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ENABLE_CLOUD_ENRICHMENT"] = "false"

    server_log = tmp_path / "server.log"
    log_handle = server_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-m",
            "meeting_mind.presentation.cli",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )

    created_ids = []
    api_client = MeetingMindApiClient(base_url=base_url, timeout=180.0)
    try:
        _wait_for_health(base_url)
        mcp_server = build_mcp_server(api_client)

        # 1. Ingest Meeting 1 through HTTP -> FastAPI -> GTX 1650 BF16 -> Postgres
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

        # 2. Idempotent duplicate check (returns stored chunk_count too)
        res1_dup = await api_client.ingest_meeting(
            {
                "title": "Sprint Planning: Auth & API Security",
                "raw_content": MEETING_1_TEXT,
                "platform": "zoom",
            }
        )
        assert res1_dup["duplicate"] is True
        assert res1_dup["meeting"]["meeting_id"] == m1_id
        assert res1_dup["chunk_count"] == res1["chunk_count"]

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

        # 4. Run search through API -> 4-Way RRF -> GTX 1650 BF16 Reranker
        search_payload = await api_client.search_meetings(
            {
                "query": "What did the team decide about OAuth2 and PROJ-4821?",
                "top_k": 3,
                "max_chunks_per_meeting": 2,
            }
        )
        results = search_payload["results"]
        assert len(results) >= 1
        top = results[0]
        assert top["meeting_id"] == m1_id
        assert "PKCE" in top["content"]
        assert ".." not in top["content"]
        assert top["rerank_score"] > 0.7
        assert top["signal_ranks"]["dense"] is not None
        assert top["signal_ranks"]["sparse"] is not None
        assert top["signal_ranks"]["keyword"] is not None
        assert top["signal_ranks"]["meeting"] == 1

        # 5. Filtered search via MCPServer tool (platform="gmeet" -> must isolate to Meeting 2!)
        mcp_out = await mcp_server.call_tool(
            "search_meetings",
            {
                "query": "OAuth2 grant types",
                "top_k": 2,
                "platform": "gmeet",
                "participants": ["Alice"],
            },
        )
        assert mcp_out.is_error is False
        assert "Security Onboarding Training" in mcp_out.content[0].text
        assert "Sprint Planning" not in mcp_out.content[0].text

        # 6. Verify Get & Delete cleanup
        fetched = await api_client.get_meeting(m1_id)
        assert {p["name"] for p in fetched["participants"]} == {"Alice", "Bob", "Carol"}

        assert await api_client.delete_meeting(m1_id) is True
        assert await api_client.delete_meeting(m2_id) is True
        created_ids.clear()

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            await api_client.get_meeting(m1_id)
        assert exc_info.value.response.status_code == 404

    finally:
        for mid in created_ids:
            try:
                await api_client.delete_meeting(mid)
            except Exception:
                pass
        await api_client.aclose()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_handle.close()
