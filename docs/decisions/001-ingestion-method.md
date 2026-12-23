# ADR-001: Ingestion Method

**Status**: Decided  
**Date**: 2026-11-13

## Context
We need to decide how meeting summaries/transcripts enter the system from Google Meet, Zoom, and Microsoft Teams.

## Options Considered
1. **Option A — MCP Tool for manual input** — paste/upload via LLM agent
2. **Option B — REST API endpoint** — POST meeting data via HTTP
3. **Option C — Platform webhooks** — auto-receive from Zoom/Teams APIs
4. **Option D — File watcher** — watch a folder for transcript files

## Decision
**Option A + B combined**: MCP Tool + REST API.

The REST API provides a clean, standard ingestion endpoint. The MCP tool wraps the same API for LLM agent access. Webhooks can POST to the same REST endpoint later without rearchitecting.

## Trade-offs
- ✅ Platform-agnostic, works for any meeting source
- ✅ Natural evolution path: manual → API → automated webhooks
- ✅ Learn API design, MCP tool authoring, data validation
- ❌ Not automated (for now) — user must manually send data
- ❌ No real-time ingestion from platforms

## What We Learned
Starting with a pull/push model (API) rather than an event-driven model (webhooks) reduces initial complexity while keeping the door open for automation later.
