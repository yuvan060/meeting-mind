# ADR-003: Multi-Tenancy Strategy

**Status**: Decided (phased)  
**Date**: 2026-11-13

## Context
If the system scales to multiple users, we need to handle authentication, data isolation, and access control. The question is: how much do we build now vs. later, and what schema decisions do we make now to avoid painful migrations?

## Options Considered

### Authentication
1. **No auth** — single-user, local development
2. **API key per user** — simple, stateless
3. **JWT tokens** — stateless, supports multiple clients
4. **OAuth2** — federated identity (Google/Microsoft sign-in)

### Data Isolation
1. **Shared storage + user_id filter** — one DB, filter per query
2. **Collection-per-tenant** — separate vector collection per user
3. **Hybrid** — relational DB for metadata/auth + tenant-scoped vector collections

### Access Control
1. **Owner-only** — uploader owns the meeting
2. **Participant-based** — anyone in the meeting can access
3. **Org-level** — team/org-wide access
4. **Explicit sharing** — owner grants access

## Decision
**Phased approach**:
1. **Phase 1 (now)**: Single-user, no auth. But schema includes `user_id` and `meeting_id` from day one.
2. **Phase 2**: API key auth + user_id filter (shared storage, Pattern A).
3. **Phase 3**: Collection-per-tenant if harder isolation is needed.
4. **Access control**: Owner-only first, sharing later.

## Key Schema Decision
Include `user_id` in both the metadata DB and as denormalized metadata in the vector store. This makes the isolation pattern swappable without schema migration.

## Trade-offs
- ✅ No auth overhead while learning the core pipeline
- ✅ Schema is multi-tenant ready from day one — no migration needed
- ✅ Phased approach = learn incrementally
- ❌ No actual isolation in Phase 1 (acceptable for learning)
- ❌ Shared storage (Phase 2) has theoretical data leakage risk if filter is missed

## What We Learned
Multi-tenancy is a spectrum, not a binary. The cheapest investment is making the data model tenant-aware from the start, even if the auth/isolation layers come later.
