# ADR-003: Multi-Tenancy Strategy

**Status**: Decided (phased, Updated 2026-12-21)  
**Date**: 2026-11-13 (Revised 2026-12-21)

## Context
If the system scales to multiple users, we need to handle authentication, data isolation, and access control cleanly without painful schema migrations or Phase-2 SQL `NULL` bugs.

## Options Considered

### Authentication
1. **No auth** — single-user, local development
2. **API key per user** — simple, stateless
3. **JWT tokens** — stateless, supports both REST UI and thin stdio MCP clients
4. **OAuth2** — federated identity (Google/Microsoft sign-in)

### Data Isolation
1. **Shared storage + `user_id` filter (`NOT NULL`)** — one DB, strict tenant filter on every query
2. **Collection-per-tenant** — separate vector collection per user
3. **Hybrid** — relational DB for metadata/auth + tenant-scoped vector collections

### Access Control
1. **Owner-only** — uploader owns the meeting
2. **Participant-based** — anyone in the meeting can access
3. **Org-level** — team/org-wide access
4. **Explicit sharing** — owner grants access

## Decision
**Phased approach**:
1. **Phase 1 (now)**: Single-user local operation, **non-nullable `user_id UUID NOT NULL`** on both `meetings` and `chunks`, populated with a deterministic `DEFAULT_USER_ID` from configuration.
2. **Phase 2**: **JWT authentication** (`PyJWT`) + `users` table + strict `WHERE user_id = $1` isolation across REST API and MCP (`ADR-006`).
3. **Phase 3**: Collection-per-tenant or OAuth2/OIDC if harder isolation or enterprise SSO is needed.
4. **Access control**: Owner-only first, sharing later.

## Key Schema & Index Decision
- Never allow `user_id IS NULL` in queries or schema (`WHERE user_id = NULL` evaluates to `UNKNOWN` in SQL and invites silent filter-bypass bugs).
- Enforced `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` per search transaction in [`PostgresMeetingRepository`](../../src/meeting_mind/infrastructure/persistence/postgres/repository.py): verified in [ADR-007](./007-ann-hnsw-evaluation.md) where a `5%` tenant filter collapsed HNSW Recall@20 to `10.4%` dense / `9.3%` sparse (`50/50` starved) when `off`, and `relaxed_order` recovered Recall@20 to **`99.9%` dense / `100.0%` sparse** (`0/50` starved).

## Trade-offs
- ✅ Zero auth overhead while learning and building Phase 1
- ✅ `NOT NULL user_id` makes Phase 1 → Phase 2 transition bug-free with zero schema migration
- ✅ JWT works uniformly across future web UI and `stdio` MCP → HTTP FastAPI flows
- ❌ Shared storage (Phase 2) requires disciplined tenant scoping on every repository query

## What We Learned
Making `user_id` non-nullable from day one (using a fixed local UUID in Phase 1) prevents nullable SQL filter bugs while keeping the database schema migration-free for JWT multi-tenancy.
