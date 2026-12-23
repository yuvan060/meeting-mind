"""
Deterministic Synthetic Meeting Corpus & Query Generator for ANN Benchmarking.

Produces ~250 multi-section realistic Markdown meetings (~1,750 chunks under
CompositeMeetingChunker: H1 header + 6 H2 sections/meeting) across 20 engineering
topics, 3 platforms, and 4 tenants with controlled selectivity skew
(5% / 15% / 30% / 50%) plus 50 realistic queries.
"""

from dataclasses import dataclass
import random
from typing import Dict, List, Sequence, Tuple
from uuid import UUID, uuid5

NAMESPACE_EVAL = UUID("9f8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d")

# 4 tenants with intentional selectivity skew (5%, 15%, 30%, 50%) for filtered ANN tests
EVAL_TENANTS: Tuple[Tuple[str, UUID, float], ...] = (
    ("tenant_5pct", UUID("11111111-1111-4111-8111-111111111101"), 0.05),
    ("tenant_15pct", UUID("11111111-1111-4111-8111-111111111102"), 0.15),
    ("tenant_30pct", UUID("11111111-1111-4111-8111-111111111103"), 0.30),
    ("tenant_50pct", UUID("11111111-1111-4111-8111-111111111104"), 0.50),
)

PLATFORMS: Tuple[str, ...] = ("zoom", "gmeet", "teams")
SPEAKERS: Tuple[str, ...] = (
    "Alice",
    "Bob",
    "Carol",
    "Dave",
    "Eve",
    "Frank",
    "Grace",
    "Heidi",
    "Ivan",
    "Judy",
)


@dataclass(frozen=True)
class TopicSpec:
    slug: str
    title: str
    ticket_prefix: str
    architecture_points: Tuple[str, ...]
    performance_points: Tuple[str, ...]
    security_points: Tuple[str, ...]
    database_points: Tuple[str, ...]
    risk_points: Tuple[str, ...]
    action_templates: Tuple[str, ...]
    sample_queries: Tuple[str, ...]


TOPICS: Tuple[TopicSpec, ...] = (
    TopicSpec(
        slug="oauth_pkce",
        title="OAuth2 PKCE & Refresh Token Rotation",
        ticket_prefix="AUTH",
        architecture_points=(
            "Public single-page web clients and mobile apps must adopt authorization code flow with S256 PKCE instead of static bearer sessions.",
            "The team agreed to defer self-hosted Keycloak until Q2 because maintaining a dedicated JVM cluster adds patching and failover overhead.",
            "Refresh tokens use an HTTP-only SameSite=Lax cookie combined with reuse detection so stolen families invalidate immediately.",
        ),
        performance_points=(
            "JWT access tokens use EdDSA signature verification locally in FastAPI middleware taking under 0.4 milliseconds per request.",
            "Introspection fallback calls are capped behind a short-lived local cache to prevent thundering herds during deploy restarts.",
        ),
        security_points=(
            "Penetration test findings showed legacy implicit tokens leaked via browser history and referrer headers on third-party redirects.",
            "Strict redirect URI exact matching replaced wildcard subdomain globs across staging and production Identity Providers.",
        ),
        database_points=(
            "Refresh token family hashes sit in PostgreSQL indexed by family_id with partial indexes covering non-revoked rows only.",
            "Nightly purge cron deletes expired refresh rows in 5,000-row batches to avoid vacuum bloat.",
        ),
        risk_points=(
            "Mobile background sync workers racing two refresh calls simultaneously could trip false reuse revocations without a 5-second grace window.",
            "Clock skew above 30 seconds on legacy edge nodes triggers spurious nbf validation errors.",
        ),
        action_templates=(
            "Implement PKCE code_verifier verification and 5-second refresh grace window in FastAPI.",
            "Audit all staging redirect URIs and disable wildcard client registrations.",
        ),
        sample_queries=(
            "Why did engineering defer self-hosted Keycloak for OAuth2 clients?",
            "How does refresh token rotation prevent concurrent mobile sync false positives?",
            "Which signature algorithm keeps JWT verification latency under half a millisecond?",
        ),
    ),
    TopicSpec(
        slug="pgvector_hnsw",
        title="PostgreSQL 16 pgvector Indexing & Recall",
        ticket_prefix="DB",
        architecture_points=(
            "Meeting Mind stores 1024-dimensional dense vectors and 30522-dimensional SPLADE sparse vectors side-by-side in PostgreSQL 16.",
            "HNSW indexes stay separate per modality using vector_cosine_ops for dense embeddings and sparsevec_ip_ops for neural term expansions.",
        ),
        performance_points=(
            "Benchmarking showed iterative_scan relaxed_order recovers recall when narrow tenant filters prune >80% of graph neighbors.",
            "Setting ef_search below candidate limit K=60 silently starves higher-ranked candidates unless ef_search stays at least 80.",
        ),
        security_points=(
            "Every chunk carries non-nullable user_id scoping so single-tenant and Phase 2 multi-tenant queries filter cleanly inside the database.",
            "Parameterized psycopg queries isolate SQL text and reject unvalidated sort clauses.",
        ),
        database_points=(
            "Replacing multi-referenced materialized CTEs with direct base-table scans lets PostgreSQL choose HNSW and GIN indexes independently.",
            "SPLADE sparse queries filter negative inner product strictly (< 0) to skip disjoint zero-overlap documents.",
        ),
        risk_points=(
            "Setting HNSW m=32 and ef_construction=128 increases maintenance_work_mem pressure and slows bulk ingestion builds noticeably.",
            "Index-only HNSW graph traversal without iterative_scan collapses under 5% tenant selectivity.",
        ),
        action_templates=(
            "Run systematic HNSW recall curves across (m, ef_construction) and ef_search before enabling production indexes.",
            "Verify EXPLAIN ANALYZE plan nodes confirm Index Scan activation on dense and sparse branches.",
        ),
        sample_queries=(
            "Why does pgvector HNSW recall collapse under narrow multi-tenant user_id filters?",
            "What happens when hnsw.ef_search is smaller than branch_limit K=60?",
            "Why did we switch sparsevec queries to require negative inner product below zero?",
        ),
    ),
    TopicSpec(
        slug="gpu_quantization",
        title="GTX 1650 BF16 Inference & VRAM Budgeting",
        ticket_prefix="ML",
        architecture_points=(
            "Co-locating bge-large-en-v1.5, SPLADE cocondenser, and bge-reranker-v2-m3 inside one FastAPI process eliminates dual-process VRAM collisions.",
            "An asyncio.Semaphore(1) serializes GPU worker-thread execution between ingestion uploads and live search reranking.",
        ),
        performance_points=(
            "On Turing TU117 GPUs lacking native FP16 Tensor Cores, bfloat16 avoids the 4.7x slowdown measured under float16 matmuls.",
            "Reducing padding logits to max sequence activations before float32 casting shrinks SPLADE peak VRAM from ~2 GB to ~1 MB.",
        ),
        security_points=(
            "Strict runtime checks raise errors when a CUDA device is explicitly configured while PyTorch CUDA is unavailable rather than falling back silently.",
            "Input prompts enforce a strict 510 WordPiece token budget so prefix framing never gets silently truncated by BERT models.",
        ),
        database_points=(
            "Model versions are logged beside enrichment_mode metadata so future re-embedding jobs can selectively upgrade stale vectors.",
            "Deterministic hash deduplication skips all GPU passes cleanly when identical meeting transcripts are uploaded twice.",
        ),
        risk_points=(
            "Increasing reranker batch_size above 4 risks out-of-memory errors during concurrent background ingestion bursts.",
            "Large Python stdout pipes on Windows stall HuggingFace progress bars unless redirected to log files.",
        ),
        action_templates=(
            "Keep RERANKER_BATCH_SIZE=4 and TORCH_DTYPE=bfloat16 pinned in production config.",
            "Monitor peak CUDA allocation across 20-candidate rerank batches after model updates.",
        ),
        sample_queries=(
            "Why does bfloat16 beat float16 speed on the NVIDIA GTX 1650?",
            "How does SPLADE avoid exhausting 4 GB VRAM when pooling across 30522 vocabulary dims?",
            "How does the API prevent concurrent ingestion and search from triggering CUDA OOM?",
        ),
    ),
    TopicSpec(
        slug="kafka_outbox",
        title="Transactional Outbox & Kafka CDC Pipelines",
        ticket_prefix="DATA",
        architecture_points=(
            "Services write domain aggregates and an outbox event row inside the same PostgreSQL ACID transaction instead of dual-writing to Kafka.",
            "Debezium WAL logical replication tails the outbox table and publishes Avro schemas downstream with partition keys ordered by tenant.",
        ),
        performance_points=(
            "Partitioned daily outbox tables allow instant DROP TABLE archival without triggering multi-hour DELETE autovacuum stalls.",
            "Consumer micro-batches deduplicate event UUIDs in memory before writing idempotent upserts into ClickHouse.",
        ),
        security_points=(
            "Personally identifiable emails are encrypted with per-tenant KMS envelope keys prior to writing Kafka payloads.",
            "Schema Registry compatibility checks block backward-breaking field removals in CI pull requests.",
        ),
        database_points=(
            "Replication slot lag alerts fire whenever unconsumed WAL exceeds 2 GB on the primary disk.",
            "Upsert consumers rely on PostgreSQL ON CONFLICT DO NOTHING keyed by idempotency_key.",
        ),
        risk_points=(
            "A stalled Debezium connector holding an inactive replication slot can fill primary NVMe volumes within hours.",
            "Out-of-order retries require consumer sequence version guards before mutating downstream projections.",
        ),
        action_templates=(
            "Configure WAL slot disk alarms at 1.5 GB and test dead-letter replay scripts.",
            "Verify Schema Registry BACKWARD_TRANSITIVE mode on billing events.",
        ),
        sample_queries=(
            "How do transactional outbox tables prevent dual-write inconsistencies with Kafka?",
            "What risk does a stalled Debezium logical replication slot create on Postgres storage?",
        ),
    ),
    TopicSpec(
        slug="k8s_autoscaling",
        title="Kubernetes KEDA Autoscaling & Pod Disruption",
        ticket_prefix="INFRA",
        architecture_points=(
            "Stateless worker deployments scale via KEDA Prometheus queue-lag scalers instead of noisy CPU percentage thresholds.",
            "PodDisruptionBudgets guarantee at least two healthy API pods remain online during node upgrades and spot instance reclaims.",
        ),
        performance_points=(
            "FastAPI startup probes check model readiness weights before Kubernetes shifts readiness traffic onto newly scheduled pods.",
            "Trimming container images with distroless Python stages cut node image pull latency from 42 seconds to 9 seconds.",
        ),
        security_points=(
            "Pods drop all Linux capabilities and mount root filesystems read-only except an ephemeral /tmp emptyDir volume.",
            "Workload Identity binds IAM roles directly to service accounts without static AWS secret keys in ConfigMaps.",
        ),
        database_points=(
            "PgBouncer transaction pooling caps active backend connections at 60 even when HPA scales web replicas to 24 pods.",
            "Read-only analytics workloads route cleanly to the streaming replica service endpoint.",
        ),
        risk_points=(
            "Aggressive scale-down stabilization windows thrash long-running WebSocket connections during bursty traffic waves.",
            "Missing preStop sleep hooks drop in-flight kube-proxy endpoints for ~2 seconds on rolling deploys.",
        ),
        action_templates=(
            "Add 5-second preStop lifecycle sleep hooks and tune KEDA cooldownPeriod to 180s.",
            "Validate PgBouncer transaction mode compatibility with prepared statements.",
        ),
        sample_queries=(
            "Why did platform engineering switch Kubernetes scaling from CPU targets to KEDA queue depth?",
            "How does PgBouncer prevent connection exhaustion during HPA replica spikes?",
        ),
    ),
    TopicSpec(
        slug="stripe_billing",
        title="Stripe Webhook Idempotency & Usage Metering",
        ticket_prefix="PAY",
        architecture_points=(
            "Stripe webhook handlers enqueue verified raw event envelopes immediately and return HTTP 200 inside 50 milliseconds.",
            "Asynchronous workers process invoice.paid and customer.subscription.updated using idempotent state transitions.",
        ),
        performance_points=(
            "Hourly usage aggregation rolls up metered API calls in Redis HyperLogLog and flushes net deltas to Stripe Billing Meters.",
            "Batching usage records reduces external Stripe rate-limit 429 bursts at midnight UTC rollovers.",
        ),
        security_points=(
            "HMAC Stripe-Signature headers verify within a strict 300-second replay window using constant-time digest comparison.",
            "Zero raw credit card PAN fields touch application databases; all checkouts stay inside hosted Stripe Elements.",
        ),
        database_points=(
            "Webhook event IDs enforce a UNIQUE constraint in billing_events so redeliveries never double-grant seat credits.",
            "Ledger entries stay append-only with reversing credit memos instead of mutating settled invoice rows.",
        ),
        risk_points=(
            "Out-of-order webhook delivery (subscription.updated arriving before invoice.created) caused stale plan downgrades.",
            "Silent rounding drift between cents and fractional token pricing led to 1-cent invoice mismatches.",
        ),
        action_templates=(
            "Enforce monotonic Stripe event created timestamps before applying plan tier transitions.",
            "Add reconciliation job comparing Stripe payout balances with append-only internal ledgers.",
        ),
        sample_queries=(
            "How do Stripe webhook handlers guarantee duplicate deliveries do not double-credit workspaces?",
            "Why should billing ledgers be append-only instead of updating settled rows in place?",
        ),
    ),
    TopicSpec(
        slug="rag_reranking",
        title="Hybrid RRF Fusion vs Cross-Encoder Reranking",
        ticket_prefix="SEARCH",
        architecture_points=(
            "Meeting Mind fuses 4 incompatible rank signals—dense cosine, SPLADE inner product, keyword ts_rank_cd, and Level-1 parent meeting rank—via Reciprocal Rank Fusion.",
            "RRF avoids unbounded SPLADE logit spikes drowning normalized cosine similarity before cross-encoder scoring.",
        ),
        performance_points=(
            "Fetching candidate_k=20 fused chunks keeps bge-reranker-v2-m3 latency near 4 seconds on GTX 1650 while preserving high recall.",
            "Pre-computed dense and sparse vectors evaluate candidate pools in under 15 milliseconds inside Postgres.",
        ),
        security_points=(
            "Every CTE branch applies row-level user_id filters and parameterized metadata predicates before candidate unioning.",
            "Fallback enricher omits remote LLM calls entirely whenever ENABLE_CLOUD_ENRICHMENT=false.",
        ),
        database_points=(
            "Chunk tsvector columns intentionally exclude prepended context_prefix text so meeting-title words never falsely match unrelated sections.",
            "Normalized 3NF participants tables avoid redundant string duplication across recurring weekly meetings.",
        ),
        risk_points=(
            "Using AND-joined websearch_to_tsquery fails natural-language questions whenever one casual synonym stops matching.",
            "Evaluating MaxP on chunks during baseline risks circular self-boosting unrelated chunks from the same meeting.",
        ),
        action_templates=(
            "Benchmark 4-way RRF against MaxP and normalized weighted linear sums on a 50-query golden set.",
            "Tune diversity cap max_chunks_per_meeting so multi-meeting questions return broad perspectives.",
        ),
        sample_queries=(
            "Why does 4-Way RRF avoid raw SPLADE scores overwhelming dense cosine similarity?",
            "Why does content_tsv exclude context_prefix in PostgreSQL?",
            "Why does keyword search join query terms with OR instead of AND?",
        ),
    ),
    TopicSpec(
        slug="react_streaming",
        title="React 19 Streaming SSR & Bundle Splitting",
        ticket_prefix="WEB",
        architecture_points=(
            "Dashboard routes stream shell navigation immediately via Suspense boundaries while heavy analytics tables hydrate progressively.",
            "Interactive markdown tables load chart dependencies dynamically only when users toggle visualization tabs.",
        ),
        performance_points=(
            "Eliminating barrel re-exports trimmed main client bundle size by 190 KB gzipped and improved INP below 110 milliseconds.",
            "Virtualized transcript viewers mount only 25 visible DOM nodes instead of 3,000 speaker turn elements.",
        ),
        security_points=(
            "Strict Content-Security-Policy nonces block inline script injection across user-pasted meeting markdown.",
            "Sanitized DOMPurify pipelines strip unsafe data URLs and SVG event handlers before client preview rendering.",
        ),
        database_points=(
            "Cursor-based pagination over (meeting_date DESC, created_at DESC) prevents expensive OFFSET scans on deep meeting archives.",
            "Optimistic React Query mutations reconcile meeting tag updates immediately with rollback on 409 conflicts.",
        ),
        risk_points=(
            "Timezone mismatches between Node SSR UTC rendering and browser local formatting triggered React hydration warnings.",
            "Oversized JSON payloads injected into __NEXT_DATA__ inflated initial HTML TTFB.",
        ),
        action_templates=(
            "Normalize all API timestamps to ISO-8601 UTC and render client dates inside mounted formatters.",
            "Add bundle-size CI budget failing builds above 250 KB gzipped.",
        ),
        sample_queries=(
            "How did virtualized lists and removing barrel exports improve React INP latency?",
            "Why did UTC server rendering cause React hydration mismatches on meeting dates?",
        ),
    ),
    TopicSpec(
        slug="otel_tracing",
        title="OpenTelemetry Distributed Tracing & Tail Sampling",
        ticket_prefix="OBS",
        architecture_points=(
            "W3C traceparent headers propagate seamlessly across MCP stdio wrappers, FastAPI routes, psycopg SQL spans, and worker threads.",
            "OpenTelemetry Collector gateways apply tail-based sampling keeping 100% of error or >2s slow traces while sampling 5% of fast health calls.",
        ),
        performance_points=(
            "Async batch span processors cap export memory below 64 MB so tracing backpressure never blocks API request loops.",
            "Histograms avoid high-cardinality user UUID labels, recording tenant IDs strictly in structured JSON logs and spans.",
        ),
        security_points=(
            "Collector processor regex scrubbers redact bearer tokens, API keys, and email bodies before exporting spans externally.",
            "mTLS encrypts telemetry gRPC streams between application nodes and central collectors.",
        ),
        database_points=(
            "ClickHouse trace storage uses ZSTD compression and 14-day TTL partitions to hold storage costs predictable.",
            "Slow SQL attributes tag CTE branch names without logging raw user transcripts.",
        ),
        risk_points=(
            "High-cardinality path parameters like raw meeting UUIDs exploded Prometheus metric series by 40x.",
            "Synchronous span flushes during pod SIGTERM delayed graceful container exits past termination thresholds.",
        ),
        action_templates=(
            "Replace raw URL strings with FastAPI matched route templates in Prometheus HTTP metrics.",
            "Enable Collector redaction filters and validate PII scrubbing in staging.",
        ),
        sample_queries=(
            "How does tail-based OpenTelemetry sampling capture every slow error trace cheaply?",
            "Why did raw meeting UUID labels cause Prometheus metric cardinality explosions?",
        ),
    ),
    TopicSpec(
        slug="soc2_compliance",
        title="SOC2 Type II Controls & Audit Evidence",
        ticket_prefix="SEC",
        architecture_points=(
            "All production Postgres backups, S3 artifact buckets, and audit trails enforce KMS customer-managed encryption and 365-day immutability.",
            "Engineering access requires temporary JIT elevation via Slack approval workflows expiring automatically after 2 hours.",
        ),
        performance_points=(
            "Automated compliance collectors snapshot branch protection rules and Dependabot status nightly without manual screenshots.",
            "Row-level audit triggers log privilege grants asynchronously with minimal lock contention.",
        ),
        security_points=(
            "Mandatory two-reviewer approvals block self-merges on infrastructure Terraform and authentication middleware folders.",
            "Annual disaster recovery drills verify Postgres point-in-time recovery completes within RPO 5 minutes.",
        ),
        database_points=(
            "Logical tenant deletion cascades cleanly through ON DELETE CASCADE foreign keys and purges associated vector chunks.",
            "Audit logs store immutable actor hashes and action codes in write-once S3 Object Lock storage.",
        ),
        risk_points=(
            "Forgotten test API tokens in CI logs failed automated secret scanning during pre-audit readiness checks.",
            "Unmanaged contractor laptops lacked full-disk BitLocker encryption reporting.",
        ),
        action_templates=(
            "Enable pre-commit gitleaks hooks and automate quarterly JIT permission reviews.",
            "Document RPO/RTO timings from Friday Postgres PITR restore drill.",
        ),
        sample_queries=(
            "How do SOC2 controls restrict production database access using JIT elevation?",
            "How does ON DELETE CASCADE support clean tenant offboarding in PostgreSQL?",
        ),
    ),
    TopicSpec(
        slug="incident_postmortem",
        title="DNS Cache Exhaustion Incident Postmortem",
        ticket_prefix="INC",
        architecture_points=(
            "On Tuesday 14:20 UTC, upstream CoreDNS pods hit UDP conntrack limits during a batch Gemini enrichment retry storm.",
            "Adding NodeLocal DNSCache daemonsets and exponential jittered backoff eliminated cross-AZ DNS UDP bottlenecks.",
        ),
        performance_points=(
            "Circuit breakers now fail fast after 3 consecutive upstream 503s and fall back immediately to deterministic metadata framing.",
            "Persistent httpx AsyncClient connection pooling eliminated ephemeral TLS handshakes on local HTTP MCP hops.",
        ),
        security_points=(
            "Rate-limiter exemptions protected internal health probes so cascading restarts stopped during transient network blips.",
            "Incident timelines redacted webhook secrets before publishing postmortems company-wide.",
        ),
        database_points=(
            "Connection pool acquire timeouts kept stuck threads from queuing infinitely against exhausted PgBouncer slots.",
            "Idle-in-transaction timeouts set to 15 seconds protect Postgres MVCC snapshots from frozen client connections.",
        ),
        risk_points=(
            "Missing connect timeouts inside retry loops caused Windows loopback callers to stall 21 seconds waiting for TCP SYN retries.",
            "Shared retry jitter without per-request timeout budgets prolonged p99 tail latency.",
        ),
        action_templates=(
            "Deploy NodeLocal DNSCache across all worker node pools and enforce 5-second connect timeouts.",
            "Verify httpx retry logic backs off cleanly on 429 and 503 status codes.",
        ),
        sample_queries=(
            "What caused the CoreDNS UDP conntrack outage during the batch enrichment retry storm?",
            "How did persistent httpx client pooling and connect timeouts fix local tail latency?",
        ),
    ),
    TopicSpec(
        slug="ci_docker_cache",
        title="GitHub Actions BuildKit & Monorepo Caching",
        ticket_prefix="DEVEX",
        architecture_points=(
            "Monorepo CI computes affected targets via git diff path filters so doc edits skip heavy CUDA PyTorch test matrices.",
            "Self-hosted NVMe BuildKit runners mount shared uv package caches to drop virtual environment setup from 4 minutes to 11 seconds.",
        ),
        performance_points=(
            "Separating deterministic unit tests (mocked ports) from GPU integration suites cuts PR feedback loops under 35 seconds.",
            "Compiling wheels once into internal registry mirrors removes flaky PyPI source builds.",
        ),
        security_points=(
            "OIDC ephemeral tokens replaced long-lived deployment secrets in GitHub environment workflows.",
            "Pinning third-party GitHub Actions to full 40-char commit SHAs blocks upstream tag hijacking.",
        ),
        database_points=(
            "CI Postgres 16 containers mount tmpfs for PGDATA so schema resets and HNSW smoke tests finish under 4 seconds.",
            "Automated migration checks apply schema.sql from scratch on every PR to catch extension dependencies early.",
        ),
        risk_points=(
            "Removing uuid-ossp extension assumptions prevents CI failures on minimal Postgres setups where native gen_random_uuid suffices.",
            "Oversized Docker layer caches exceeded GitHub's 10 GB eviction threshold, causing surprise cold builds.",
        ),
        action_templates=(
            "Move GPU integration suites to nightly or label-triggered workflows while keeping unit tests mandatory on every PR.",
            "Verify clean schema.sql bootstrap inside tmpfs Postgres 16 service container.",
        ),
        sample_queries=(
            "How did tmpfs PostgreSQL and uv cache mounts cut CI feedback time?",
            "Why was uuid-ossp dropped from Postgres schema initialization?",
        ),
    ),
    TopicSpec(
        slug="rate_limiting",
        title="Token Bucket Rate Limiting & Tenant Quotas",
        ticket_prefix="EDGE",
        architecture_points=(
            "Edge gateways execute atomic Redis Lua token-bucket scripts keyed by API key and workspace tier.",
            "Burst allowances let teams upload 20 backlog meeting summaries quickly while smoothing sustained RPM pressure on shared GPUs.",
        ),
        performance_points=(
            "Redis Lua execution avoids multi-roundtrip race conditions and completes quota checks in under 0.8 milliseconds.",
            "Fail-open fallback allows authenticated internal health probes if Redis enters transient cluster failover.",
        ),
        security_points=(
            "429 responses emit standard Retry-After headers without exposing internal bucket capacities of other tenants.",
            "Strict payload byte caps reject 10 MB adversarial bodies before JSON parsing allocates memory.",
        ),
        database_points=(
            "Daily quota ledger snapshots flush asynchronously to Postgres billing analytics every 5 minutes.",
            "Per-user document limits protect single Postgres partitions from noisy-neighbor chunk floods.",
        ),
        risk_points=(
            "Applying global IP rate limits behind corporate NAT proxies blocked entire customer offices unfairly.",
            "Missing Redis key TTLs slowly leaked inactive tenant quota entries.",
        ),
        action_templates=(
            "Migrate corporate NAT endpoints from IP buckets to authenticated tenant JWT subject keys.",
            "Add 24-hour TTL expiration inside atomic Lua token-bucket updates.",
        ),
        sample_queries=(
            "Why did engineering replace IP rate limits with JWT subject Redis Lua buckets?",
            "How do burst allowances accommodate backlog summary uploads without overloading GPU inference?",
        ),
    ),
    TopicSpec(
        slug="saml_sso",
        title="Enterprise SAML SSO & SCIM Directory Sync",
        ticket_prefix="ENT",
        architecture_points=(
            "Enterprise workspaces authenticate via SAML 2.0 assertions mapped onto existing Okta and Azure AD directories.",
            "SCIM 2.0 provisioning webhooks automatically sync team group memberships and offboard deactivated employees immediately.",
        ),
        performance_points=(
            "IdP certificate metadata refreshes asynchronously every 6 hours into local cache to avoid blocking logins on external XML fetches.",
            "Incremental SCIM patch requests update only delta group diffs instead of full roster scans.",
        ),
        security_points=(
            "XML signature wrapping validation strictly enforces signed Assertion IDs and rejects unsigned Response wrappers.",
            "Linked participant accounts in Phase 2 resolve meeting attendees safely to verified enterprise SSO identities.",
        ),
        database_points=(
            "The normalized participants schema keeps owner_user_id and optional linked_user_id columns ready for enterprise cross-user sharing.",
            "Unique partial indexes prevent duplicate email-to-SSO bindings inside the same organization.",
        ),
        risk_points=(
            "Deprovisioned contractors retaining old refresh tokens posed an access gap until SCIM wired direct session revocation.",
            "Case-sensitive email matching caused duplicate participant rows between Alice@Corp.com and alice@corp.com.",
        ),
        action_templates=(
            "Enforce lower(name) / case-insensitive participant normalization and wire SCIM deactivation hooks.",
            "Run SAML signature-wrapping regression suite before onboarding pilot enterprise customer.",
        ),
        sample_queries=(
            "How does linked_user_id in the normalized participants table support enterprise SSO sharing?",
            "Why must SCIM deprovisioning revoke active refresh token families immediately?",
        ),
    ),
    TopicSpec(
        slug="dbt_analytics",
        title="dbt Incremental Models & Warehouse Cost Control",
        ticket_prefix="BI",
        architecture_points=(
            "Product telemetry events land in Parquet staging buckets and feed dbt incremental merge models grouped by event_date.",
            "Separation of raw landing schemas from curated finance marts prevents analyst dashboards from querying uncleaned JSON blobs.",
        ),
        performance_points=(
            "Clustering warehouse fact tables by (workspace_id, event_date) pruned 88% of scanned bytes on cohort retention queries.",
            "Moving top-N dashboard queries onto materialized rollups slashed Snowflake credit burn by 54%.",
        ),
        security_points=(
            "Dynamic masking policies hide raw meeting content columns from BI analyst roles while keeping aggregated chunk counts visible.",
            "Automated dbt schema tests block pipeline promotion on duplicate primary keys or null tenant IDs.",
        ),
        database_points=(
            "Postgres OLTP read replicas feed nightly CDC snapshots rather than locking primary user-facing transaction pools.",
            "Incremental lookback windows of 3 days reconcile late-arriving mobile offline analytics reliably.",
        ),
        risk_points=(
            "Unbounded dbt full-refresh triggers during schema tweaks accidentally re-scanned 18 months of clickstream history.",
            "Timezone day-boundary shifts caused off-by-one discrepancy in Monday morning DAU reports.",
        ),
        action_templates=(
            "Require manual workflow approval flags for dbt --full-refresh runs in production.",
            "Add non-null and accepted_values dbt checks on enrichment_mode and platform columns.",
        ),
        sample_queries=(
            "How did incremental 3-day lookback windows and date clustering lower warehouse scan costs?",
            "How do dynamic masking policies protect meeting text from analyst SQL queries?",
        ),
    ),
    TopicSpec(
        slug="feature_flags",
        title="Feature Flags, Canary Rollouts & Kill Switches",
        ticket_prefix="REL",
        architecture_points=(
            "Consistent MurmurHash3 percentage bucketing routes deterministic cohorts across new retrieval fusion weights and UI layouts.",
            "Emergency runtime kill switches flip experimental MaxP boosting back to baseline 4-way RRF within 2 seconds without redeploys.",
        ),
        performance_points=(
            "In-memory SDK evaluation caches rules locally inside FastAPI avoiding per-request network roundtrips.",
            "SSE streaming patches push flag updates to active instances rather than polling S3 every second.",
        ),
        security_points=(
            "Only signed admin audit actions may alter production kill switches, preserving full rollback history.",
            "Sensitive PII fields never enter client-side flag evaluation contexts.",
        ),
        database_points=(
            "Search telemetry records the active experiment arm ID so offline NDCG evaluation maps cleanly to production cohorts.",
            "Stale flags older than 60 days trigger automated Slack cleanup PR reminders.",
        ),
        risk_points=(
            "Nested boolean flag combinations created untested code branches and subtle regression dead code.",
            "Inconsistent sticky hashing keys flipped logged-in users across variants mid-session.",
        ),
        action_templates=(
            "Remove retired legacy chunking flags and enforce MurmurHash3 deterministic tenant hashing.",
            "Document canary rollback checklist covering p95 latency and empty-result spikes.",
        ),
        sample_queries=(
            "How do deterministic MurmurHash3 feature flags enable instant rollback of retrieval experiments?",
            "Why should SDK flag evaluation happen from local SSE-synced memory rather than remote HTTP calls?",
        ),
    ),
    TopicSpec(
        slug="terraform_iac",
        title="Terraform State Locking & Drift Detection",
        ticket_prefix="CLOUD",
        architecture_points=(
            "Infrastructure modules isolate stateful databases, VPC networking, and EKS compute into separate small state files.",
            "Remote S3 backends pair DynamoDB state locking so concurrent developer applies never corrupt cloud resource graphs.",
        ),
        performance_points=(
            "Splitting monolithic state into per-domain workspaces reduced terraform plan duration from 9 minutes to 28 seconds.",
            "Provider mirror caches stop CI runners from re-downloading 400 MB AWS plugins repeatedly.",
        ),
        security_points=(
            "Read-only plan credentials run on pull requests while production apply tokens remain restricted to protected main pipelines.",
            "tfsec static analysis blocks publicly exposed RDS security groups or unencrypted EBS volumes before merge.",
        ),
        database_points=(
            "Prevent_destroy lifecycle hooks guard production PostgreSQL RDS clusters against accidental module refactors.",
            "Automated Parameter Group tuning configures shared_buffers and maintenance_work_mem declaratively.",
        ),
        risk_points=(
            "Manual AWS Console hotfixes during incidents drifted security rules away from Git source truth.",
            "Missing timeout guards left orphaned DynamoDB state locks after cancelled developer laptops slept.",
        ),
        action_templates=(
            "Schedule nightly terraform drift alerts posting diffs into infrastructure Slack channels.",
            "Enable prevent_destroy safeguards across all stateful RDS and KMS key blocks.",
        ),
        sample_queries=(
            "Why did splitting a monolithic Terraform state into domain workspaces speed up plans?",
            "How do prevent_destroy lifecycle guards and DynamoDB locks protect cloud Postgres clusters?",
        ),
    ),
    TopicSpec(
        slug="mobile_offline",
        title="Mobile Offline Sync & Conflict Resolution",
        ticket_prefix="MOB",
        architecture_points=(
            "Mobile clients capture quick voice-to-summary meeting notes offline into encrypted SQLite queues synced on Wi-Fi reconnect.",
            "Deterministic SHA-256 content hashes ensure retried mobile background uploads remain strictly idempotent on FastAPI.",
        ),
        performance_points=(
            "Compressing payloads with gzip and delta-syncing tags cuts cellular upload bandwidth by 68%.",
            "Incremental cursor fetches download only newly created meeting summaries since last_synced_at.",
        ),
        security_points=(
            "SQLCipher protects local offline meeting caches keyed via OS Keychain / Keystore biometric unlock.",
            "Background workers wipe cached tokens immediately upon 401 invalid-refresh responses.",
        ),
        database_points=(
            "Server-side UNIQUE(user_id, content_hash) guarantees flaky train connectivity never spawns duplicate chunk embeddings.",
            "Updated client uploads propagate participant normalization cleanly via idempotent upserts.",
        ),
        risk_points=(
            "Simultaneous edits from mobile offline mode and desktop web browsers overwrote tag additions silently.",
            "Unbounded offline retry queues drained user battery during prolonged airplane mode.",
        ),
        action_templates=(
            "Respect idempotent 200 duplicate responses in mobile sync workers and add battery-aware backoff.",
            "Adopt last-write-wins with set-union tag merges for concurrent metadata updates.",
        ),
        sample_queries=(
            "How does SHA-256 content_hash deduplication keep flaky mobile background uploads idempotent?",
            "How should concurrent mobile offline tag edits avoid overwriting web updates?",
        ),
    ),
    TopicSpec(
        slug="mcp_protocol",
        title="Thin MCP Stdio Wrapper & Tool Contracts",
        ticket_prefix="MCP",
        architecture_points=(
            "The stdio MCP server acts purely as a thin httpx client forwarding JSON tool calls to FastAPI on 127.0.0.1:8000.",
            "Keeping all PyTorch weights and Postgres connection pools inside FastAPI avoids 4 GB VRAM exhaustion when agents spawn MCP processes.",
        ),
        performance_points=(
            "Reusing a persistent httpx.AsyncClient avoids repeated TCP/HTTP handshakes across chained search_meetings -> get_meeting turns.",
            "Fast 5-second connect timeouts fail immediately with actionable startup advice when the FastAPI daemon is offline.",
        ),
        security_points=(
            "Tool responses sanitize internal storage tracebacks behind structured CallToolResult(isError=True) messages.",
            "Bounded CORS origins and strict Pydantic boundary schemas reject malformed filter payloads at HTTP ingress.",
        ),
        database_points=(
            "Search filters pushed through MCP expose platform, date_from, date_to, participants, and tags directly into SQL predicates.",
            "Deleting stale meetings cascades cleanly without leaving orphaned MCP chunks.",
        ),
        risk_points=(
            "Loading heavy Transformer checkpoints inside stdio subprocesses adds 15-second cold starts and OOMs local GPUs.",
            "Implicit Windows ProactorEventLoop breaking psycopg async required enforcing SelectorEventLoop explicitly.",
        ),
        action_templates=(
            "Document MCP JSON config pointing clients to meeting-mind-mcp.exe alongside running FastAPI serve.",
            "Maintain ASGI + MockTransport MCP unit tests covering error sanitization and timeouts.",
        ),
        sample_queries=(
            "Why does Meeting Mind run MCP stdio as a thin httpx wrapper instead of loading ML models inside MCP?",
            "How did uvicorn Server with SelectorEventLoop solve psycopg async compatibility on Windows?",
        ),
    ),
    TopicSpec(
        slug="context_chunking",
        title="Contextual Chunking & WordPiece Token Budgets",
        ticket_prefix="CHUNK",
        architecture_points=(
            "Structured meeting notes split along Markdown heading boundaries before recursive paragraph/sentence fallback checks.",
            "Fenced code blocks inside engineering summaries are tracked carefully so Python `#` comments never count as H1 headings.",
        ),
        performance_points=(
            "One batched Gemini API call enriches an entire meeting's chunks in parallel rather than firing N serialized roundtrips.",
            "Offline deterministic metadata enrichment frames each chunk in <1 millisecond when cloud API keys are disabled.",
        ),
        security_points=(
            "Users control data privacy through ENABLE_CLOUD_ENRICHMENT=false ensuring zero raw notes leave localhost.",
            "Prompt JSON responses validate exact index bounds and fall back cleanly per missing chunk.",
        ),
        database_points=(
            "Storing context_prefix separately from content lets SQL keep tsvector clean while embeddings encode full contextual text.",
            "Budgeting max_chunk_tokens=380 plus max_prefix_tokens=100 prevents silent BERT 512-token tail truncation.",
        ),
        risk_points=(
            "Naive string joining previously doubled sentence periods ('.. ') and corrupted long URLs during hard splits.",
            "Thread-safe tokenizer initialization with fast offsets avoids slicing multi-byte URLs mid-token.",
        ),
        action_templates=(
            "Verify offset-based WordPiece token splitting on long unbroken URLs and code snippets.",
            "Compare retrieval recall between fallback framing and Gemini batched contextual prefixes.",
        ),
        sample_queries=(
            "How does WordPiece offset slicing prevent silent truncation past 512 tokens?",
            "Why does MarkdownSectionParser track triple-backtick code fences while chunking?",
        ),
    ),
)


@dataclass(frozen=True)
class SyntheticMeetingSpec:
    meeting_index: int
    user_id: UUID
    platform: str
    title: str
    primary_topic: str
    secondary_topic: str
    raw_content: str


@dataclass(frozen=True)
class SyntheticChunkRecord:
    chunk_id: UUID
    meeting_index: int
    user_id: UUID
    platform: str
    primary_topic: str
    section_title: str
    content: str
    text_for_embedding: str


@dataclass(frozen=True)
class SyntheticQueryRecord:
    query_id: str
    query_text: str
    topic_slug: str
    target_user_id: UUID | None = None
    target_platform: str | None = None


def _pick_weighted_tenant(rng: random.Random) -> UUID:
    roll = rng.random()
    acc = 0.0
    for _, tenant_id, weight in EVAL_TENANTS:
        acc += weight
        if roll <= acc:
            return tenant_id
    return EVAL_TENANTS[-1][1]


def generate_synthetic_meetings(
    num_meetings: int = 250,
    seed: int = 42,
) -> List[SyntheticMeetingSpec]:
    """
    Generate `num_meetings` diverse, multi-section Markdown meetings.
    Each meeting has 6 rich sections -> ~6 chunks/meeting -> ~1,500 chunks total.
    """
    rng = random.Random(seed)
    meetings: List[SyntheticMeetingSpec] = []

    phases = ("Sprint 14", "Sprint 15", "Q1 Planning", "Q2 Architecture", "Incident Review", "Deep Dive")
    statuses = ("approved", "deferred", "benchmarked", "rolled out", "scheduled for canary", "mitigated")

    for i in range(num_meetings):
        primary = TOPICS[i % len(TOPICS)]
        secondary = TOPICS[(i * 7 + 3) % len(TOPICS)]
        if secondary.slug == primary.slug:
            secondary = TOPICS[(i + 1) % len(TOPICS)]

        tenant_id = _pick_weighted_tenant(rng)
        platform = PLATFORMS[rng.randrange(len(PLATFORMS))]
        participants = rng.sample(SPEAKERS, k=3)
        phase = phases[rng.randrange(len(phases))]
        status = statuses[rng.randrange(len(statuses))]
        ticket_num = 1200 + i * 17
        ticket = f"{primary.ticket_prefix}-{ticket_num}"
        sec_ticket = f"{secondary.ticket_prefix}-{ticket_num + 5}"
        title = f"{phase}: {primary.title} & {secondary.slug.replace('_', ' ').title()} ({ticket})"

        arch_1 = rng.choice(primary.architecture_points)
        arch_2 = rng.choice(secondary.architecture_points)
        perf_1 = rng.choice(primary.performance_points)
        sec_1 = rng.choice(primary.security_points)
        db_1 = rng.choice(primary.database_points)
        risk_1 = rng.choice(primary.risk_points)
        act_1 = rng.choice(primary.action_templates)
        act_2 = rng.choice(secondary.action_templates)

        # Ensure every section stands meaningfully (~90-180 tokens) so CompositeMeetingChunker emits ~6 chunks/meeting
        raw_content = "\n".join(
            [
                f"# {title}",
                f"**Participants**: {', '.join(participants)} | **Platform**: {platform} | **Status**: {status}",
                "",
                "## Architecture & Core Decisions",
                (
                    f"Under ticket {ticket}, {participants[0]} walked through options for {primary.title}. "
                    f"{arch_1} Additionally, {participants[1]} noted coordination with {secondary.title} ({sec_ticket}): "
                    f"{arch_2} The team marked the architecture proposal as {status} for {phase}."
                ),
                "",
                "## Performance & Latency Analysis",
                (
                    f"{participants[1]} presented staging profiling metrics covering {primary.slug} workloads. "
                    f"{perf_1} Measured p95 latency stayed bounded under simulated load for {len(participants)} concurrent workers "
                    f"while avoiding redundant synchronous waits."
                ),
                "",
                "## Security & Compliance Controls",
                (
                    f"{participants[2]} reviewed threat modeling and tenant isolation invariants for {ticket}. "
                    f"{sec_1} All inputs require authenticated tenant scoping and strict boundary validation before persistence."
                ),
                "",
                "## Database Storage & Query Execution",
                (
                    f"Database owners verified query execution plans and schema invariants under ticket {ticket}. "
                    f"{db_1} Staging benchmarks confirmed predictable index behavior without table-bloat regressions."
                ),
                "",
                "## Risks, Trade-offs & Mitigations",
                (
                    f"The team documented known operational failure modes discovered while reviewing {primary.title}. "
                    f"{risk_1} Automated alerting triggers immediately whenever threshold budgets are approached."
                ),
                "",
                "## Action Items & Ownership",
                f"- {participants[0]} ({ticket}): {act_1}",
                f"- {participants[1]} ({sec_ticket}): {act_2}",
                f"- {participants[2]}: Share regression benchmark summary prior to {phase} release cutoff.",
            ]
        )

        meetings.append(
            SyntheticMeetingSpec(
                meeting_index=i,
                user_id=tenant_id,
                platform=platform,
                title=title,
                primary_topic=primary.slug,
                secondary_topic=secondary.slug,
                raw_content=raw_content,
            )
        )

    return meetings


def build_chunk_records(
    meetings: Sequence[SyntheticMeetingSpec],
    chunker,
) -> List[SyntheticChunkRecord]:
    """Run real CompositeMeetingChunker on synthetic meetings and attach realistic metadata framing."""
    records: List[SyntheticChunkRecord] = []
    for m in meetings:
        drafts = chunker.chunk(m.raw_content)
        for d in drafts:
            cid = uuid5(NAMESPACE_EVAL, f"{m.meeting_index}:{d.chunk_index}:{d.section_title}")
            prefix = f"[Meeting: {m.title} | Platform: {m.platform} | Section: {d.section_title}]"
            full_text = f"{prefix}\n{d.content}"
            records.append(
                SyntheticChunkRecord(
                    chunk_id=cid,
                    meeting_index=m.meeting_index,
                    user_id=m.user_id,
                    platform=m.platform,
                    primary_topic=m.primary_topic,
                    section_title=d.section_title,
                    content=d.content,
                    text_for_embedding=full_text,
                )
            )
    return records


def generate_benchmark_queries(max_queries: int = 50) -> List[SyntheticQueryRecord]:
    """Extract a balanced, deterministic set of realistic semantic + keyword queries."""
    queries: List[SyntheticQueryRecord] = []
    idx = 0
    for round_idx in range(4):
        for topic in TOPICS:
            if round_idx < len(topic.sample_queries):
                queries.append(
                    SyntheticQueryRecord(
                        query_id=f"q_{idx:03d}",
                        query_text=topic.sample_queries[round_idx],
                        topic_slug=topic.slug,
                    )
                )
                idx += 1
                if len(queries) >= max_queries:
                    return queries

    # Top up with exact ticket/cross-topic queries if needed
    extras = (
        ("AUTH-1200 latency trade-off and refresh token rotation", "oauth_pkce"),
        ("PostgreSQL 16 sparsevec negative inner product index eligibility", "pgvector_hnsw"),
        ("GTX 1650 CUDA BF16 batch size 4 out of memory safety", "gpu_quantization"),
        ("Debezium replication slot WAL disk usage alert threshold", "kafka_outbox"),
        ("Distroless container image startup probes and KEDA cooldown", "k8s_autoscaling"),
        ("Stripe Billing Meters hourly HyperLogLog rollover protection", "stripe_billing"),
    )
    for text, slug in extras:
        if len(queries) >= max_queries:
            break
        queries.append(SyntheticQueryRecord(query_id=f"q_{idx:03d}", query_text=text, topic_slug=slug))
        idx += 1

    return queries
