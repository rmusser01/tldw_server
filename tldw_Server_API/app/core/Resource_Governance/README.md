# Resource Governor

Centralized rate limiting and concurrency control with policy-based configuration, DB/file-backed stores, and optional Redis backend. This module enforces request, token, and stream limits across endpoints and integrates with FastAPI via helpers and optional middleware.

## Overview & PRD
- Design PRD: `Docs/Product/Completed/AuthNZ-Refactor/Resource_Governor_PRD.md`
- Architecture decision: `Docs/ADR/018-resource-governance-endpoint-policy-and-route-map.md`
- Example policies YAML: `tldw_Server_API/Config_Files/resource_governor_policies.yaml`

## Retry identity and accounting

Use a fresh server-generated ID for every independently executed HTTP request. Keep
`X-Request-ID` for tracing. Each audio job or stream owns its own concurrency slot.
Callers can omit `op_id` when each `reserve` is a new charge.

For a retry of the same logical operation, reuse the trusted `op_id`. The memory
and Redis governors replay the first decision and handle within the record lifetime
for the same entity and policy, even after settlement. Changing categories, units,
service, endpoint or operation with the same ID raises `ValueError`. Commit and
refund replay independently per handle. Redis workers coordinate concurrent
reservations with a renewable, operation-scoped claim. During an outage the configured failure mode
still applies, and local fallback cannot deduplicate across workers.

The token ledger charges each `log_llm_usage` call independently by default.
Pass the same server-issued `operation_id` only to retry a single ledger charge.
The usage log still records each attempt.

## New endpoints checklist (RG-aware design)

- When adding new API endpoints, first wire authentication/authorization via `get_auth_principal` together with `RequirePermission(...)` / `RequireRole(...)` (and `require_service_principal()` for service-only routes). Authorization should be claim-first; do not gate new behavior on `AUTH_MODE` or `is_single_user_mode()` / `is_multi_user_mode()` checks.
- A new router is governed automatically: any unmapped `/api/` route resolves to the catch-all `default` policy (see `policy_resolver.py` and [ADR-056](../../../../Docs/ADR/056-resource-governor-safety-net.md)). You don't have to do anything for baseline coverage.
- To give an endpoint a **dedicated** policy instead of the safety-net default:
  - Add or reuse a policy in the RG policy store (`resource_governor_policies.yaml` or DB-backed `rg_policies`).
  - Map it via `route_map.by_tag` (preferred — tag the router, and the mapping follows every route under it) or `route_map.by_path` (for one specific, sensitive route; a `by_path` entry always wins over a tag).
  - Where feasible, add or extend tests so RG-enforced behavior is covered at the HTTP level (200/429 behavior, `Retry-After` and `X-RateLimit-*` headers, and token/stream caps).
- The route-map lint (`Helper_Scripts/ci/rg_route_map_lint.py`, allowlist `Helper_Scripts/ci/rg_route_map_lint_allowlist.txt`) fails CI on a `by_path` pattern that matches nothing or is fully shadowed by an earlier one, and on a `by_tag` key that no served route uses. Fix the mapping (or add a justified allowlist entry) rather than ignoring the failure.

## Policy Store Selection (env)
- `RG_POLICY_STORE`: `file` (default) or `db`
- `RG_POLICY_PATH`: path to YAML when using `file` store (defaults to `tldw_Server_API/Config_Files/resource_governor_policies.yaml`)
- `RG_POLICY_RELOAD_ENABLED`: `true|false` (default `true`)
- `RG_POLICY_RELOAD_INTERVAL_SEC`: reload interval in seconds (default `10`)

## Backend Selection (env)
- `RG_BACKEND`: `memory` (default) or `redis`
- `RG_REDIS_FAIL_MODE`: `fallback_memory` (default) | `fail_closed` | `fail_open`
  - Once a Redis command and a PING right after it both fail (refused, reset or timed out), the governor stops calling Redis for `RG_REDIS_UNREACHABLE_COOLDOWN_SEC` seconds (default 10; `0` turns it off) and answers by this fail mode, then probes Redis with one command at a time. The fail mode then lasts up to about 15 s after Redis returns. RG's client waits at most 5 s to connect and for each reply, unless `REDIS_URL` sets `socket_timeout` or `socket_connect_timeout` (ADR-081, TASK-13882).
- `REDIS_URL`: Redis connection URL (used when backend=redis). If unset, defaults to `redis://127.0.0.1:6379`.
- Determinism (tests/dev): `RG_TEST_FORCE_STUB_RATE=1` prefers in‑process rails for requests/tokens when running Redis backend, stabilizing burst vs steady retry‑after behavior in CI.

## DB Policy Store Bootstrap

Configure env for DB store and AuthNZ:
- `RG_POLICY_STORE=db`
- `AUTH_MODE=multi_user`
- `DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DBNAME`

Option A — Python bootstrap (no HTTP):
```
python - << 'PY'
import asyncio
from tldw_Server_API.app.core.Resource_Governance.policy_admin import AuthNZPolicyAdmin

async def main():
    admin = AuthNZPolicyAdmin()
    await admin.upsert_policy("chat.default", {"requests": {"rpm": 120, "burst": 2.0}, "tokens": {"per_min": 60000, "burst": 1.5}}, version=1)
    await admin.upsert_policy("embeddings.default", {"requests": {"rpm": 60, "burst": 1.2}}, version=1)
    await admin.upsert_policy("audio.default", {"streams": {"max_concurrent": 2, "ttl_sec": 90}}, version=1)
    print("Seeded rg_policies (DB store)")

asyncio.run(main())
PY
```

Option A2 — Seed DB from YAML (no HTTP):
```
# Seeds missing policy_ids referenced by route_map (default)
python -m tldw_Server_API.app.core.Resource_Governance.seed_db_from_yaml

# Seed all YAML policies
python -m tldw_Server_API.app.core.Resource_Governance.seed_db_from_yaml --all
```

Option B — Admin API (HTTP):
1) Obtain an admin JWT (login as admin in multi-user mode).
2) Upsert policies via API:
```
curl -X PUT \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"payload": {"requests": {"rpm": 120, "burst": 2.0}, "tokens": {"per_min": 60000, "burst": 1.5}}, "version": 1}' \
  http://127.0.0.1:8000/api/v1/resource-governor/policy/chat.default

curl -X PUT \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"payload": {"requests": {"rpm": 60, "burst": 1.2}}, "version": 1}' \
  http://127.0.0.1:8000/api/v1/resource-governor/policy/embeddings.default
```

Verify snapshot and list:
```
curl -H "Authorization: Bearer $ADMIN_TOKEN" http://127.0.0.1:8000/api/v1/resource-governor/policy?include=ids
curl -H "Authorization: Bearer $ADMIN_TOKEN" http://127.0.0.1:8000/api/v1/resource-governor/policies
```

## Sample Policy YAML (route_map merging)

Provide a YAML at `RG_POLICY_PATH` to supply/override `route_map` while using DB-backed policies. Example:
```
schema_version: 1
defaults:
  fail_mode: fail_closed
  algorithm:
    requests: token_bucket
    tokens: token_bucket

policies:
  chat.default:
    requests: { rpm: 120, burst: 2.0 }
    tokens:   { per_min: 60000, burst: 1.5 }
    scopes: [global, user, conversation]
  embeddings.default:
    requests: { rpm: 60, burst: 1.2 }
    scopes: [user]

route_map:
  by_tag:
    chat: chat.default
    embeddings: embeddings.default
  by_path:
    "/api/v1/chat/*": chat.default
    "/api/v1/embeddings*": embeddings.default
```

Notes
- When `RG_POLICY_STORE=db` is active, the loader merges the file’s `route_map` into the snapshot containing DB policies. File `route_map` takes precedence on conflicts.
- IMPORTANT: When `RG_POLICY_STORE=db` is active, YAML `policies:` are not used at runtime. Every `policy_id` referenced by `route_map` must exist in the DB store (`rg_policies`) or ingress enforcement will fail closed for that route (because missing request limits default to deny).
- In-memory request and token buckets switch rates when the loader publishes a policy snapshot. Elapsed time before publication earns credit at the previous rate. A higher capacity grants the difference immediately, a lower capacity caps the available balance, and unchanged limits preserve accrued credit. This also applies to idle tenants.
- With `RG_ENABLED=false`, diagnostics can still read the current policy. Each request releases its temporary governor when it finishes.
- Durable daily caps can be specified with `daily_cap` under any category and are enforced via `ResourceDailyLedger` (e.g., `tokens.daily_cap`, `workflows_runs.daily_cap`).
- A `streams`/`jobs` reservation can carry its own limit: `RGRequest(categories={"jobs": {"units": 1, "max_concurrent": 2, "ttl_sec": 120}})`. That limit and TTL replace the policy's `max_concurrent`/`ttl_sec` for the request, and only the caller's own bucket is charged (never `global`). Per-user concurrency quotas use this (`core/Usage/concurrency_quota.py`, ADR-076).
- Proxy/IP scoping (opt-in env):
  - `RG_TRUSTED_PROXIES`: comma-separated reverse-proxy hosts/CIDRs.
  - `RG_CLIENT_IP_HEADER`: header to use only with a valid physical peer in that list (for example, `X-Forwarded-For`). Leave either unset to use the physical peer.
  - `X-Forwarded-For` is parsed as a complete chain from the trusted edge inward (right-to-left); a malformed chain falls back to the physical peer. Any other header must be one plain IP literal.
  - Invalid physical peers resolve to the safe `unknown` sentinel. If AuthNZ forwarding is also enabled, use equivalent trusted-proxy sets and compatible headers so login lockouts and RG derive the same client identity.
- Metrics cardinality (env): `RG_METRICS_ENTITY_LABEL`: `true|false` (default `false`)

A reservation acquires all configured request and token windows and stream and job slots together across the caller’s active scopes. A live capacity denial leaves the caller’s other limits available. Retries of an explicit operation on a functioning Redis backend return the published handle or denial while its receipt lives. If Redis loses the receipt, the daily ledger still recognizes that operation’s completed charge. A cancelled, unpublished admission releases its own charges so a later retry can spend normally.

### Expiry and idle entities

The memory governor tracks deadlines for reservations, operation results and
individual leases. Activity on any entity drains expired entries. Renewal
updates live leases, and a release can still find leases that outlast the
default handle lifetime. Checks and denials leave no new full buckets behind.
An idle bucket can be reclaimed after ten minutes only if it has fully refilled.
A slower policy therefore retains its debt for as long as necessary.

Redis rate windows expire after their window plus a clock-skew allowance.
Each lease sorted set expires after its last member plus the same allowance,
including when different callers supply different lease durations. Shared
operation receipts retain their existing replay period. Workers retain counts
per charged scope until the last applicable window or lease ends, so a
temporary Redis failure can still be handled locally. A successful read
showing that a published handle is gone prevents an old worker from renewing
or refunding work already settled elsewhere.


## Simple Middleware (default‑on)

- Resolution order: path-based mapping (`route_map.by_path`) first, then tag-based mapping (`route_map.by_tag`). Wildcards like `/api/v1/chat/*` match by prefix.
- Entity derivation: prefers authenticated user (`user:{id}`), then API key id/hash (`api_key:{id|hash}`), then the configured trusted proxy header; otherwise falls back to the physical peer or safe `unknown` sentinel.
- For policies with user/api_key scopes and no global/ip/entity fallback, governed single-user cookie requests without explicit Authorization or X-API-KEY headers first resolve the canonical AuthNZ principal. All sessions for one owner share the user quota, and endpoint authentication reuses the request's cached AuthContext. Invalid sessions retain canonical authentication errors; cookies are never used as quota identifiers. Existing CSRF and endpoint authorization still apply. See [ADR-044](../../../../Docs/ADR/044-cookie-session-governance-owner-preflight.md).
- Behavior: performs a pre-check/reserve for the `requests` category before calling the endpoint and commits afterwards. On denial, sets `Retry-After` and `X-RateLimit-*` headers. On success, injects accurate `X-RateLimit-*` headers using a governor `peek` when available.
- Scope: this middleware enforces **requests only**. Categories such as `tokens`, `streams`, `jobs`, and `minutes` require explicit endpoint-level RG reserve/commit plumbing (for example chat/embeddings tokens, audio streaming concurrency).
- Enabled automatically whenever `RG_ENABLED=1`.

Headers on success/deny:
- Deny (429): `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining=0`, `X-RateLimit-Reset` (seconds until retry).
- Success: `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` computed via peek for the `requests` category.

## Email verification resends

The resend handler requires both `authnz.resend_verification` (global and IP) and `authnz.resend_verification.email` (one request per minute per normalized recipient). Keep both definitions when overriding the policy store. The endpoint returns the generic response without sending mail if it cannot obtain admission, including when RG is disabled.

For a multi-worker deployment, configure the shared Redis governor and supply the same private `TLDW_LOG_HASH_SECRET` on each worker. A memory governor or process-local hash fallback cannot enforce a shared recipient bucket across workers. Keep the specific resend route mapping and the fail-closed settings in the shipped policy file.

## Diagnostics

- Capability probe (admin): `GET /api/v1/resource-governor/diag/capabilities`
  - Returns: `backend`, `real_redis`, `tokens_lua_loaded`, `multi_lua_loaded`, `last_used_tokens_lua`, `last_used_multi_lua`.
  - Route is gated by admin auth; in single‑user mode admin is allowed by default.
  - To avoid minute-boundary flakiness, Redis backend maintains an acceptance‑window guard for requests; `RG_TEST_FORCE_STUB_RATE=1` prefers local rails during CI.

## Testing

### Real Redis (optional)
- Optional integration tests validate the multi-key Lua path on a real Redis.
  - Set one of: `RG_REAL_REDIS_URL=redis://localhost:6379` (preferred) or `REDIS_URL=redis://localhost:6379`
  - Run: `pytest -q tldw_Server_API/tests/Resource_Governance/integration/test_redis_real_lua.py`
  - The `real_redis` fixture verifies connectivity (no in-memory fallback) and skips if Redis unavailable.

### Middleware
- Middleware tests run against tiny stub FastAPI apps and don’t require full server startup.
- Useful env toggles during manual experiments:
  - `RG_ENABLED=1`
- Tests:
  - `pytest -q tldw_Server_API/tests/Resource_Governance/test_middleware_simple.py`
  - `pytest -q tldw_Server_API/tests/Resource_Governance/test_middleware_tokens_headers.py`
  - `pytest -q tldw_Server_API/tests/Resource_Governance/test_middleware_enforcement_extended.py`

## Operator examples

- Local dev (file policies, memory backend):
  - `RG_ENABLED=1`
  - `RG_POLICY_STORE=file`
  - `RG_POLICY_PATH=tldw_Server_API/Config_Files/resource_governor_policies.yaml`
  - `RG_BACKEND=memory`
  - `RGSimpleMiddleware` is attached automatically on startup.
- Production with DB policy store + Redis:
  - `RG_ENABLED=1`
  - `RG_POLICY_STORE=db` (AuthNZ `rg_policies` as source of truth)
  - `RG_BACKEND=redis`
  - `RG_REDIS_URL=redis://user:pass@redis-host:6379/0`
  - `RG_REDIS_FAIL_MODE=fail_closed` for strict ingress enforcement, or `fallback_memory` to prefer availability on non-critical paths.
- Route-map driven ingress:
  - Keep `route_map.by_path` in `resource_governor_policies.yaml` aligned with your primary ingress routes (for example `/api/v1/chat/* → chat.default`, `/api/v1/embeddings* → embeddings.default`).
  - Enable `RG_ENABLED=1` so `RGSimpleMiddleware` resolves `policy_id` from the route map and emits standard `Retry-After` / `X-RateLimit-*` headers on 429 responses.

### Cost-unit event identity

`record_cost_units_for_entity` returns the units newly inserted in the daily ledger. It returns zero for a duplicate, zero consumption, or an unavailable ledger. An omitted `op_id` identifies an independent charge. To retry a known charge, preserve its server-owned operation ID and original `occurred_at` timestamp. The database deduplicates within one UTC day, entity and category.

Chat keeps one settlement per hosted-plan completion. HTTP transcription assigns an ID to the actual transcription. Streaming transcription assigns a separate ID to each periodic minute flush and the final fractional flush within a server-identified connection. Client correlation headers and socket query parameters remain available for tracing.
