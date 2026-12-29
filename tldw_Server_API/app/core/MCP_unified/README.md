# MCP Unified Module - Production Ready

> **Current state:** Unified MCP is embedded in TLDW Server today. The standalone package/gateway is planned but not shipped in this tree yet. Use the TLDW Server launch path unless a future release explicitly says the standalone gateway is available.

## 1. Descriptive of Current Feature Set

- Purpose: Secure, production-ready Model Context Protocol (MCP) server with HTTP + WebSocket transport, JWT/RBAC, rate limiting, idempotency, module system, and Prometheus metrics.
- Capabilities:
  - Protocol: JSON-RPC 2.0 over WS/HTTP, tool execution, modules registry, resources/prompts discovery.
  - Security: Auth modes (AuthNZ JWT, MCP JWT, API keys), RBAC, rate limits, input validation, optional mTLS via proxy.
  - Operations: Health, status, module health, metrics (JSON + Prometheus), circuit breakers, runtime tuning.
  - Deployment: Env-first config, Redis-backed limiters, Postgres/SQLite backends.
- Inputs/Outputs:
  - Inputs: JSON-RPC requests (HTTP or WS) encapsulated as `MCPRequest`.
  - Outputs: `MCPResponse` for single/batch requests; JSON metrics/status payloads; Prometheus text.
- Related Endpoints (selected; mounted under `/api/v1/mcp`):
  - WebSocket `/ws`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:206
  - POST `/request`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:252
  - POST `/request/batch`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:366
  - GET `/status`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:453
  - GET `/metrics`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:476
  - GET `/metrics/prometheus`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:499
  - POST `/tools/execute`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:622
  - GET `/modules` and `/modules/health`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:711, 757
  - GET `/resources` and `/prompts`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:792, 838
  - POST `/auth/token` and `/auth/refresh`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:886, 968
  - GET `/health`: tldw_Server_API/app/api/v1/endpoints/mcp_unified_endpoint.py:1014
- Related Schemas/Types:
  - `MCPRequest`, `MCPResponse`, `RequestContext`: tldw_Server_API/app/core/MCP_unified/protocol.py:58, 90, 106
  - Server facade: `MCPServer`: tldw_Server_API/app/core/MCP_unified/server.py:108

## 2. Technical Details of Features

- Architecture & Components
  - Core server (`server.py`), protocol (`protocol.py`), auth/RBAC/rate limiter modules, module system (`modules/`), monitoring (`monitoring/metrics.py`).
  - Circuit breakers and runtime controls per module (concurrency limits, backoff, idempotency cache).
  - WS hardening: header/subprotocol auth, origin allowlist, query auth disabled by default.
- Data & Storage
  - Optional Postgres + Redis; SQLite defaults supported for local/offline.
- Configuration
  - Env-first configuration; secure defaults; test/development knobs gated.
- Security
  - JWT-based auth (AuthNZ tokens preferred), API keys, RBAC, schema validation, and SSRF/egress enforcement delegated where applicable.
- Observability
  - JSON metrics + Prometheus endpoint; health/status routes; request/operation counters.

## 3. Developer-Related/Relevant Information for Contributors

- Quick Start & Environment: See “🚀 Quick Start” below for env vars, dependencies, running tests, and starting the server.
- Folder Structure: See “📁 Directory Structure”.
- Endpoints: See “📊 API Endpoints” with WS/HTTP examples and auth modes.
- Monitoring & Health: See “📈 Monitoring”.
- Security Hardening: See “🔐 Production Hardening” and “🛡️ Security Checklist”.
- Adding Modules: See “➕ Adding Modules (Autoload)” and authoring guide in Docs.
- Tests: `tldw_Server_API/app/core/MCP_unified/tests/*` (unit/integration/security). Run with `pytest -m ...` markers.

---

## Overview
A secure, production-ready Model Context Protocol implementation that consolidates MCP v1 and v2 with enterprise-grade features.

## Tool Execution Failure And Replay Contract

Expected tool failures use the MCP `tools/call` result envelope. The result sets
`isError: true` and contains a server-selected reason code and public message;
it is not a JSON-RPC request failure. JSON-RPC errors remain reserved for
request/protocol failures such as malformed requests, authorization failures,
and invalid parameters.

`rate_limit_fail_closed` is trusted, server-authored tool metadata, not a caller
option. When it is the JSON boolean `true`, only a failure of the rate-admission
backend changes behavior: the call returns the sanitized
`rate_limit_unavailable` tool error before module dispatch. Actual rate-limit
denials keep their existing response, and tools without the flag keep their
compatibility behavior.

When a module's LLM call is refused because the calling user is over an LLM
quota, the call returns the `llm_quota_exceeded` tool error. It is one user's
limit, not a module fault, so the module circuit breaker does not count it. A moderation refusal
(`llm_policy_refused`) is handled the same way: one user's blocked text must not open the breaker.

### Idempotency Partitioning And Retention

For an effectful call with an idempotency key, replay ownership is partitioned
by all of these dimensions:

- owner identity (authenticated user, with the existing client/anonymous fallback);
- module and tool;
- normalized idempotency key;
- canonical public-argument fingerprint; and
- optional explicit, server-authenticated active organization/team scope.

Generic request metadata does not select the active scope. Personal calls
without an active scope retain the legacy key shape:

```text
<owner>|module:<module>|tool:<tool>|key:<key>
```

An authenticated active scope inserts
`|scope:sha256:<64-lowercase-hex>|` before the key segment. The scope component
contains only the SHA-256 digest in owner, argument-binding, and result keys;
raw organization and team IDs are never included. The same owner, key, and
arguments in a different authenticated active scope therefore use a different
replay domain.

A successful normalized response may be retained in the bounded local cache or
Redis for the configured TTL. The cached object is the complete tool success
payload and may contain sensitive model or tool output, including content
derived from sensitive input. Operators must secure both local process memory
and Redis accordingly. Failed executions are not result-cached, but the
argument fingerprint remains bound for the same TTL after failure. A retry with
the same key and arguments may execute again; using the key with different
arguments remains a conflict.

Replay intentionally returns the original cached response until TTL expiry.
Mutable downstream content, provider settings, model configuration, and tool
definition changes completed before the current call was prepared can replay
prior cached output. Tool-definition drift after the current preparation fails
closed as `stale_prepared_call` instead of replaying. Use a new idempotency key
when fresh downstream state is required.

After a valid success, serialization, Redis persistence, or lock-release
degradation does not replace the caller's result. The manager keeps a bounded
process-local replay copy when possible and reports degraded persistence. This
preserves the success but weakens cross-process replay guarantees; it is not a
durable exactly-once claim.

### Idempotency Bounds

These names and bounds come directly from `MCPConfig`:

| Environment variable | Default | Accepted range | Purpose |
|---|---:|---:|---|
| `MCP_IDEMPOTENCY_TTL_SECONDS` | 300 | 1-604800 seconds | Result and argument-binding retention |
| `MCP_IDEMPOTENCY_CACHE_SIZE` | 512 | 1-100000 entries | Bounded local cache/binding capacity |
| `MCP_IDEMPOTENCY_WAIT_SECONDS` | 5 | 1-30 seconds | Local/Redis pre-owner contention wait |
| `MCP_IDEMPOTENCY_FINALIZE_SECONDS` | 5 | 1-15 seconds | Cancellation-shielded Redis success finalization bound |
| `MCP_IDEMPOTENCY_RESULT_MAX_BYTES` | 256000 | 1-1000000 bytes | Strict canonical success-payload limit |

The contention bound applies only before ownership. Expiry returns the stable
`idempotency_in_progress` tool error without dispatch; it never times out module
execution after the owner callback starts. Strict serialization and the local
replay copy commit before remote finalization. Redis result storage and
ownership-token-checked lock release then run in a manager-owned task for the
finalization bound; a timed-out task is cancelled and receives a second bounded
drain. There is no separate idempotency lock-TTL environment variable. Lock TTL
is derived as the greater of the replay TTL and twice the module timeout plus
the finalization bound, with a hard maximum of 604800 seconds.

## Note task pagination

`notes.tasks.list` filters tasks across all permitted notes before applying
`offset` and `limit`. Tasks appear oldest first, with task ID breaking ties.
An empty explicit note scope returns no tasks.

For a list restricted to explicit note IDs, `reconcile_limit` caps how many
notes the tool checks for checklist changes in note ID order. Tasks already
stored for other permitted notes remain eligible for the same page. Use
`reconcile_limit=0` for a read-only list.

## Internal Bounded Model Completion

The default runtime dependency bundle supplies a lazy
`model_completion_port_factory`. It is an internal composition contract, not a
tool, endpoint, or execution switch. Constructing the bundle does not construct
a port or perform completion configuration, database, or provider I/O. Skills
execution remains disabled and is owned by the later runner task.

The factory accepts frozen operator `ModelCompletionPortSettings`: canonical
`openai`, one fixed model, run timeout 1-120 seconds, and cancellation cleanup
1-15 seconds. It returns a managed port with health, shutdown, and complete
ownership draining. Unsupported providers, malformed policies, or uncertified
paths return an unhealthy port with a static shared-infrastructure failure.
Health checks never call a provider.

Host configuration uses `[MCP-Model-Completion]` in `config.txt` with one
`policy_json` value. It must be a JSON object of at most 65,536 UTF-8 bytes,
with no duplicate or unknown fields. The required object shape is:

```json
{
  "accounting": {
    "input_cost_units_per_token": 0,
    "output_cost_units_per_token": 0,
    "monthly_token_limit": 1000000,
    "monthly_cost_limit": 1000000000,
    "governor_policy_id": "mcp.completion",
    "input_token_overhead": 32,
    "governor_tokens_per_cost_unit": 1000
  },
  "governor": {
    "requests": {"rpm": 60, "burst": 1},
    "tokens": {"per_min": 500000, "burst": 1},
    "jobs": {"max_concurrent": 2, "ttl_sec": 135},
    "scopes": ["user"],
    "fail_mode": "fail_closed"
  },
  "output_token_field": "max_completion_tokens"
}
```

This example is structural, not provider pricing. Set the two per-token weights
explicitly in integer nanodollars; zero means an explicitly zero-priced model.
Accounting counts and prices are nonnegative signed-64-bit integers, and the
tokens-per-governor-unit divisor is positive. The monthly limits must be
explicit integers or `null` for no additional operator ceiling. Active hosted
Billing limits still apply; canonical usage recording is required even when
hosted Billing is inactive. Governor cost-unit estimates are separate from
nanodollars; the in-process governor does not enforce a cost-per-minute bucket.
Such a bucket is rejected, not accepted as an ignored control. Monetary limits
are enforced by the durable monthly scope accounting boundary.

Governor rates, bursts, concurrency, and lease duration must be positive
non-boolean integers. Bucket capacities must be at most `2**53 - 1`; token
capacity must cover the largest hard-bounded request, so the
ordinary governor cannot silently clamp its reservation. Lease duration must
cover run plus cleanup, with a maximum of 3,600 seconds. Scopes must include
`user`, may additionally include `global`, and may not repeat. Only
`fail_closed` is accepted, and policy ID `default` is rejected. The output token
field must be `max_completion_tokens` or `max_tokens`, explicitly selected for
the fixed model's native contract.

The first production composition certifies a dedicated in-process memory
governor. `RG_BACKEND` must be absent or exactly `memory`; selecting Redis or
another backend makes this port unavailable, without substituting memory.
Concurrency and rate buckets are therefore per port/process, while durable
monthly scope reservations remain shared through AuthNZ. Multi-process
concurrency requires a separately certified shared governor; the factory's
trusted injection seams do not certify one automatically.

The factory captures server provider configuration and policy once per port.
The endpoint comes only from the captured `openai_api` base URL fields; it never
falls back to a request endpoint or discovers a provider. Scoped credentials
cannot override it. Missing explicit endpoint configuration is unavailable.
Provider/model/pricing changes require construction of a replacement port and
complete shutdown draining of its predecessor. Internal test seams can inject
repositories, billing, governor, clock, and certified transport; none is
accepted from request metadata.

## External server retries and circuit breakers

For host-managed WebSocket and stdio servers, configure each server in
[`mcp_external_servers.yaml`](../../../Config_Files/mcp_external_servers.example.yaml).
Connection and tool discovery each have a separate `retries.max_attempts` budget
including the first attempt (default 1). The host waits `retries.backoff_seconds`
between attempts after timeouts and transient transport failures. If a catalog
continuation loses its connection, a retry starts from the first page. Invalid
catalogs and local configuration errors do not trigger retries.

**The host never retries a tool invocation.** An upstream write may have completed
even when its reply timed out. Verify the result upstream before resubmitting.

Each manager tracks consecutive failures per server. Connecting and discovering
together count as one operation after retries. An exception from a tool dispatch
also counts once. A completed exchange resets the count, including a valid tool
error response. Cancellation, policy denials and credential lookup errors do not
count. Telemetry counts actual adapter attempts separately.

At `circuit_breaker.failure_threshold` failures (default 5), discovery and calls
return `external_server_circuit_open` without contacting the adapter. After
`recovery_timeout_seconds` (default 60), the next operation probes the server.
Success closes the circuit and failure restarts the cooldown. Check
`telemetry.circuit_state` for `closed`, `open` or `half_open`. If a configuration
change fails discovery, the replacement keeps its own cooldown and the existing
adapter keeps its previous circuit until a successful swap.

## Managed External Credential Brokering

Managed external MCP servers now follow a brokered runtime model instead of static secret hydration.

- Runtime registry payloads stay auth-neutral. Managed server configs are loaded with `auth.mode=none`, and durable headers/env are not baked into adapter config.
- Effective policy and MCP Hub credential bindings are resolved at call time.
- Managed secret refs and legacy encrypted slot secrets are translated into transient execution headers/env only for the active tool call.
- Transport adapters must not persist brokered secret values in long-lived state, config snapshots, telemetry, or logs.

Calls to different servers can proceed concurrently. Each server queues calls,
discovery and adapter replacement together. Queued calls recheck current policy
before dispatch. A call waiting on a replaced adapter must be retried against the
new catalog. Status probes can run during calls. Shutdown stops new calls and
drains each adapter independently before closing it.

Current enterprise support matrix for this path:

- OIDC-backed AuthNZ federation is the supported identity source in phase 1.
- Local encrypted secret refs (`local_encrypted_v1`) are the first managed backend.
- Brokered credentials are applied per execution for managed websocket and stdio external MCP servers.

## ✅ What's Been Built

### Core Components
- **Secure Configuration** (`config.py`) - All secrets from environment variables
- **MCP Server** (`server.py`) - WebSocket and HTTP support with connection management
- **Protocol Handler** (`protocol.py`) - Full JSON-RPC 2.0 implementation
- **Module System** (`modules/`) - Extensible module architecture with health checks

### Security Layer (All vulnerabilities fixed!)
- **JWT Authentication** (`auth/jwt_manager.py`) - No hardcoded secrets, token rotation
- **RBAC** (`auth/rbac.py`) - Fine-grained permissions with role inheritance
- **Rate Limiting** (`auth/rate_limiter.py`) - Token bucket and sliding window algorithms

### Production Features
- **Health Monitoring** - Automatic health checks with circuit breakers
- **Metrics Collection** (`monitoring/metrics.py`) - Prometheus-compatible metrics
- **Connection Pooling** - Efficient resource management
- **Graceful Degradation** - Circuit breaker pattern for resilience

## 🚀 Quick Start

For an end-to-end first success, use the Golden Path Quickstart in `Docs/MCP/Unified/User_Guide.md`. The commands below are contributor-oriented runtime checks, not a standalone gateway install flow.

### 1. Set Required Environment Variables

```bash
# Generate secure secrets
export MCP_JWT_SECRET=$(openssl rand -base64 32)
export MCP_API_KEY_SALT=$(openssl rand -base64 32)

# Optional configuration
export MCP_LOG_LEVEL=INFO
export MCP_RATE_LIMIT_RPM=60
export MCP_DATABASE_URL=sqlite+aiosqlite:///./Databases/mcp_unified.db
```

### 2. Install Dependencies

```bash
pip install fastapi uvicorn loguru pydantic PyJWT passlib bcrypt aiosqlite
```

### 3. Run Tests

```bash
python -m pytest tldw_Server_API/app/core/MCP_unified/tests/ -v
```

### 4. Start Server

```python
from tldw_Server_API.app.core.MCP_unified import get_mcp_server

server = get_mcp_server()
await server.initialize()
```

## 📁 Directory Structure

```
MCP_unified/
├── __init__.py              # Main exports
├── config.py                # Secure configuration
├── server.py                # MCP server
├── protocol.py              # Protocol handler
├── auth/                    # Authentication & authorization
│   ├── jwt_manager.py       # JWT management (no hardcoded secrets!)
│   ├── rbac.py             # Role-based access control
│   └── rate_limiter.py    # Rate limiting
├── modules/                 # Module system
│   ├── base.py             # Base module interface
│   ├── registry.py         # Module registry
│   └── implementations/    # Module implementations
├── monitoring/              # Observability
│   └── metrics.py          # Metrics collection
└── tests/                   # Test suite
    └── test_basic_functionality.py

```

## 🔒 Security Features

### No Hardcoded Secrets
- All sensitive configuration from environment variables
- Validation on startup to prevent use of default values
- Secure random generation if not provided (with warnings)

### Authentication & Authorization
- JWT with access and refresh tokens
- Token rotation for enhanced security
- Fine-grained RBAC with permission inheritance
- API key management with PBKDF2 hashing

### WebSocket Hardening
- Require WS authentication in production (`MCP_WS_AUTH_REQUIRED=true`)
- Explicitly set allowed origins (`MCP_WS_ALLOWED_ORIGINS=http://your-ui:port`)

### Client Certificate (mTLS) via Reverse Proxy
- Enforce client certs by enabling `MCP_CLIENT_CERT_REQUIRED=true`
- Configure the header asserted by your proxy (default `x-ssl-client-verify`)
- Set `MCP_CLIENT_CERT_HEADER_VALUE` to the exact success sentinel (e.g., `SUCCESS`)
- Only trusted proxies may assert this header - set `MCP_TRUSTED_PROXY_IPS` to your proxy CIDRs
- X-Forwarded-For is honored only from trusted proxies (`MCP_TRUST_X_FORWARDED=true` if desired)

Note: In test mode (`TEST_MODE=true`) the harness peer is treated as trusted for convenience.

### Rate Limiting
- Multiple algorithms (Token Bucket, Sliding Window)
- Per-user and per-endpoint limits
- Redis support for distributed deployments
- Automatic cleanup of old entries

### Input Validation
- Pydantic models for all inputs
- SQL injection prevention
- XSS protection
- Request size limits

### SSRF Protection (Media Ingestion)
- Media module only accepts `http/https` URLs
- Rejects `.local` and hosts resolving to loopback/private/link-local/reserved/multicast IPs
- Enforce allowed ports (`80,443` by default)
- Optional allowlist per deployment via module settings:
  - `allowed_domains`: ["example.com", "cdn.example.com"]
  - `allowed_ports`: [80, 443]
  - `blocked_domains`: ["unwanted.tld"]

## 🎯 Key Improvements Over Original

| Feature | Original MCP v1/v2 | Unified MCP |
|---------|-------------------|-------------|
| JWT Secret | Hardcoded in code | Environment variable |
| Rate Limiting | Basic/None | Advanced with Redis support |
| Health Checks | None | Automatic with caching |
| Circuit Breakers | None | Built-in with configurable thresholds |
| Metrics | None | Prometheus-compatible |
| Input Validation | Basic | Comprehensive with Pydantic |
| Error Handling | Generic | Detailed with proper codes |
| Testing | Minimal | Comprehensive test suite |

## 📊 API Endpoints

### Authentication

MCP Unified supports multiple authentication methods:

- AuthNZ JWT (preferred): `Authorization: Bearer <AuthNZ access token>`
- MCP JWT (back-compat): `Authorization: Bearer <MCP JWT>`
- API Key (HTTP): `X-API-KEY: <api_key>`
- API Key (WebSocket): query param `api_key=<api_key>`

When using API keys, RequestContext.metadata includes `org_id` and `team_id` (if present on the key) so modules can scope behavior.

### WebSocket
```
ws://localhost:8000/api/v1/mcp/ws?client_id=<id>&token=<jwt>
# or
ws://localhost:8000/api/v1/mcp/ws?client_id=<id>&api_key=<api_key>
# Recommended (headers/subprotocol):
#   Authorization: Bearer <token>
#   Sec-WebSocket-Protocol: bearer,<token>
```

### HTTP Endpoints
- `POST /api/v1/mcp/request` - Process MCP request
- `GET /api/v1/mcp/status` - Server status
- `GET /api/v1/mcp/metrics` - Server metrics (admin only)
- `GET /api/v1/mcp/tools` - List available tools (auth required; RBAC-filtered)
- `POST /api/v1/mcp/tools/execute` - Execute tool (auth required)
- `POST /api/v1/mcp/auth/token` - Issue demo MCP tokens when explicitly enabled
- `POST /api/v1/mcp/auth/refresh` - Rotate refresh tokens (JSON body required)
- `GET /api/v1/mcp/health` - Health check

#### Refresh Token Contract
- `POST /api/v1/mcp/auth/refresh` accepts refresh credentials in the request body:
  - `{"refresh_token":"<token>","token_id":"<optional-token-id>"}`
- Query-string refresh token transport is rejected to avoid leaking secrets via URLs/logs.

#### Tool Discovery & Catalogs
- Reduce discovery size by grouping tools into catalogs (global, org, team).
- Filtering:
  - HTTP: `GET /api/v1/mcp/tools?catalog=<name>` or `?catalog_id=<id>`
  - JSON-RPC: `tools/list` with `{ catalog?: string, catalog_id?: number }`
- Name resolution respects caller context with precedence `team > org > global`; `catalog_id` takes precedence.
- Responses include `canExecute` per tool; catalog membership does not grant execution rights.
- See `Docs/MCP/mcp_tool_catalogs.md` for admin/manager APIs to create/manage catalogs.

## 🛡️ Production Checklist

- Set secure secrets: `MCP_JWT_SECRET`, `MCP_API_KEY_SALT`
- Enforce WS auth: `MCP_WS_AUTH_REQUIRED=true`
- Configure `MCP_WS_ALLOWED_ORIGINS`
- Keep WS query-parameter auth disabled (default): `MCP_WS_ALLOW_QUERY_AUTH=0`; use headers/subprotocol instead
- If using mTLS via proxy: set `MCP_CLIENT_CERT_REQUIRED=true`, `MCP_CLIENT_CERT_HEADER_VALUE`, and `MCP_TRUSTED_PROXY_IPS`
- Keep rate limiting enabled; configure Redis for multi-instance
- Do not use wildcard CORS in production

## 🧪 Testing

Run the comprehensive test suite:

```bash
# All tests
pytest tldw_Server_API/app/core/MCP_unified/tests/ -v

# Specific test categories
pytest -m unit        # Unit tests
pytest -m integration # Integration tests
pytest -m security    # Security tests
```

## 📝 Module Development

Create a new module by extending `BaseModule`:

```python
from tldw_Server_API.app.core.MCP_unified.modules import BaseModule

class MyModule(BaseModule):
    async def on_initialize(self):
        # Initialize resources
        pass

    async def check_health(self) -> Dict[str, bool]:
        return {"service": True}

    async def get_tools(self) -> List[Dict[str, Any]]:
        return [...]

    async def execute_tool(self, tool_name: str, arguments: Dict[str, Any]):
        # Execute tool with circuit breaker
        return await self.execute_with_circuit_breaker(
            self._do_work, arguments
        )
```

## ➕ Adding Modules (Autoload)

Modules can be autoloaded via YAML or environment variables:

- YAML (default path `tldw_Server_API/Config_Files/mcp_modules.yaml`):
```
modules:
  - id: media
    class: tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module:MediaModule
    enabled: true
    name: Media
    settings:
      # Per-user default (single-user mode example): <USER_DB_BASE_DIR>/1/<media-db-file>
      # For multi-user setups, run a module instance per user or pass user-specific db_path at runtime.
      db_path: <USER_DB_BASE_DIR>/1/<media-db-file>
    # Optional runtime controls
    # Limit concurrent operations per module instance
    max_concurrent: 16
    # Circuit breaker tuning
    circuit_breaker_threshold: 3
    circuit_breaker_timeout: 30
    circuit_breaker_backoff_factor: 2.0
    circuit_breaker_max_timeout: 180
```

`USER_DB_BASE_DIR` is defined in `tldw_Server_API.app.core.config` (defaults to `Databases/user_databases/` under the project root). Override via environment variable or `Config_Files/config.txt` as needed.

- Environment variable (comma-separated list):
```
export MCP_MODULES="example=tldw_Server_API.app.core.MCP_unified.modules.implementations.template_module:TemplateModule"
```

- Optional quick-start flag:
```
export MCP_ENABLE_MEDIA_MODULE=true
```

For `search_media` with `search_type="hybrid"`, the media module combines keyword and
vector ranks before applying `offset` and `limit`. Each source contributes
`1 / (60 + rank)` once per media ID, starting at rank 1. Ties follow keyword order
first, then vector order. Overlapping hits retain the keyword fields and the best
ranked chunk’s `semantic_score`, with `score_type="hybrid"`. Single-source hits
use `fts` or `semantic`.

The module setting `hybrid_fetch_ceiling` (default 200) bounds candidates per source.
When there are keyword hits, each page uses that same window so a later overlap
cannot reorder earlier pages. Without keyword hits, the vector query initially
fetches through the requested page and can expand to the ceiling for duplicate
chunks. The hybrid `total` counts distinct media IDs in the retrieved window.

Tool results include the serving module:
```
{"content": [...], "module": "Media", "tool": "search_media"}
```

See `Docs/MCP/Unified/Modules.md` for a complete guide.

## Tool Observability And Evaluation Metadata

MCP Unified attaches a shared, non-sensitive evaluation contract across the tool
surface so operators can compare tool prompt variants, profile grants, model
tool-use quality, and external-server behavior without scraping raw tool output.

Tool definitions include `metadata.eval` with:

- `tool_prompt_id`: stable identifier, defaulting to `mcp.<tool-name>.v1`
- `tool_prompt_version`: version of the built-in or operator-supplied tool prompt
- `task_families`: coarse evaluation category derived from explicit metadata or tool name
- `expected_result_kind`: expected structured result family
- `success_signals`: safe rubric hints such as `avoided_mutation`
- `prompt_variant`: `builtin`, `alias`, `external_federated`, or an operator variant

Execution responses include top-level `eval` metadata. Structured JSON tool
results that do not already provide their own `eval` block also receive an
embedded copy. These fields are intentionally limited to scalar values such as
tool name, prompt id/version, action family, result kind, optional profile id,
truncation/path-filter flags, reason code, and duration. They must not contain
raw arguments, raw file contents, diffs, secrets, absolute local paths, or user
email addresses. Profile IDs are accepted only as short safe labels using
letters, numbers, `_`, `.`, or `-`; unsafe values are omitted.

Module authors should use `create_tool_definition()` for new tools. It merges
safe explicit `metadata.eval` fields over inferred defaults and drops unknown or
non-string scalar fields.
Manual descriptors and federated external tools are normalized at catalog and
protocol boundaries so standalone gateway and hosted MCP callers see the same
contract.

## Git Read-Only Inspection Module

The optional native Git inspection module is enabled only when explicitly
configured by the operator:

```bash
export MCP_ENABLE_GIT_MODULE=true
```

When enabled, the module exposes these read-only tools:

- `git.status`
- `git.diff`
- `git.log`
- `git.blame`
- `git.branches`
- `git.conflicts.list`
- `git.conflicts.read`

The module is bound to the active workspace repository root. Callers cannot
supply an alternate repository path. The tools do not expose checkout, add,
commit, merge, rebase, stash, reset, clean, push, pull, arbitrary Git argv, or
host shell execution.

Git responses are intentionally privacy- and safety-bounded. Ignored files are
excluded from status output; author emails are omitted from log and blame
output; and external diff/textconv processing is disabled for diff reads.
Responses are bounded by tool limits and include non-sensitive evaluation
metadata through the shared MCP tool observability contract.

## 🧭 Phase-1 Virtual CLI Runtime

Phase-1 adds a governed virtual CLI foundation to MCP Unified.

- New module IDs: `filesystem`, `knowledge`, `run_command`
- New tool names: `fs.list`, `fs.read_text`, `fs.write_text`, `run`
- Typed MCP tools remain directly available; `run` is an additive orchestration surface.

`run` is not a raw host shell. It compiles command steps into policy-checked MCP tool calls (`prepare_tool_call` / `execute_prepared_tool_call`) so approvals, RBAC, path scope, validation, and idempotency all still apply.

`bash`, `shell`, `powershell`, and `pwsh` may also appear as compatibility aliases for `run`. They use the same `command` argument and the same governed runtime; they are not host shell execution surfaces. Unsupported raw-shell features such as redirection, command substitution, environment expansion, environment assignment prefixes, and background execution fail before any backend MCP tool call is prepared.

`shellName` / `shell_name` may be set to `bash`, `shell`, `powershell`, or `pwsh` to label the intended virtual shell dialect for a `run` invocation. The selector is validated, included in nested idempotency scope, and never enables raw host shell execution. The `bash`, `powershell`, and `pwsh` aliases are pinned to their matching `shellName` values; conflicting selectors fail before backend MCP calls are prepared.

PowerShell-facing invocations also fail closed on raw PowerShell syntax that the virtual CLI does not emulate, including the invocation operator (`&`) and unquoted script blocks (`{ ... }`). Use curated virtual CLI commands such as `ls`, `cat`, `rg`, and `sandbox` instead of shell scripts.

`run` and its shell-facing aliases also accept optional `timeoutSeconds` / `timeout_seconds` values. The timeout covers the governed command chain, including policy preflight and nested MCP tool execution, and returns exit code `124` when exceeded.

`cwd` / `workingDirectory` may be set to a workspace-relative directory for a single governed command chain. Relative file paths and search base paths are evaluated beneath that cwd, while absolute paths and final read/write decisions still flow through the backing MCP tools and profile policy. The cwd value rejects absolute paths, Windows drive roots, home-relative paths, and `..` traversal.

`retainOutputArtifacts` / `retain_output_artifacts` may be set to keep oversized output spill files after rendering. Retained outputs are shown with redacted `mcp-run-output://...` handles rather than absolute filesystem paths; by default, spill files are deleted after the preview is rendered.

`sandboxSessionId` / `sandbox_session_id` may be set when a command chain uses the governed `sandbox` command. Sandbox steps then call `sandbox.run` with that session id instead of the default base image, so session ownership and sandbox policy still remain enforced by the backing sandbox module.

`envFile` / `env_file` may be set when a command chain uses the governed `sandbox` command. The file must be UTF-8, workspace-relative, bounded in size, and remain inside the resolved workspace root after symlink resolution. Values are parsed as simple `.env` `KEY=value` entries without shell expansion and are forwarded only to `sandbox.run`; they are not injected into the host process environment or rendered back in command output.

Phase-1 command families:

- Pure transforms (no MCP backend call): `grep`, `head`, `tail`, `json`
- MCP-backed adapters:
  - `ls` -> `fs.list`
  - `cat` -> `fs.read_text`
  - `write` -> `fs.write_text`
  - `stat` -> `fs.stat`
  - `glob`, `find` -> `fs.glob`
  - `rg`, `grep-files` -> `fs.grep`
  - `knowledge` -> `knowledge.search`, `knowledge.get`
  - `media` -> `media.search`, `media.get`
  - `mcp` -> `mcp.modules.list`, `mcp.tools.list`
  - `sandbox` -> `sandbox.run`

Command aliases are policy-filtered by their backing MCP tools. For example, `rg` and `grep-files` are visible only when `fs.grep` is executable in the active profile. Plain `grep` remains a pure stdin filter for pipelines such as `cat app.log | grep ERROR`.

Default `run_command` runtime settings in module inventory:

- `spill_dir: ${MCP_RUN_COMMAND_SPILL_DIR:-.mcp/spills}`
- `spill_threshold_bytes: 65536`
- `preview_line_limit: 200`
- `preview_byte_limit: 51200`

Targeted validation commands for this phase:

```bash
source .venv/bin/activate && python -m pytest \
  tldw_Server_API/app/core/MCP_unified/tests/test_protocol_nested_tool_preparation.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_filesystem_module.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_command_runtime_parser.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_command_runtime_registry.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_command_runtime_execution.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_command_runtime_presentation.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_run_command_module.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_idempotency_and_category.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_protocol_allowed_tools.py \
  tldw_Server_API/tests/MCP/test_mcp_tools_execute_authz.py \
  tldw_Server_API/tests/MCP_unified/test_mcp_protocol_path_scope.py \
  -v
```

```bash
source .venv/bin/activate && python -m bandit -r tldw_Server_API/app/core/MCP_unified -f json -o /tmp/bandit_mcp_virtual_cli_phase1.json
```

## 🚢 Production Deployment

### Environment Variables (Required)
```bash
MCP_JWT_SECRET=<strong-random-secret>
MCP_API_KEY_SALT=<strong-random-secret>
```

### Environment Variables (Optional)
```bash
MCP_DATABASE_URL=postgresql+asyncpg://user:pass@localhost/mcp
RG_BACKEND=redis
REDIS_URL=redis://localhost:6379/0
MCP_RATE_LIMIT_ENABLED=true
MCP_RATE_LIMIT_RPM_INGESTION=30         # Optional per-category rate; default = RPM
MCP_RATE_LIMIT_BURST_INGESTION=5
MCP_RATE_LIMIT_RPM_READ=120
MCP_METRICS_ENABLED=true
MCP_LOG_LEVEL=INFO
MCP_WS_AUTH_REQUIRED=1                  # Require authenticated WS (prod hardening)
MCP_WS_ALLOWED_ORIGINS=https://your-ui.example.com  # Enforce WS Origin; comma-separated list
MCP_WS_ALLOW_QUERY_AUTH=0               # Disable ?token= / ?api_key= query auth (use headers/subprotocol)
```

## 🔐 Production Hardening

Recommended hardening steps for Internet-exposed deployments:

- Require WS auth and enforce allowed origins
  - Set `MCP_WS_AUTH_REQUIRED=1`
  - Set `MCP_WS_ALLOWED_ORIGINS=https://your-ui.example.com` (comma-separated if multiple)
  - Prefer header-based auth for WS: `Authorization: Bearer <token>` or `X-API-KEY`
  - Optional: Subprotocol auth: `Sec-WebSocket-Protocol: bearer,<token>`
- Disable query-string authentication for WS
  - `MCP_WS_ALLOW_QUERY_AUTH=0` (default). If a client passes `?token=` or `?api_key=`, the server ignores it and logs a warning.
- Rate limiting
  - For multi-node rate-limit consistency, use RG Redis backend: `RG_BACKEND=redis` and shared `REDIS_URL=redis://...`
  - Keep `MCP_RATE_LIMIT_ENABLED=1` to enforce MCP route-map policies.
- Restrict module autoloads
  - Only classes under `tldw_Server_API.app.core.MCP_unified.modules.implementations` are allowed when auto-loading.
- Write tools safety & validation (Security knobs)
  - `MCP_DISABLE_WRITE_TOOLS=0|1` - If set to `1`, the protocol blocks all write-capable tools (category `ingestion`/`management`).
  - `MCP_VALIDATE_INPUT_SCHEMA=0|1` - Validate tool `inputSchema` at the protocol layer (required fields, primitive types, unknown fields).
  - `MCP_IDEMPOTENCY_TTL_SECONDS` - TTL for protocol-level idempotency cache for write tools (default: 300s).
  - `MCP_IDEMPOTENCY_CACHE_SIZE` - Max entries for idempotency cache (LRU, default: 512).
  - Client hint: pass `idempotencyKey` in JSON-RPC `tools/call` params to dedupe writes.
  - Idempotency keys are bound to the first request argument fingerprint. Reusing a key with different arguments returns `INVALID_PARAMS` instead of replaying stale payloads.
- Demo auth (dev only)
  - `MCP_ENABLE_DEMO_AUTH` is for development/testing. If enabled in non-debug environments, the server logs a loud warning.
  - `MCP_DEMO_AUTH_SECRET` must be set to a strong value; the token endpoint also requires loopback/private clients and debug/test mode.
  - Demo renewal requires the same configured `MCP_DEMO_AUTH_SUBJECT` and `MCP_DEMO_AUTH_USER` used at sign-in. After changing either setting, sign in again. Rotation uses the current demo grants.
- Web fetch cache
  - With caching enabled, `web.fetch` checks current outbound policy for every URL in the redirect chain before returning cached content. Robots checks follow the request's `respect_robots` setting.

### Security Knobs (Quick Reference)

| Knob | Env/Config | Default | Purpose |
|---|---|---|---|
| WebSocket auth required | `MCP_WS_AUTH_REQUIRED` | `1` | Enforce `Authorization`/`X-API-KEY` headers for WS clients |
| WebSocket allowed origins | `MCP_WS_ALLOWED_ORIGINS` | *(empty)* | Comma-separated Origin allowlist to prevent UI spoofing |
| WebSocket query auth | `MCP_WS_ALLOW_QUERY_AUTH` | `0` | Reject `?token=`/`?api_key=` query parameters (set `1` only for legacy clients) |
| WebSocket idle timeout | `MCP_WS_IDLE_TIMEOUT_SECONDS` | `300` | Close idle WS sessions after N seconds |
| WebSocket session rate cap | `MCP_WS_SESSION_RATE_COUNT` / `MCP_WS_SESSION_RATE_WINDOW_SECONDS` | `120 / 60` | Sliding-window JSON-RPC rate limits per session |
| Disable write tools | `MCP_DISABLE_WRITE_TOOLS` | `0` | Hard block write-capable tools (ingestion/management categories) |
| Input schema validation | `MCP_VALIDATE_INPUT_SCHEMA` | `1` | Enforce required fields, primitive types, unknown-field rejection |
| Request size guard | `MCP_HTTP_MAX_BODY_BYTES` | `524288` | Reject oversized HTTP payloads (bytes) |
| IP allow/deny lists | `MCP_ALLOWED_IPS` / `MCP_BLOCKED_IPS` / `MCP_TRUSTED_PROXY_IPS` | *(empty)* | Defense-in-depth for client networks and the proxies whose X-Forwarded-For headers are trusted |
| Client certificates | `MCP_CLIENT_CERT_REQUIRED`, `MCP_CLIENT_CERT_HEADER`, `MCP_CLIENT_CERT_HEADER_VALUE` | `0`, `x-ssl-client-verify`, *(empty)* | Require mTLS headers from reverse proxy (e.g., NGINX, ALB) |
| Idempotency cache TTL | `MCP_IDEMPOTENCY_TTL_SECONDS` | `300` | Time window for write-tool dedupe |
| Idempotency cache size | `MCP_IDEMPOTENCY_CACHE_SIZE` | `512` | LRU size for idempotency cache entries |

### WebSocket Session Policy Knobs

Configure WS behavior to protect the server from idle and bursty sessions:

- `MCP_WS_IDLE_TIMEOUT_SECONDS` (default: 300) - If no activity for this many seconds, the server closes the WS with code 1001 (Idle timeout).
- `MCP_WS_SESSION_RATE_COUNT` (default: 120) - Max JSON-RPC requests allowed per session over the configured window.
- `MCP_WS_SESSION_RATE_WINDOW_SECONDS` (default: 60) - Sliding window in seconds used for per-session rate counting.

Notes
- When the session rate is exceeded, the server sends a JSON-RPC error (-32002) and closes the connection with code 1013 (session rate limit exceeded).
- The server emits Prometheus counters for WS session closures by reason (idle/session_rate): `mcp_ws_session_closures_total{reason="..."}`.

## 🔧 Rate Limits

MCP supports global and per-category (tool-driven) rate limits.

- Global limiter: configured via MCP_RATE_LIMIT_ENABLED, MCP_RATE_LIMIT_RPM, MCP_RATE_LIMIT_BURST.
- Distributed deployments: use shared RG Redis backend via `RG_BACKEND=redis` + `REDIS_URL`.
- Per-category limiters:
  - Categories: free-form labels; project recognizes at least ‘ingestion’ and ‘read’.
  - Category RPM/bursts via env:
    - MCP_RATE_LIMIT_RPM_INGESTION, MCP_RATE_LIMIT_BURST_INGESTION
    - MCP_RATE_LIMIT_RPM_READ (burst falls back to global burst)
  - Tool → category mapping:
    - JSON env (MCP_TOOL_CATEGORY_MAP)
    - YAML file (MCP_TOOL_CATEGORY_MAP_FILE)

Examples

- JSON env mapping:
```bash
export MCP_TOOL_CATEGORY_MAP='{"ingest_media":"ingestion","media.search":"read","mock_ingest":"ingestion"}'
```

- YAML mapping file (recommended):
```yaml
# tldw_Server_API/Config_Files/mcp_tool_categories.yaml
ingest_media: ingestion
update_media: ingestion
delete_media: ingestion

media.search: read
knowledge.search: read
notes.search: read
```
Use with:
```bash
export MCP_TOOL_CATEGORY_MAP_FILE=tldw_Server_API/Config_Files/mcp_tool_categories.yaml
```

Notes
- Config mapping takes precedence over the heuristic fallback (which classifies ingest_media/update_media/delete_media as ‘ingestion’).
- If Redis is enabled, per-category limiters also use Redis; otherwise in-memory token buckets are used.

See also: Ops tuning guide at Docs/Deployment/Operations/MCP_Rate_Limits_Tuning.md

### Docker Deployment

> **Experimental:** This MCP-specific Dockerfile is not the supported standalone gateway. Unified MCP is embedded in TLDW Server today; use the repository-level TLDW Server Docker or local server launch path for supported MCP usage.

Build from the repository root and run the [isolated image check](docker/README.md).

```bash
docker build -f tldw_Server_API/app/core/MCP_unified/docker/Dockerfile -t mcp-unified .
bash tldw_Server_API/app/core/MCP_unified/docker/smoke.sh mcp-unified
```

## 📈 Monitoring

### Prometheus Metrics
Scrape MCP metrics at `GET /api/v1/mcp/metrics/prometheus` (text exposition format):
- Request rates and latencies (per MCP method)
- Module operation metrics (per module)
- Connection statistics (WebSocket)
- Rate limit hits
- Cache hit/miss rates
- System resource usage
 - Validation metrics:
   - `mcp_tool_invalid_params_total{module,tool}` - schema/validator failures
   - `mcp_tool_validator_missing_total{module,tool}` - write tools missing custom validators
 - Idempotency metrics:
   - `mcp_idempotency_hits_total{module,tool}` - protocol-level idempotency cache hits
   - `mcp_idempotency_misses_total{module,tool}` - protocol-level idempotency cache misses

Security: The Prometheus endpoint is gated by `RequirePermission(SYSTEM_LOGS)` on `AuthPrincipal` (admin-style principals also pass). Unauthenticated scraping is not supported; use credentials or an auth proxy for Prometheus.

### Health Checks
- `/api/v1/mcp/health` - Load-balancer liveness. The built-in server returns 503 before initialization and 200 once initialized. Polling does not trigger module checks. Use `/api/v1/mcp/status` for a refreshed summary.
- `/api/v1/mcp/modules/health` - Module-specific health

## ⚙️ Module Runtime Controls

Tune module behavior and resilience without changing code.

- Concurrency guard (per module)
  - `ModuleConfig.max_concurrent` - Maximum concurrent operations per module (default: 20). Set to 0 to disable the guard.
- Circuit breaker backoff (per module)
  - `ModuleConfig.circuit_breaker_threshold` - Failures before opening (default: 5)
  - `ModuleConfig.circuit_breaker_timeout` - Initial open window in seconds (default: 60)
  - `ModuleConfig.circuit_breaker_backoff_factor` - Multiplier applied when re-opening after half-open failure (default: 2.0)
  - `ModuleConfig.circuit_breaker_max_timeout` - Cap for backoff window (default: 300)

How it works
- When the breaker opens and the timeout elapses, the next call enters half-open state (one probe).
- If the probe succeeds, the breaker heals and the timeout resets to baseline.
- If the probe fails, the breaker re-opens with an exponentially increased timeout (capped).

## 🛡️ Security Checklist

- ✅ No hardcoded secrets
- ✅ JWT authentication with rotation
- ✅ RBAC with fine-grained permissions
- ✅ Rate limiting protection
- ✅ Input validation and sanitization
- ✅ SQL injection prevention
- ✅ XSS protection
- ✅ CORS configuration
- ✅ Audit logging
- ✅ Secure password hashing (bcrypt)

## 📚 Documentation

- Developer Guide: `Docs/MCP/Unified/Developer_Guide.md`
- System Admin Guide: `Docs/MCP/Unified/System_Admin_Guide.md`
- User Guide: `Docs/MCP/Unified/User_Guide.md`
- Module Authoring: `Docs/MCP/Unified/Modules.md`
- Documentation Ingestion Playbook: `Docs/MCP/Unified/Documentation_Ingestion_Playbook.md`
- Context search design (FTS-first): `Docs/User_Guides/WebUI_Extension/context_mcp_search.md`
- API documentation available at `/docs` when server is running

## 🤝 Contributing

1. Follow existing patterns and conventions
2. Add tests for new features
3. Update documentation
4. Ensure all tests pass
5. No hardcoded secrets or credentials

## 📄 License

Part of tldw_server project - see main LICENSE file.
### Authorization (RBAC)

MCP Unified now uses the project's AuthNZ RBAC (roles, permissions, overrides). Tool execution uses fine-grained permissions:

- Per-tool permission: `tools.execute:<tool_name>`
- Wildcard permission: `tools.execute:*`

Admin endpoints for managing tool permissions:

- List: `GET /api/v1/admin/permissions/tools`
- Create: `POST /api/v1/admin/permissions/tools` with `{ "tool_name": "*" | "<name>", "description": "..." }`
- Delete: `DELETE /api/v1/admin/permissions/tools/{perm_name}`

Grant/revoke tool permissions to roles:

- Grant: `POST /api/v1/admin/roles/{role_id}/permissions/tools` with `{ "tool_name": "*" | "<name>" }`
- Revoke: `DELETE /api/v1/admin/roles/{role_id}/permissions/tools/{tool_name}`

Example: seed wildcard and grant to a role

```bash
# Create wildcard permission (if not present)
curl -X POST http://127.0.0.1:8000/api/v1/admin/permissions/tools \
  -H "Authorization: Bearer <ADMIN_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"tool_name":"*","description":"Allow executing all tools"}'

# Grant wildcard to role (replace 1 with your role id)
curl -X POST http://127.0.0.1:8000/api/v1/admin/roles/1/permissions/tools \
  -H "Authorization: Bearer <ADMIN_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"tool_name":"*"}'
```
