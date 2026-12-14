# Why am I getting 429s (or 402s)?

`tldw_server` has several independent layers that can reject a request for "too many" or "not enough budget." They don't share a switch, so the fix depends on which one fired. Match the response body (or message) you got against the table below, then tune the knob in that row.

See also: [ADR-056](../ADR/056-resource-governor-safety-net.md) for why the Resource Governor (RG) ingress layer is a generous per-entity safety net by default, and [Env_Vars.md](Env_Vars.md#resource-governor-unified-rate-limiting) for the full RG env var reference.

| Response | Layer | Where it lives | How to tune |
|---|---|---|---|
| `{"error":"rate_limited","policy_id":"...","retry_after":N}`, HTTP 429 | RG ingress (`RGSimpleMiddleware`) | `Resource_Governance/middleware_simple.py` | Edit the named policy's `requests` block in `tldw_Server_API/Config_Files/resource_governor_policies.yaml` (hot-reloads within `RG_POLICY_RELOAD_INTERVAL_SEC`, default 10s), or set `RG_ENABLED=false` to disable RG ingress (and every other RG-governed path except the auth brute-force floor below). |
| `{"error":"rate_limited",...}`, HTTP 429 for many users at once, while Redis is unreachable or soon after it returns | RG's Redis backend under `RG_REDIS_FAIL_MODE=fail_closed` | `Resource_Governance/governor_redis.py` | `fail_closed` refuses while RG cannot reach Redis, and for up to about 15 s after Redis returns: once a command and a PING both fail, RG stops calling Redis for `RG_REDIS_UNREACHABLE_COOLDOWN_SEC` (default 10 s), and a PING that was waiting on its 5 s timeout when Redis returned starts that cooldown, so the fail mode can last about 15 s after recovery. A user refused then keeps a `Retry-After` of up to 60 s, so the 429s can last about 75 s after recovery. Check Redis first. To admit meanwhile, use `fallback_memory` (the default: each worker counts on its own) or `fail_open`. A lower `RG_REDIS_UNREACHABLE_COOLDOWN_SEC` shortens the lag after recovery; `0` turns the cooldown off, at up to 5 s per Redis call while Redis does not answer (ADR-081). |
| `Rate limit exceeded (ResourceGovernor policy=chat.default); retry_after=Ns`, HTTP 429 | Chat token bucket (`_maybe_enforce_with_rg_chat` / the `/chat/completions` RG reserve) | `Chat/rate_limiter.py`, `Chat/completion_admission.py` (the `/chat/completions` RG reserve) | Edit `chat.default`'s `tokens` block (`per_min`, `burst`) in `resource_governor_policies.yaml`. |
| `Rate limit exceeded for resource: <resource>`, HTTP 429 | RBAC resource-aware limiter (`enforce_rbac_rate_limit`) | `api/v1/API_Deps/auth_deps.py` | Edit the resource's `rate_limit_class` (`requests_per_min`, `burst`) under `rate_limit_classes` in `tldw_Server_API/Config_Files/privilege_catalog.yaml`, or the per-user/per-role override in the `rbac_user_rate_limits` / `rbac_role_rate_limits` tables. |
| `Rate limit exceeded for endpoint: <path>` (general) or `Auth rate limit exceeded for endpoint: <path>` (auth routes), HTTP 429 | `auth_deps.py` ingress fallback (`check_rate_limit` / `check_auth_rate_limit`) | `api/v1/API_Deps/auth_deps.py` | General (`check_rate_limit`): `AUTH_DEPS_FALLBACK_RATE_LIMIT` (default 120/min), or `RG_ENABLED=false` — this one honors the RG switch and turns off with it. Auth (`check_auth_rate_limit`): `AUTH_DEPS_AUTH_FALLBACK_RATE_LIMIT` (default 30/min) — this is a brute-force floor for auth endpoints and stays on even with RG disabled. Either fallback only runs when RG ingress did **not** already resolve a policy for the request (`request.state.rg_policy_id` unset) — a route outside `/api/`, or any route while RG is disabled. Both are skipped only for a request that already resolved an authenticated single-user principal, or in test mode — **not** simply because `AUTH_MODE=single_user`: an anonymous single-user-mode request to `/auth/login`, `/auth/register`, or `/auth/single-user/session` is still floored. |
| `Too many failed login attempts...`, HTTP 429 (`Please try again later.` before a user/IP pair is identified, or `Account temporarily locked.` once it is) | AuthNZ login lockout (`LockoutTracker`, brute-force protection, independent of RG) | `AuthNZ/lockout_tracker.py`, `endpoints/auth.py` (`/auth/login`) | `MAX_LOGIN_ATTEMPTS` (default 5) and `LOCKOUT_DURATION_MINUTES` (default 15, matches the 900s `Retry-After`) in AuthNZ settings. Always enforced — there is no RG-style off switch. |
| `{"error":"limit_exceeded","category":...,"message":...}`, HTTP 402 (soft block) or 429 (hard block) | Billing plan limits (multi-user) | `api/v1/API_Deps/billing_deps.py` | Usage quotas are off by default (`USAGE_QUOTAS_ENABLED`, see `Env_Vars.md`). Billing checks also need a wired billing repository (hosted product only); otherwise raise the org's plan limits. |
| `{"error":"budget_exceeded","message":"Virtual key budget exceeded",...}`, HTTP 402 | Virtual-key LLM budget guard | `Usage/llm_budget_guard.py`, `Usage/llm_budget_middleware.py` | `LLM_BUDGET_ENFORCE` (default `true`) turns virtual-key budget enforcement off; otherwise raise the key's `llm_budget_day_tokens` / `llm_budget_day_usd` / `llm_budget_month_tokens` / `llm_budget_month_usd` limits. |
| `Daily ingestion size budget exceeded.`, HTTP 429 | Media daily ingestion-size quota | `Ingestion_Media_Processing/persistence.py` (`_enforce_and_record_media_bytes`) | Raise or remove the user's `limits.media_ingest_mb_per_day`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `{"status":"quota_exceeded","message":"Transcription quota exceeded (daily minutes)",...}`, HTTP 402 | Audio minutes quota | `Usage/audio_quota.py`, `api/v1/endpoints/audio/audio_transcriptions.py` | Raise or remove the user's `limits.audio_daily_minutes` / `limits.transcription_minutes_per_month`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `{"error":"limit_exceeded","category":"rag_queries_day",...}`, HTTP 402 | RAG daily query quota | `Usage/quota_checks.py`, `api/v1/API_Deps/usage_quota_deps.py` | Raise or remove the user's `limits.rag_queries_per_day`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `{"error":"limit_exceeded","category":"llm_tokens_month" or "llm_cost_day" or "llm_cost_month",...}`, HTTP 402 | Monthly LLM token quota, or daily or monthly LLM spend quota | `core/Usage/quota_checks.py`, raised before any LLM call: at the request boundary for the entry points listed in `Usage_Quotas.md`, and at the call (`core/Usage/llm_quota_gate.py`) for jobs, workflows, WebSockets and every other endpoint | Raise or remove the user's `limits.llm_tokens_per_month`, `limits.llm_cost_per_day_usd` or `limits.llm_cost_per_month_usd`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Daily quota exceeded`, HTTP 429 | Workflows daily runs quota | `api/v1/endpoints/workflows.py` (`_enforce_workflows_daily_cap`) | Raise or remove the user's `limits.workflows_runs_per_day`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Storage quota exceeded. Current: …MB, New: …MB, Quota: …MB, Available: …MB`, HTTP 413 | Per-user storage quota | `services/storage_quota_service.py` (`StorageQuotaService.check_quota`), called from `Ingestion_Media_Processing/persistence.py` | Raise or remove the user's (or their team/org's) `limits.storage_quota_mb`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `{"error":"storage_quota_exceeded","message":...,"used_mb":...,"quota_mb":...}`, HTTP 413 | Team/org shared storage pool (`guard_storage_quota`, multi-user only) | `api/v1/API_Deps/storage_quota_guard.py` | Raise the pool with `PUT /api/v1/storage/admin/quotas/team/{id}` or `.../org/{id}`, or set `STORAGE_QUOTA_ENFORCEMENT=0`. This is a shared pool, separate from each member's `limits.storage_quota_mb`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Daily export limit (N) reached. Try again tomorrow.` / `Daily import limit (N) reached. Try again tomorrow.` or `Maximum concurrent jobs (N) reached...`, HTTP 429 | Chatbooks daily/concurrency quota | `Chatbooks/chatbook_service.py` (`_check_chatbook_job_admission`) | Raise or remove the user's `limits.chatbooks_exports_per_day` / `limits.chatbooks_imports_per_day` / `limits.chatbooks_concurrent_jobs`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Media ingestion concurrency limit reached.`, HTTP 429 | Per-user concurrent media ingests | `Ingestion_Media_Processing/persistence.py` (`add_media_orchestrate`), `Usage/concurrency_quota.py` | Raise or remove the user's `limits.media_concurrent_jobs`, or wait for one of their ingests to finish. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Concurrent transcription limit reached (N)`, HTTP 429 | Per-user concurrent direct transcriptions | `api/v1/endpoints/audio/audio_transcriptions.py` (`create_transcription`) | Raise or remove the user's `limits.audio_concurrent_transcriptions`. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Concurrent streams limit reached (N)` in a WebSocket error frame, then a close; a realtime speech socket closing with 4003 before it is accepted; HTTP 429 on `POST /audio/chat` | Per-user concurrent audio streams | `Usage/audio_quota.py` (`can_start_stream`) | Raise or remove the user's `limits.audio_concurrent_streams`, or close another of the user's streams. Only applies when `USAGE_QUOTAS_ENABLED` is on. |
| `Provider rate limit exceeded.` (surfaced as a `ChatRateLimitError` / provider error) | The upstream LLM or TTS provider itself | `LLM_Calls/error_utils.py` (`privacy_safe_chat_error`) | Not a local knob — this is the provider's own rate limit. Check the provider's dashboard/plan, or switch providers/models. |

**Usage quotas versus rate limits.** A 402, a 413 storage quota refusal (per-user or shared pool), or a "daily quota" 429 comes from a usage quota, not from the Resource Governor's rate limits. Usage quotas are off unless `USAGE_QUOTAS_ENABLED` is on; see the Usage Quotas section of `Env_Vars.md`.

## Reading the admin throttle summary

`GET /api/v1/admin/rate-limits/summary?hours=1` reports Resource Governor denials
observed by the serving worker in the previous hour. The lookback accepts 1–168
hours and defaults to 24. The report counts each denied category once. It excludes
unrelated rate limiters, including the separate cumulative MCP counters.
With `RG_METRICS_ENTITY_LABEL=1`, the optional hashed entity breakdown ranks
the top 20 entities without adding those observations to the total.

Check `metrics_status` before interpreting a zero. A `complete` response covers
the requested window on this worker. A `partial` response names counters with
incomplete coverage in `incomplete_metrics`. This can happen after startup,
a reset, a ring buffer eviction or a series limit. Each counter retains its own
history. Policy `utilization_pct` is the percentage of retained decisions marked
denied, so it can differ from the ratio of the separately retained counters.
A policy with no retained decisions shows zero for this field. If the denial
counter is missing or the registry fails, `unavailable` means that the empty
lists and zero total are placeholders.

## If you use the DB policy store

With `RG_POLICY_STORE=db`, policies come from the AuthNZ DB store (the `rg_policies` table) and the YAML supplies only `route_map`. Editing a policy's limits in `resource_governor_policies.yaml` then changes nothing until you either edit the stored policy or re-seed the store from the YAML with `python -m tldw_Server_API.app.core.Resource_Governance.seed_db_from_yaml --all` (without `--all` it seeds only the policies `route_map` references). Wherever the table above says "edit the policy in the YAML", DB-store users should edit or re-seed the store instead.

## Memory-backend buckets are per worker process

The `memory` RG backend (`RG_BACKEND=memory`, the default) keeps rate-limit buckets in each uvicorn worker's own process memory — a bucket is not shared across workers. Worker count is set by `UVICORN_WORKERS` (read directly by `tldw_Server_API/scripts/run_server_guarded_mcp.py`, and passed through by `Dockerfiles/Dockerfile.prod` and the `Dockerfiles/docker-compose.*.yml` files, which default to 2–4 workers depending on the compose profile). With N workers, a policy's effective limit for one caller is roughly N times its configured `rpm`, spread unevenly across whichever worker(s) handle that caller's requests.

The per-user concurrency quotas (`limits.media_concurrent_jobs`, `limits.audio_concurrent_streams`, `limits.audio_concurrent_transcriptions`) follow the same rule: with N workers on the memory backend, a user can run up to N times the limit.

If you need an exact, worker-independent limit, set `RG_BACKEND=redis` (with `REDIS_URL` pointing at a shared Redis) so every worker enforces against the same counters.

## Redis ignores `burst` on the requests category

The memory backend's requests capacity is `rpm * burst`, so the safety-net `default` policy (`rpm: 600, burst: 2.0`) admits up to 1,200 requests/minute per worker. From 1 rpm up, the Redis backend enforces `max(1, ceil(rpm))` per rolling minute and does not apply `burst` to requests, so the same policy admits only 600/minute on Redis — moving from memory to Redis roughly halves headroom on any policy that relies on `burst` for its slack.

A fractional `rpm` (below 1) is the exception: Redis then holds `floor(rpm * burst)` requests (the whole requests the memory bucket admits up front) per rolling `60 * floor(rpm * burst) / rpm` seconds (`policy_eval.requests_window`, with `burst` first raised by `policy_eval.effective_policy` so `rpm * burst >= 1`). That gives the same immediate burst and the same long-run average as the memory bucket: `authnz.magic_link.email` (`rpm: 0.3, burst: 10`) admits 3 at once and 3 per 10 minutes on both backends. Within the window the two differ: the memory bucket refills one request every `60 / rpm` seconds (200 s here), while Redis frees a slot only when the oldest request leaves the 600 s window, so `Retry-After` can be longer on Redis. `X-RateLimit-Limit` reports this same `requests_window` limit on both backends (3 here), never 0.

## Still stuck?

- `GET /api/v1/resource-governor/policy?include=ids` (admin) lists the loaded RG policy IDs.
- `GET /api/v1/resource-governor/diag/capabilities` (admin) reports the active RG backend.
- The RG ingress response always includes the `policy_id` that denied the request — match it against `tldw_Server_API/Config_Files/resource_governor_policies.yaml` (or the DB-backed `rg_policies` table when `RG_POLICY_STORE=db`).
