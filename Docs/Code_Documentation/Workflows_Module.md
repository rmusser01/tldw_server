Workflows Module

Overview
- Provides definition CRUD (minimal), run submission (saved/adhoc), events, artifacts, and basic control (pause/resume/cancel/retry).
- Background engine executes simple step types (prompt, rag_search, webhook, delay, log).

Route-Level Permissions
- workflows.runs.read: required for read endpoints (list runs, get run, events, artifacts, definition).
- workflows.runs.control: required for control endpoints (pause/resume/cancel/retry, approve/reject).
- In single-user mode, permissions are allowed by default. In multi-user mode, configure roles/permissions via AuthNZ RBAC.

Key Endpoints
- GET /api/v1/workflows/step-types
  - Lists available step types with minimal JSONSchema, example config, and min engine version.
  - Example:
    curl -H "X-API-KEY: $API_KEY" http://127.0.0.1:8000/api/v1/workflows/step-types

- GET /api/v1/workflows/runs/{run_id}/events?limit=&since=&types=
  - Paged events stream for a run. Use since (event_seq) for incremental polling.
    New events follow the latest stored sequence for that run, including after an import or upgrade with missing counters.
  - Example:
    curl -H "X-API-KEY: $API_KEY" "http://127.0.0.1:8000/api/v1/workflows/runs/$RUN_ID/events?limit=200"

- POST /api/v1/workflows/runs/{run_id}/{action}
  - action: pause|resume|cancel|retry
  - Requires workflows.runs.control

Watchlist audio status lookups
- Status checks first use the scoped idempotency key. For older runs, Workflows indexes the Watchlist run ID and optional audio request ID in run metadata, definition metadata and inputs, in that order. The indexes include Watchlist audio runs and older rows without a source. Other sources are excluded even when their IDs match. A pending request never falls back to another request.
- Before upgrading a PostgreSQL serving role, open the Workflows database with its migration owner to install the JSON reader and the two indexes, `idx_runs_audio_history_scoped` and `idx_runs_audio_request_scoped`. These are derived indexes over existing data. SQLite creates them when the database opens. Allow time for the first index build on large histories.

DLQ Retry Worker (Webhooks)
- Purpose: retry webhook deliveries that failed during engine processing.
- Table: workflow_webhook_dlq (id, tenant_id, run_id, url, body_json, attempts, next_attempt_at, lease_token, last_error, created_at)
- Service: enabled via WORKFLOWS_WEBHOOK_DLQ_ENABLED=true
- Backoff: exponential with jitter
  - WORKFLOWS_WEBHOOK_DLQ_BASE_SEC (default 30)
  - WORKFLOWS_WEBHOOK_DLQ_MAX_BACKOFF_SEC (default 3600)
  - WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS (default 8)
  - WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC (default 15)
  - WORKFLOWS_WEBHOOK_DLQ_BATCH (default 25)
  - WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC (default 10)

Each worker claims one due delivery immediately before sending it. The claim commits its attempt count and sets `next_attempt_at` to the lease deadline, 30 seconds or twice the HTTP timeout, whichever is longer. A receiver may see a duplicate if it accepted the POST and the worker stopped before recording success. Handle repeated notifications idempotently. Failed attempts back off. Exhausted rows stay visible for an operator to replay.

The admin replay endpoint returns HTTP 409 when another delivery holds the row or the replay loses its lease. A replay can still send a scheduled or exhausted row immediately. During an upgrade, stop older delivery workers and initialize the Workflow schema as its owner before starting workers or restricted PostgreSQL serving roles on schema version 10.

Tenant Allow/Deny Lists
- Global defaults:
  - WORKFLOWS_WEBHOOK_ALLOWLIST: comma-separated hostnames (supports wildcard like *.example.com)
  - WORKFLOWS_WEBHOOK_DENYLIST: comma-separated hostnames
- Tenant overrides:
  - WORKFLOWS_WEBHOOK_ALLOWLIST_<TENANT>, WORKFLOWS_WEBHOOK_DENYLIST_<TENANT>
  - Example: WORKFLOWS_WEBHOOK_ALLOWLIST_TEAM1=hooks.example.com,*.trusted.org

Operational Tips
- Permissions: grant workflows.runs.read to users who need visibility into runs beyond ownership; workflows.runs.control for operators.
- Events polling: clients should poll with since=last_seq and a reasonable limit (e.g., 200-500).
- Webhooks: set allowlist/denylist and keep DLQ enabled to ensure reliable delivery; monitor attempts and errors via DB queries.

Research checkpoint waits

A `deep_research_wait` step pauses while its research checkpoint needs review. Approval records a pending continuation for matching workflow runs owned by the approving user in the active tenant. The recurring Workflows scheduler also checks up to 50 waiting or pending links when it acquires leadership and on each rescan. It verifies the checkpoint, its session and the session owner against Research before recovering a missed notification. The scan advances through older unresolved waits across successive intervals.

The continuation stays queued until the workflow engine records its first attempt. Cancellation or a new wait generation invalidates the old reservation. Automatic recovery uses the existing `WORKFLOWS_SCHEDULER_ENABLED` setting (enabled by default) and `WORKFLOWS_SCHEDULER_RESCAN_SEC` interval (30 seconds by default).

Character Chat Adapter (`character_chat`)

- `start` creates a conversation for the run owner and records `workflow` as its source. The owner can reopen it through `GET /api/v1/chats/{chat_id}` and read its messages at `GET /api/v1/chats/{chat_id}/messages`.
- `load` and `message` accept the run owner's global chats, including previously created chats with a matching owner. The adapter checks the owner and scope before reading the character or history and again before saving a generated reply. `message` passes the history, user text and configured generation settings to the selected provider. An explicit temperature of zero is supported.
- A successful message step returns the response and conversation ID after saving the user message and its linked character reply together. Provider or write failures leave the turn available for retry.

ACP Stage Adapter (`acp_stage`)
- Purpose: execute a named ACP-backed stage (`req`, `plan`, `impl`, `test`, etc.) inside workflow runs, using ACP session lifecycle through the existing runner client.
- Scope: current templates and defaults are domain-only. Sandbox/workspace instance orchestration is a planned follow-on integration with ACP + sandbox modules.

Config Contract (selected fields)
- `stage` (required): logical stage name.
- `prompt_template` or `prompt` (required by schema `anyOf`): ACP prompt payload.
- Session fields: `session_id`, `session_context_key` (default `acp_session_id`), `create_session` (default `true`), `cwd`, `agent_type`.
- Workspace/persona fields: `workspace_id`, `workspace_group_id`, `persona_id`, `scope_snapshot_id`.
- Runtime controls: `timeout_seconds`, `review_counter_key`, `max_review_loops`, `fail_on_error`.

Normalized Output Contract
- Stable keys returned by `acp_stage`:
  - `status`: `ok`, `blocked`, or `error`
  - `stage`
  - `session_id`
  - `workspace_id`
  - `workspace_group_id`
  - `response`
  - `usage`
  - `governance`
- Optional `text` is populated when content extraction succeeds from ACP response payloads.

Error/Block Semantics
- Governance denial: `status=blocked`, `error_type=acp_governance_blocked`
- Session setup failure: `status=error`, `error_type=acp_session_error`
- Prompt payload/dispatch failure: `status=error`, `error_type=acp_prompt_error`
- Timeout: `status=error`, `error_type=acp_timeout`
- Review loop guard hit: `status=blocked`, `error_type=review_loop_exceeded`
- If `fail_on_error=true`, blocked/error outcomes raise `AdapterError` to hard-fail the workflow step.

Bundled ACP Pipeline Templates
- `pipeline_l1_acp`: `req -> impl -> done`
- `pipeline_l2_acp`: `req -> plan -> impl -> impl_review -> done`
- `pipeline_l3_acp`: `req -> plan -> plan_review -> impl -> impl_review -> test -> done`
- All templates are tagged with `acp`, `pipeline`, and `domain`; L2/L3 include `wait_for_approval` checkpoints for human review.
