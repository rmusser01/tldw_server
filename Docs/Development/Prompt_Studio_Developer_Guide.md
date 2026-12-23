# Prompt Studio Developer Guide

This guide is for maintainers and contributors working on the Prompt Studio module. It covers architecture, data flow, database models, job orchestration, and development standards.

## Module Overview

Prompt Studio provides a structured lifecycle for prompts:
- Projects: workspace container for prompts + test corpora
- Prompts: versioned prompt definitions (system + user + examples + module configs)
- Test Cases: input/output corpus for evaluations and optimizations
- Evaluations: run a prompt against test cases, capture metrics
- Optimizations: iterate to improve prompts using strategies
- Realtime: WebSocket/SSE updates for jobs and status

Code roots:
- Endpoints: `tldw_Server_API/app/api/v1/endpoints/prompt_studio_*.py`
- Schemas: `tldw_Server_API/app/api/v1/schemas/prompt_studio_*.py`
- Core: `tldw_Server_API/app/core/Prompt_Management/prompt_studio/*`
- DB: `tldw_Server_API/app/core/DB_Management/PromptStudioDatabase.py`

## Data Model (SQLite by default)

Core tables (simplified; see migrations/DDL in `PromptStudioDatabase`):
- `prompt_studio_projects`
- `prompt_studio_prompts` (immutable versions; `parent_version_id` for lineage)
- `prompt_studio_test_cases`
- `prompt_studio_evaluations`, `prompt_studio_test_runs`
- `prompt_studio_optimizations`
- `prompt_studio_job_queue`

Common columns: `id`, `uuid`, timestamps, soft-delete flags, `client_id` for audit trail.

SQLite full-text search indexes active projects, prompts, and test cases. The first open of a legacy database with FTS enabled rebuilds all three indexes from the stored records in one write transaction. Allow time for this on large stores. Setting `SKIP_PROMPT_STUDIO_FTS=true` defers installation or repair until a subsequent open with FTS enabled.

### Project ownership and device attribution

Lease the database through `managed_prompt_studio_db` using the authenticated user and request client label. The cache distinguishes owners even when they share a PostgreSQL path and use the same label. The PostgreSQL session sets `app.current_user_id` from the owner before queries. A failed setup stops the operation, and the pool resets the session before reuse.

The shared PostgreSQL `sync_log.client_id` identifies the tenant for row-level security. Studio entity rows record the writing device in `client_id`. New versions and reverts use the current device unless the caller supplies an explicit audit label.

The simple execution route checks access to the stored prompt’s project before resolving credentials. The executor verifies that the live row still belongs to that project before rendering. A missing, deleted or moved prompt returns HTTP 404 without a provider call.

### DDL Snippets

Prompts table (versioned):

```
CREATE TABLE prompt_studio_prompts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  uuid TEXT UNIQUE NOT NULL,
  project_id INTEGER NOT NULL,
  signature_id INTEGER,
  version_number INTEGER NOT NULL DEFAULT 1,
  name TEXT NOT NULL,
  system_prompt TEXT,
  user_prompt TEXT,
  few_shot_examples JSON,
  modules_config JSON,
  parent_version_id INTEGER,
  change_description TEXT,
  client_id TEXT NOT NULL,
  deleted INTEGER DEFAULT 0,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Optimizations table (config JSON):

```
CREATE TABLE prompt_studio_optimizations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  uuid TEXT UNIQUE NOT NULL,
  project_id INTEGER NOT NULL,
  name TEXT,
  initial_prompt_id INTEGER,
  optimized_prompt_id INTEGER,
  optimizer_type TEXT NOT NULL,
  optimization_config JSON,
  initial_metrics JSON,
  final_metrics JSON,
  improvement_percentage REAL,
  iterations_completed INTEGER,
  max_iterations INTEGER,
  status TEXT DEFAULT 'pending',
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## Main Flows

- Create/Update Prompt: New versions are appended to `prompt_studio_prompts`. Revert creates another version.
- Evaluations: Create record, optionally run background job; record metrics and test runs.
- Optimizations: Create record, enqueue job; workers iterate versions/parameters; persist progress + metrics.
- Realtime: Job events broadcast via event broadcaster; clients subscribe to project/job channels.

### Improving a stored prompt

`PromptImprover(db).improve_prompt(prompt_id, strategies, model_name)` reads a version and releases its database resources before calling the provider. Pass the latest version ID. If another editor publishes a version during improvement, the call raises `ConflictError`. Reopen the latest version before retrying.

For a legacy prompt, only populated system and user fields go to the provider. For structured prompts, improvement edits the text of enabled blocks used by the configured system and user projections. Single-text recipes use their configured target role. Block identities, variable declarations, examples, module settings and assembly options carry into the child. A template must retain its variable names. Provider failures and empty replies leave the source and its history intact. A successful call returns the child ID, its stored projections and the changes in text length.

## Job Orchestration

Core Jobs dispatches queued work in the `prompt_studio` domain. The ordinary REST evaluation path can also execute through `EvaluationManager` in a FastAPI background task.

The evaluation worker validates the saved case and model lists before calling `TestRunner.run_single_test` for each pair. It stores the run IDs in execution order. A provider error fails the evaluation and preserves the IDs of earlier successful runs. Replaying a completed or cancelled evaluation leaves the record untouched.

Iterative optimization measures both refinement and test calls. For iterative jobs and queued evaluations, a missing provider token count or USD cost leaves that total null. A reported zero stays zero. The worker never fills gaps in historical results.

## Security & Rate Limiting

- Access control: `require_project_access` for reads, `require_project_write_access` for writes.
- Rate limits: Applied to generation and optimization endpoints; see `prompt_studio_deps.check_rate_limit`.
- Validation: `SecurityConfig` enforces limits (max prompt length, test cases, concurrency).

## Testing Strategy

- Unit: Schemas and core managers (evaluation, optimization, IO)
- Integration: Endpoint tests using TestClient; prefer in-memory SQLite for speed
- Property-based: For generators and optimizers where appropriate
- Determinism: Avoid external LLM calls in tests; mock or simulate metrics

## Local Test Workflow

Quick run (SQLite + Postgres when available):

```
make prompt-studio-test
```

SQLite-only:

```
make prompt-studio-test-sqlite
```

Postgres-backed runs (required, fails if Postgres is unavailable):

```
POSTGRES_TEST_DSN=postgresql://tldw_user:TestPassword123!@127.0.0.1:5432/tldw_users \
make prompt-studio-test-postgres
```

Postgres helpers:
- The test fixtures auto-start a local Docker Postgres if reachable and Docker is available.
- Set `TLDW_TEST_NO_DOCKER=1` to disable Docker auto-start.
- Set `TLDW_TEST_POSTGRES_REQUIRED=1` to fail instead of skipping when Postgres is unavailable.

Docker (local Postgres service):

```
docker compose -f Dockerfiles/docker-compose.postgres.yml up -d
docker compose -f Dockerfiles/docker-compose.postgres.yml ps
```

## Development Standards
## Development Standards

- Versioning: Prompts are immutable; every update creates a new row. Do not mutate older versions.
- Idempotency: Bulk/import/export should be resilient; guard unique constraints.
- Error handling: Bubble to HTTP with context; avoid leaking stack traces in responses.
- Observability: Log meaningful events (`loguru`), add counters/timers if possible.
- OpenAPI: Add `openapi_extra` examples for new endpoints; keep tag = `Prompt Studio`.
- Docs: Update `Docs/API-related/Prompt_Studio_API.md` for new features.

## Common Tasks

- Add a new endpoint
  1) Add route + request/response schemas
  2) Enforce access dependencies (`require_project_access/_write_access`)
  3) Add validation (lengths, limits via `SecurityConfig`)
  4) Add OpenAPI examples via `openapi_extra`
  5) Update docs and tests

- Add a new optimization strategy
  1) Implement in `optimization_engine` with a clear interface
  2) Whitelist in `GET /optimizations/strategies`
  3) Add tests (unit + integration)
  4) Document parameters in this guide and API docs

## Pitfalls & Notes

- Background tasks: When using TestClient, prefer FastAPI BackgroundTasks (Starlette will await).
- DB locks: Use retries on `sqlite3.OperationalError: database is locked` in write-heavy paths.
- Schema drift: Keep endpoint code and Pydantic schemas in sync; prefer fixing schema mismatch fast.
- Large payloads: Avoid giant prompt/test case bodies in responses; paginate results.

## Future Enhancements

- Worker pool for evaluations/optimizations
- Strategy plugins (entry points) and dynamic loading
- Richer metrics and dashboards (Prometheus + Grafana)
- Project-level templates for module configurations

## Contact

- See repository issues and discussions for active workstreams.
- Maintain the OpenAPI docs alongside code changes.
