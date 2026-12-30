# Scheduler

Core task queue, worker pool, and execution orchestration. Provides an atomic, DB‑backed task system with idempotency, dependencies, leases, leader election, and multiple backends. The Workflows recurring scheduler uses APScheduler to enqueue `workflow_run` tasks into this core Scheduler.

## 1. Descriptive of Current Feature Set

- Task queue + workers
  - Submit single or batched tasks with priorities, dependencies, idempotency keys, metadata, and per‑task auth context.
  - Worker pool manages queue consumers; scale per‑queue workers at runtime.
- Backends
  - SQLite and PostgreSQL via unified backend factory; in‑memory utilities for tests exist.
  - Leader election ensures single‑node cleanup/monitor leadership in distributed runs.
- Safety & observability
  - Startup logs, backend status and exported configuration identify the database by backend type. Only connection setup receives the configured URL or SQLite path. Connection failures log the exception type because driver messages can contain credentials and connection options.
  - Leases with reaper, safe write buffer with crash recovery, dependency validation (missing/cycles), and monitoring hooks.
  - Authorization checks for cancel/list operations via `TaskAuthorizer`.
- Integration
  - Workflows service enqueues `workflow_run` into queue `workflows`; Watchlists may enqueue `watchlist_run`.
- Related endpoints (scheduler control lives under the Workflows Scheduler API)
  - Scheduler is internal; public scheduling endpoints are exposed at `/api/v1/scheduler/workflows` (see below).

Related Endpoints (file:line)
- Workflows Scheduler API: tldw_Server_API/app/api/v1/endpoints/scheduler_workflows.py:18
  - Create schedule: 78
  - Admin rescan: 102
  - List schedules: 132
  - Get schedule: 163
  - Update schedule: 260
  - Delete schedule: 283
  - Run now: 303
  - Dry run (cron validation): 334

Related Services/DB
- Recurring scheduler service (APScheduler): tldw_Server_API/app/services/workflows_scheduler.py:1
- Per-user schedules DB: tldw_Server_API/app/core/DB_Management/Workflows_Scheduler_DB.py:1
- Core Scheduler API (internal): tldw_Server_API/app/core/Scheduler/scheduler.py:1

## Migration status

Run `python -m tldw_Server_API.app.core.Scheduler.migrations.migrate status` with `SCHEDULER_DATABASE_URL` or `--database-url`. Status reports a missing database or tasks table, or prints the current task count including zero. It leaves schema initialization to `up`. A failed status query exits with code 1. This includes a SQLite WAL file with a missing shared memory index, which would require creating a file during inspection.

## Schedule lookup by ID

Workflow and ACP requests open the signed-in user's schedule store. Only workflow administrators can search across existing stores by ID. A row owned by another user in a shared store returns HTTP 403. An ID absent from the selected store returns HTTP 404, except workflow deletion returns `{"ok": false}`. ACP edits and deletion always require the owner. Reading digest routes return HTTP 404 for both missing and foreign schedules.

## Architecture Notes

### Recurring skip and queue modes

In skip mode a schedule reserves a Scheduler task ID before publishing work.
Cron uses the same stable ID for the queue receipt and the reservation.
A retry can finish an interrupted publication of that slot. A replay of
a committed slot returns its existing task ID and leaves later work alone.
The next occurrence compares that reservation before replacing it. A pending,
queued, running or retrying task keeps its place. A skipped occurrence records
`skipped_overlap`. Queue mode keeps accepting independent occurrences.

The Workflows engine can outlive a completed Scheduler task. A guarded workflow
uses the task UUID without hyphens as its run ID. Only a terminal business run
(succeeded, failed or cancelled) releases that guard. Waiting and paused runs
still own their slot. Lease recovery reuses an existing queued run without
charging quota twice. An engine rejection marks only a still-queued run failed.

Publication is bounded to one minute. If a publisher dies before the queue
record appears, a later occurrence can recover the reservation after five
minutes. A missing queue record still requires checking for an active workflow.
An expired worker lease follows normal Scheduler recovery. For a process crash
after acknowledgement, allow normal workflow orphan recovery to finish. If a
queued or running workflow has no recoverable step, confirm its executor has
stopped and use the workflow run's Cancel action. The next occurrence observes
the terminal status. Age alone never expires a visible execution.

### Core Flow

- Internal callers submit work through `Scheduler.submit()` or `submit_batch()`. The scheduler validates dependencies, payload shape, and auth context. A keyed submission returns the admitted task ID for that metadata `user_id` and raw key. SQLite and PostgreSQL commit the row before returning, and each batch entry receives its result in input order. Single submissions without a key use the write buffer.
- Stop older Scheduler writers before upgrading the shared database. PostgreSQL writers need the new conflict target, while old SQLite writers can recreate the previous global index on startup. Existing keys, IDs, and dependency references survive the migration. See [ADR-155](../../../../Docs/ADR/155-owner-scoped-scheduler-idempotency.md).
- PostgreSQL writes each task and its external payload in one transaction. On upgrade it requeues legacy pending rows that have never started and have no worker or lease. Future tasks keep their original schedule.
- The write buffer persists tasks to the configured backend, then the worker pool leases ready tasks, invokes the registered handler from `base/registry.py`, updates status, and releases or reclaims leases.
- Workflow, Watchlist and ACP cron dispatchers resume the stored cursor within the configured misfire grace period. SQLite and PostgreSQL admit each owner’s UTC occurrence once, including when a queue acknowledgement is lost. Drain older dispatcher versions before rollout and back up the schedule cursor and queue receipts with their respective databases. [Recurring admission decision](../../../../Docs/ADR/305-recurring-cron-admission.md)
- APScheduler-backed services such as Workflows recurring schedules and Watchlists enqueue task handlers (`workflow_run`, `watchlist_run`) into this core Scheduler; they do not execute workflow business logic themselves.
- `TaskAuthorizer` and `AuthContext` are part of the task metadata path and guard cancellation or administrative operations.

### State And Data

- Backend choice comes from `config.py` and `backends/`: SQLite and Postgres are durable, while memory backend support is for tests and local utilities.
- Leases, task status, dependency edges, idempotency keys, payloads, and auth metadata are backend state, not worker-local state.
- Direct backend workers must pass the lease ID from their own `dequeue_atomic()` result to `ack()` and `nack()`. A missing or superseded lease returns `False`, even when the worker name matches. Lease expiry makes work eligible for reclaim. Reclaim revokes the token. Keep the original token for the lifetime of each attempt, including shutdown. Administrative cancellation uses `Scheduler.cancel_task()`.
- SQLite reads use at most the configured number of pooled connections (five by default). When all are busy, additional reads wait for a lease. Shutdown rejects waiting and new reads, then lets active reads finish before closing connections. A zero-sized pool serializes reads on the main connection.
- SQLite compares scheduled work, task expiry and lease deadlines as UTC instants at microsecond precision, including historical space-separated timestamps and explicit offsets.
- Leader election and the lease reaper coordinate cleanup and single-actor duties across processes.

### Security And Operations

- Scheduler is for internal orchestration with dependency handling. Use Jobs for new user-facing background work that needs admin controls, quotas, or queue visibility.
- Handlers must be idempotent because retries, lease expiry, or process restarts can re-run work after partial progress.
- Batch submission is the safer path when tasks reference each other because dependency and idempotency validation are evaluated before enqueueing the group.

### Shutdown and cancellation

`Scheduler.stop()` waits for buffered submissions to finish before disconnecting. If a write loses its acknowledgment, the buffer looks up the original task IDs and retries only missing entries. This also applies to emergency backup recovery. A failed final drain keeps the existing three attempts and backup path, then reports the failure. The memory backend retains tasks only for the lifetime of its connection.

`wait_for_task()` returns completed, failed, dead and cancelled tasks. For a locally buffered ID, it waits for the normal batch flush and then polls the stored task. Waiting never forces an early flush. Cancellation becomes visible on the next poll. Unknown IDs and elapsed timeouts return `None`. The timeout covers the buffer wait and database reads.

### Extension Checklist

- New task handler: register it with `@task`, define payload validation, add handler tests, and add enqueueing tests in the owning module.
- New backend behavior: update the base backend contract, SQLite/Postgres implementations, and backend-specific tests.
- New scheduler consumer: document whether it should use Scheduler or Jobs, include idempotency keys, and test lease or retry behavior.

## 2. Technical Details of Features

- Architecture & components
  - `Scheduler`: orchestrates backends, write buffer, worker pool, leader election, and services (leases, dependencies, payloads).
    - File: tldw_Server_API/app/core/Scheduler/scheduler.py:1
  - Backends: `backends/{sqlite_backend,postgresql_backend,memory_backend}.py`; constructed via `create_backend` and `BackendManager`.
  - Registry: `base/registry.py` registers task handlers (e.g., `workflow_run`, `watchlist_run`).
- Data flow (submit)
  - `submit()` validates the task and sends keyed admissions directly to the backend. The write buffer batches unkeyed single submissions before worker pickup.
  - `submit_batch()` validates all tasks atomically before enqueue.
- Concurrency & safety
  - Leases for running tasks with periodic reaper; write buffer flush, crash recovery on startup; leader election for single‑actor duties.
  - Dependency service validates existence and circular dependencies (best‑effort for buffered tasks).
- Authorization
  - `TaskAuthorizer` and `AuthContext` guard cancellations and admin operations; canceled tasks release leases.
- Configuration
  - `SchedulerConfig` via env and code: see `tldw_Server_API/app/core/Scheduler/config.py` for knobs (DB URL, write‑buffer sizes, lease TTLs, worker concurrency, etc.).
- Observability
  - `get_status()`, `get_queue_status()`, and metrics/monitoring helpers under `monitoring/` directory; HTTP metrics middleware aggregates at app level.

## 3. Developer‑Related/Relevant Information for Contributors

- Folder structure
  - `core/Scheduler/scheduler.py` — main orchestrator.
  - `core/Scheduler/base/` — core types, registry, exceptions, task model.
  - `core/Scheduler/backends/` — DB adapters and factory.
  - `core/Scheduler/core/` — worker pool, leader election, write buffer.
  - `core/Scheduler/services/` — lease, dependency, payload services.
- Patterns & tips
  - Register new task handlers via `@task` in `base/registry.py`; keep handlers side‑effect safe and idempotent where possible.
  - Use idempotency keys when enqueueing from external triggers; include `user_id`/`tenant_id` in `metadata` for auth and auditing.
  - Prefer batch submission for multiple related tasks to get atomic validation.
- Tests
  - Scheduler is exercised via Workflows Scheduler tests: tldw_Server_API/tests/Workflows/test_workflows_scheduler.py:51, 62, 85, 107, 124
  - Watchlists jitter behavior: tldw_Server_API/tests/Watchlists/test_watchlists_scheduler_jitter.py:35
  - AuthNZ virtual key rate limits: tldw_Server_API/tests/AuthNZ/unit/test_virtual_keys_limits_unit.py:13
- Pitfalls
  - Ensure the core scheduler is started (`get_global_scheduler()`) before enqueueing (services handle this in app lifespan).
  - Cron/timezone validation uses APScheduler; always pass IANA tz names (e.g., `UTC`).
  - PostgreSQL backends require proper connection strings and schema privileges; see DB_Management docs.
