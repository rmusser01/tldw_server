# Account Lock Background Pause (PR 4a, TASK-15701) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md` (the branch's first commit).

**Goal:** Background work stops for an account that is security-locked or deactivated and resumes when it is unlocked or reactivated.

**Architecture:**
- One helper, `core/AuthNZ/blocked_owners.py`: the ids of users with `security_locked_at` set or `is_active` not true, cached per process for 30 seconds and read synchronously from the AuthNZ database (`DATABASE_URL`), because the main choke point, `JobManager.acquire_next_job`, is synchronous and also runs in sidecar workers. On an event-loop thread a stale cache is refreshed in a background thread, so the loop never waits on the read.
- Enforcement: the Jobs candidate SQL on both backends excludes blocked owners; the schedulers skip a blocked owner's fire; the core Scheduler handlers complete a blocked owner's task as skipped and close the records waiting on it; the webhook dead-letter loops defer a blocked owner's rows; the workflow engine handles a blocked owner's running run as owner question 1 decides.

**Why two pull requests:** the pause (design section 4) and the take-back sweep (TASK-15683) touch different code and need different owner answers; PR 4b, `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md`, builds on this one's helper.

**Tech Stack:** FastAPI, SQLite and PostgreSQL (asyncpg for the AuthNZ pool, psycopg for Jobs and the new synchronous read), APScheduler, pytest.

**Spec:** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` (section 4, Constraints, Known limits, "Changes from the PR 3 plan (2026-11-26)", "Left to the builder"), `Docs/ADR/104-account-security-lock.md`.

## Behaviour changes

- A queued Jobs row whose `owner_user_id` is a locked or deactivated user is not claimed. It keeps its retry count and is claimed normally within 30 seconds of the unlock or reactivation. Rows with no owner, or an owner that is not a plain decimal user id, are claimed as before. Jobs of the administrator domains `admin_backups`, `maintenance`, `byok` and `privilege_maps` are not paused (owner decision, 2026-11-28).
- Deactivating a user now also stops their background work, which it did not before (the design's rule).
- Scheduled workflow, watchlist and ACP fires, scheduled-task automations, companion reflections and claims review metrics of a blocked owner are skipped, not caught up. Workflow and ACP schedules record `last_status = "skipped_owner_blocked"`.
- A core Scheduler task of a blocked owner (`workflow_run`, `watchlist_run`, `watchlists_enrich_output`, `watchlists_deliver_briefing`, `acp_run`) completes with `{"status": "skipped", "reason": "owner_blocked"}` and does no work. The records waiting on it end: an output's enrichment `failed` with error `owner_blocked`; each requested briefing delivery adapter `failed` with code `owner_blocked` (retryable); an audio-briefing attempt `failed` with code `owner_blocked`.
- Workflow webhook and meetings webhook retries of a blocked owner wait; no attempt is spent.
- A running workflow of a blocked owner is cancelled with `status_reason = "owner_blocked"` (open owner question 1, built as option (c) on the coordinator's advice unless the owner overrules). A cancelled run no longer ends as `failed`/`invariant_violation` when its last step completes after the cancel, and leaves no step run in `running`, also after a user's own cancel.

## Owner decisions

- **Administrator job domains (2026-11-28): exempt all four.** Jobs of `admin_backups`, `maintenance`, `byok` and `privilege_maps` are never paused: `maintenance` re-encrypts Jobs payloads with keys from the environment (`services/admin_maintenance_rotation_service.py:70-77`), `byok` validates stored provider keys (`services/admin_byok_validation_jobs_worker.py:251-258`), `privilege_maps` builds a privilege report (`api/v1/endpoints/privileges.py:446-471`), and `admin_backups` backs up a target user's data (`services/admin_backup_scheduler.py:259-267`); none acts for the recorded user or sends their data out. Cost accepted: a run an intruder requested through an administrator account still runs while that account is locked (re-encryption with server keys, outbound provider calls with stored keys, a report), and PR 4b's take-back does not cancel it.
  - Not chosen: exempt only `admin_backups` (a deactivated administrator's queued rotation, validation or snapshot would never run).

## Decisions the owner should see

### Questions

1. **A blocked owner's running workflow. Open: the owner asked for advice on 2026-11-28; coordinator's advice: (c) cancel; Task 5 is built as (c) unless the owner overrules before it starts; the coordinator confirms this before dispatching Task 5. Tasks 1 to 4 and 6 do not wait for it.** A run that is already executing reaches `_wait_if_paused(run_id, step_run_id)` inside its step's attempt loop (`core/Workflows/engine.py:787`, `:1387`); only a run that has not started reaches the start boundaries (`:584`, `:1227`). Runs hold admission in the in-process `WorkflowScheduler`, one per process: per tenant, `WORKFLOWS_TENANT_CONCURRENCY` (default 2, `engine.py:2353`), and per saved workflow definition, `WORKFLOWS_WORKFLOW_CONCURRENCY` (default 1, `:2354`); ad-hoc runs (`workflow_id` None) take only the tenant slot (`:2414-2419`). A slot is given back only by `notify_finished` (`:2384-2398`). Every user without a tenant claim is in tenant `"default"` (`api/v1/endpoints/workflows.py:208-214`).
   - (a) Wait at the next boundary and resume on unlock, as the design says. Nothing more runs for the blocked owner. Cost: the run keeps its tenant slot and its workflow slot; two such runs in one process stop every other workflow run of that tenant (in multi-user mode usually every user's) until the unlock, or for a deactivated owner until reactivation; other runs of the same saved workflow wait too. A run an intruder started resumes when the owner unlocks, which the design's own rule for scheduled fires ("skipped, not caught up") was written to avoid.
   - (b) Wait, but give the slots back while waiting and take them again before resuming. About 40 lines in `WorkflowScheduler` (`release_admission(run_id)`, `reacquire_admission(run_id)` polling `_can_start`) called from `_wait_if_paused` through `WorkflowScheduler.instance()`. Risks: double release (`notify_finished` must not count a released run again), a resumed run competing with the FIFO queue, and runs resumed outside the scheduler (`continue_run` from the orphan reaper) holding no admission to give back. An intruder's run still resumes on unlock.
   - **(c) Cancel (recommended).** The run is cancelled with reason `owner_blocked` and not resumed; the owner re-runs it. What really happens: the step whose attempt was about to start still has its adapter called once (`engine.py:788-794`). Adapters that check `is_cancelled()` return cancelled at once (37 adapter files do); `adapters/integration/webhook.py` and `adapters/integration/mcp.py` do not, so a webhook or MCP step sends its request. If more steps follow, the next step's top-of-step check stops the run and sends its completion webhook with status `cancelled` (`:735-754`). Today the run would then show `cancelled_by_user`, or `failed`/`invariant_violation` when that step was the last (`_ALLOWED_TRANSITIONS` has no entry for `cancelled`, `:78-84`; the rejected `succeeded` update fails the run, `:437-461`, `:1036-1046`). The step run of the next step is created `running` (`:712-725`) before that top-of-step check, so today it stays `running` after the cancel. This plan changes `_update_run_status_guarded` so a cancelled run keeps its stored reason on a `cancelled` update, ignores any other update, and completes every step run of the run still `running` as `cancelled`; the run ends `cancelled`/`owner_blocked`. That also changes a user's cancel during a last step from `failed`/`invariant_violation` to `cancelled`/`cancelled_by_user`, and closes the step row a user's cancel leaves `running` today. A run blocked before it starts ends `cancelled`/`owner_blocked` with no step run. For deactivation the cancel is final: an administrator who deactivates a user for an hour cancels every workflow that user had running, and reactivation does not bring them back.
   - With (a) or (b), PR 4b has to cancel the account's waiting runs on a take-back, or they resume when the take-back unlocks the account (its Task 3 has that step).

### Decisions the plan makes

- **A synchronous read with a per-process cache.** `acquire_next_job` is synchronous (`core/Jobs/manager.py:6960`) and is called directly inside async worker loops (`core/Jobs/worker_sdk.py:677`, `:827`) in the API process and in sidecar workers. Sidecars have `DATABASE_URL` and the `Databases` volume (`Dockerfiles/docker-compose.workers.yml:11`, `:26-27`), so each process reads the AuthNZ database itself: `sqlite3` read-only on SQLite, `psycopg` (a core dependency, `pyproject.toml:49`) on PostgreSQL with `connect_timeout=2` (an integer) and a 2-second statement timeout. Alternative: mirror blocked ids into a Jobs-database table. Cost: a new table on both backends, a writer on every lock, unlock, deactivation and reactivation, and a reconcile loop.
- **The event loop never waits on the read.** On an event-loop thread (`asyncio.get_running_loop()` succeeds), a stale snapshot is returned at once and one background thread (single-flight) refreshes it. Off the loop (threads, `asyncio.to_thread`), a stale snapshot is refreshed inline. Until the first read of a process finishes, an on-loop claim gets `None` from `blocked_owner_keys()` and `acquire_next_job` claims nothing that poll (the worker backs off and polls again), so a locked account's job is not claimed in the first moments after a start. That hold has a deadline, `READ_DEADLINE_SECONDS = 5.0`: the refresh's own bound is the 2-second connect plus the 2-second statement timeout, plus one second. The bound does not always hold: `statement_timeout` is enforced by the server, libpq has no client-side read timeout, and DNS time is not bounded by `connect_timeout`, so a read can hang. After the deadline, claims go on with nothing blocked and one warning is logged; a refresh that has run longer than the deadline no longer blocks a new one, so the next read due starts a fresh daemon thread; whichever read finishes applies, and a result older (by start time) than the snapshot it would replace is dropped. A child forked while a refresh runs starts its own (`os.register_at_fork(after_in_child=...)` gives the child a new lock and clears the running-refresh flag the parent's thread would never clear). Cost: each process claims nothing for up to 5 seconds after its start, normally milliseconds; while reads hang, locked accounts' work runs, with a warning; a lock applies up to 30 seconds plus one refresh later in other processes. Every refresh runs in the background thread, never on the loop. The 5 seconds is the refresh's own bound; the review's "about 10 s" would only lengthen the hold at every start.
- **The check never raises into a caller.** The whole refresh, including `get_settings()` (which raises `ValueError` in multi-user mode without a JWT secret, `core/AuthNZ/settings.py:979`), the SQLite path resolution, the connect, the query and the row parsing, runs inside one `except Exception as exc:  # noqa: BLE001 - the background pause fails open` boundary in `blocked_owners._refresh`; `asyncio.CancelledError` and other `BaseException`s are not caught. The first failure for a cache key leaves the empty set and logs a warning; a later failure keeps the last set and logs a warning. Each failure retries after 30 seconds. Falling closed would stop every job on the server while the AuthNZ database is unreachable from one process. Cost: in a process that never reads the database, locked accounts' work runs, with a warning every 30 seconds; an account unlocked during an outage stays paused in a process that read it earlier.
- **Cache key: `(AUTH_MODE, DATABASE_URL, get_settings_generation())`** (`core/AuthNZ/settings.py:1632`), so `reset_settings()` forces a fresh read; production never changes the key. `set_lock` calls `invalidate()` after its write. Administrator deactivation, reactivation and every unlock apply within 30 seconds. Single-user mode returns the empty set with no query (lock is not offered there and the single user is always active).
- **Who counts as blocked:** `SELECT id FROM users WHERE security_locked_at IS NOT NULL OR NOT COALESCE(is_active, FALSE)`, the same text on both backends (SQLite accepts `FALSE` since 3.23). A NULL `is_active` counts as inactive, as sign-in refuses `not user.get("is_active")`. No index: a full scan of `users` once per 30 seconds per process (about 10 ms at 100,000 users).
- **The id list reaches SQL as one parameter.** SQLite: `AND (owner_user_id IS NULL OR owner_user_id NOT IN (SELECT value FROM json_each(?)))` with a JSON array of strings, the form `_candidate_sql` already uses for `job_types` (`core/Jobs/operations/sqlite/lifecycle.py:180-182`). PostgreSQL: `AND (owner_user_id IS NULL OR NOT (owner_user_id = ANY(%s)))` with a `list[str]`, as for `job_types` (`.../postgres/lifecycle.py:458-460`). No parameter-count limit; the JSON text is bounded by `SQLITE_MAX_LENGTH` (10^9 bytes, about 90 million ids). The clause is added only when the tuple is not empty. `IS NULL OR` is required: `NOT IN` and `NOT = ANY` drop NULL owners. Alternative: `IN (?, ?, ...)`. Cost: SQLite refuses more than 32,766 parameters. The blocked set includes every deactivated account ever; Task 6 times one claim with 10,000 blocked ids on each backend.
- **Owner values are compared as exact decimal strings in the SQL.** `owner_user_id` is `TEXT` on both backends (`core/Jobs/migrations.py:358`, `core/Jobs/pg_migrations.py:245`) and is stored unnormalized (`core/Jobs/manager.py:3161-3195`). Most producers pass `str(user_id)`; reminders, scheduled tasks and reading digests pass an int, which SQLite stores as `'5'`. Never paused by the claim: NULL, `''` (`api/v1/endpoints/audio/audiobooks.py:761`), `'None'` (`services/audio_jobs_worker.py:138`), `'system'` (`api/v1/endpoints/privileges.py:446`), padded values, Slack ids, Discord snowflakes. A raw chat platform id equal to a blocked user's decimal id is paused, the rule `locked_actor_error` applies (`api/v1/utils/chatops/policy.py:329`). Producers and handlers use `owner_blocked()`, which strips whitespace.
- **No fairness change in the claim.** Fair share runs at admission (`core/Jobs/manager.py:3541-3557`); the claim orders by priority, time and id and the exclusion is in `WHERE`, so a blocked owner's job at the head of a queue is skipped, not waited on. `AUDIO_JOBS_OWNER_STRICT` (`services/audio_jobs_worker.py:276-356`, off by default) falls back to an unscoped claim when the chosen owner's claim returns nothing. Cost: each claim walks past the blocked owner's queued rows ahead of it.
- **Producers skipped at the fire:** workflow and ACP schedules and scheduled-task automations (named by the design); companion reflections (one job per cadence slot per user, `services/companion_reflection_scheduler.py:104`) and claims review metrics (one job per owner per interval slot, `core/Claims_Extraction/claims_jobs.py:306-320`; in local mode it runs inline, `services/claims_review_metrics_scheduler.py:324-334`), because a deactivated user would otherwise queue one per slot forever. Left to the claim filter, each holds one queued slot: reminders (`services/reminders_scheduler.py:322-329`), reading digests (`services/reading_digest_scheduler.py:257-264`), connector syncs (`services/connectors_sync_scheduler.py:135`), ingestion sources (`services/ingestion_sources_scheduler.py:76`), recurring questions (`services/scheduled_task_recurring_question_service.py:531-540` refuses a second run while one is queued). That slot runs on unlock.
- **Handlers skip by payload and close what waits on them.** The core Scheduler's `tasks` table has no user column (`core/Scheduler/backends/sqlite_backend.py:152-215`); handlers read `payload["user_id"]`. A skipped enrichment, briefing delivery or audio-briefing workflow would otherwise leave its watchlist record pending forever, so the handler records it as failed with code `owner_blocked` through new public helpers next to the code that owns those records. Nothing retries them on unlock.
- **Dead-letter rows are rescheduled, not skipped in place.** `workflow_webhook_dlq` rows carry `tenant_id` and `run_id`, not a user (`services/workflows_webhook_dlq_service.py:256-259`); the owner is the run's `user_id`. A blocked owner's row gets `next_attempt_at = now + interval` with `attempts` unchanged, so it neither spends an attempt nor fills every batch. The meetings loop skips a blocked user's database before its claim (`services/meetings_webhook_dlq_service.py:157-171`).
- **Tests reset the cache.** An autouse fixture in `tests/conftest.py` calls `blocked_owners.reset()` before each test, so no test sees a set read by an earlier one.

## Global Constraints

- **Worktree and base.** Branch `feat/account-lock-background-pause`, created from `origin/dev` at `3d95d14ce8` (PR #3703 merged on 2026-11-29). It is checked out in the worktree `/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/account-lock-webui` (the executing session is confined to that worktree, so no second one was created; the directory name is the earlier PR's). Work only there. The first commit adds this file as `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md`. One PR against `dev`. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **Re-verify every cited line at branch time.** Anchors were read at `112bc78457` (branch `fix/account-lock-followups`). Cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`.
- **Tests run one pytest process at a time** through `run_py <id> <files...>`, which means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/abp-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/abp-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/abp-<id>` when the run ends. `tests/lint` runs always carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. Every implementer brief carries this rule.
- **PostgreSQL.** AuthNZ tests use `isolated_test_environment` (`tests/AuthNZ/conftest.py:665`) through `test_account_lock_postgres.py`'s `lock_db`, which re-runs the SQLite module's `lock_db` tests it imports. Jobs tests use `jobs_pg_dsn` (`tests/Jobs/conftest.py:141`) and carry the `pg_jobs` marker, which `tests/conftest.py:699-716` skips unless `RUN_JOBS=1`: run them as `RUN_JOBS=1 run_py ...`. All against the local Docker container. A skipped PostgreSQL test is reported, never counted as passed; `test_account_lock_postgres.py` allows no skips.
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106, 2026-11-28).** The local runs are the test evidence, and the PR body says so and lists each run with its pass and skip counts.
- **Shards.** No new test file; every test goes into an existing file. Run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` before the PR.
- **AuthNZ coverage job budget.** The required job runs `tests/AuthNZ_SQLite` at about 38 of 45 minutes (about 6.5 s per test). This PR adds 12 tests there (about 80 s).
- **No test in this plan opens a database under the repository's `Databases/` directory.** Every test points its stores at `tmp_path` (the AuthNZ database through `lock_db`, Jobs through `JobManager(tmp_path / ...)`, the scheduler through `WORKFLOWS_SCHEDULER_SQLITE_PATH`).
- **Gates that fail and the room each has:**
  - `tests/lint/test_function_size_ratchet.py` (300 lines, or the baseline ceiling): `acquire_next_job` 235, `run_workflows_webhook_dlq_worker` 175, `workflow_run` 156, `run_meetings_webhook_dlq_worker` 115, `_run_schedule` 99, `_update_run_status_guarded` 62. `WorkflowEngine._start_run_impl` is at its ceiling (528 of 528) and `_continue_run_impl` has 14 lines of room (412 of 426): no line is added to either.
  - `tests/lint/test_layering_contract.py`: new edges `core.Jobs`, `core.Scheduler`, `core.Workflows` and `services` to `core.AuthNZ` are same-layer or downward and not sibling-banned.
  - `tests/lint/test_scope_predicate_ratchet.py`: the new clause is guarded by `if command.excluded_owner_ids:`, not by a truthiness test on `owner_user_id`, `user_id` or `owner_id`.
  - `tests/lint/test_service_singleton_ratchet.py`: no `global` statement; the cache is a module-level object whose attributes change.
  - `tests/lint/test_env_read_ratchet.py`: no new environment read; 30 seconds and 2 seconds are module constants.
  - `tests/lint/test_noncritical_exception_tuples.py`: no `BaseException` member in any tuple; the one `except Exception` carries its `# noqa: BLE001` reason.
  - `tests/lint/test_endpoint_monkeypatch_ratchet.py`, `test_no_raw_sql_in_endpoints.py`: no endpoint module is touched.
  - Test quality: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce`. It flags (`Helper_Scripts/ci/test_quality_triage.py:287-447`): an assignment `obj.attr = _TestClass(...)` of a class defined in the test module (`stub_injection`, one is enough); `dependency_overrides[...]` set to such a class; four or more `patch`/`monkeypatch`/`Mock` calls in one test of an integration-marked file (`mock_density`); asserts inside a test-defined class, or a test whose only asserts compare a list its own nested function appended to (`tautology_suspect`). So: patch with `monkeypatch.setattr` and plain functions; set attributes with `monkeypatch.setattr(obj, "attr", value)`, never `obj.attr = Stub()`; every test asserts a stored effect or a return value besides any call list.
  - OpenAPI: no schema change; `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` passes.
  - `git diff --check` is clean; no trailing whitespace in any committed file, this plan included.
  - Docs mirror: an edit under `Docs/ADR`, `Docs/Design` or `Docs/API-related` needs `bash Helper_Scripts/refresh_docs_published.sh` and its `Docs/Published` diff in the same commit.
- **No migration.** No column or index is added, so there is no SQLite migration number, no PostgreSQL ensure step, no serving-catalog entry and no CHANGELOG "Before upgrading" note.
- No new dependency, setting or environment variable. Use loguru; log user ids, never tokens, addresses or schedule inputs.
- **Each task** ends with tests that fail before its change and pass after, then a commit whose message cites `TASK-15701` and ends with the `Co-Authored-By` trailer from the executing session's attribution reminder (second `-m`).
- **Backlog:** create and edit only with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task ...`, explicit ids taken by the coordinator at execution time; stage with `git add -A backlog/tasks`.
- **Before merge:** the Change summary is waived by the owner for this PR (2026-11-23, session-feature PRs; record it in the PR body). A clean-subagent `/superpowers:requesting-code-review` with its outcome posted on the PR; merge only when CLEAN.
- A lookup failure never stops everyone's background work (it falls open) and never un-pauses a locked account without a warning log line.

## Review Focus

1. **Jobs nobody owns, or owned by something that is not a user id, while someone is blocked.** Without `IS NULL OR` every ownerless admin job would stop. Task 2 `test_acquire_skips_a_blocked_owner_and_keeps_ownerless_jobs` (SQLite and PostgreSQL).
2. **A process that cannot read the AuthNZ database, or whose settings do not load:** other owners' work goes on, a warning is logged, a set read earlier is kept, and nothing raises into the claim. Task 1 `test_first_lookup_failure_pauses_nothing_and_logs`, `test_lookup_failure_keeps_the_last_set_and_logs`, `test_settings_that_do_not_load_pause_nothing_and_log`.
3. **The read on the API's event loop:** it never runs on the loop thread; claims wait for the first read for at most 5 seconds, then go on; a late read still applies. Task 1 `test_on_the_event_loop_the_read_runs_in_a_background_thread`, `test_a_hung_first_read_stops_holding_claims_after_its_deadline`, `test_a_late_first_read_applies_when_it_finishes`; Task 2 `test_claim_waits_for_the_first_read_on_the_event_loop`.
4. **Unlock:** queued jobs run with no retry spent, and a fire that was due while blocked does not run late. Task 2 `test_job_of_an_unblocked_owner_is_claimed_with_its_retry_count_kept`; Task 3 `test_schedule_due_while_blocked_is_skipped_and_records_the_next_run`.
5. **A run blocked in the middle:** it stops after one more step and ends `cancelled`/`owner_blocked`, also when that step is the last. Task 5 `test_run_blocked_at_its_last_step_ends_cancelled_owner_blocked`, `test_run_blocked_at_a_middle_step_never_starts_the_next`.

## Files

Create: `core/AuthNZ/blocked_owners.py`.

Modify (app): `core/AuthNZ/repos/users_repo.py`, `core/AuthNZ/account_lock.py`, `core/Utils/jobs_operation_contracts.py`, `core/Jobs/operations/sqlite/lifecycle.py`, `core/Jobs/operations/postgres/lifecycle.py`, `core/Jobs/manager.py`, `services/workflows_scheduler.py`, `services/scheduled_task_automation_scheduler.py`, `services/companion_reflection_scheduler.py`, `services/claims_review_metrics_scheduler.py`, `core/Scheduler/handlers/workflows.py`, `core/Scheduler/handlers/watchlists.py`, `core/Scheduler/handlers/acp.py`, `core/Watchlists/briefing_delivery.py`, `core/Watchlists/output_enrichment_handler.py`, `services/workflows_webhook_dlq_service.py`, `services/meetings_webhook_dlq_service.py`, `core/Workflows/engine.py`.

Modify (tests): `tests/conftest.py`, `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/Jobs/test_jobs_acquire_operations_sqlite.py`, `tests/Jobs/test_jobs_acquire_operations_postgres.py`, `tests/Workflows/test_workflows_scheduler.py`, `tests/Notifications/test_automation_definition_feed.py`, `tests/Personalization/test_companion_reflection_scheduler.py`, `tests/Claims/test_claims_review_metrics_jobs_scheduler.py`, `tests/Workflows/test_scheduled_workflow_execution.py`, `tests/Watchlists/test_watchlists_scheduler_handler.py`, `tests/Agent_Client_Protocol/test_acp_run_handler.py`, `tests/Workflows/test_webhook_dlq_worker.py`, `tests/Meetings/test_meetings_webhook_dlq_worker.py`, `tests/Workflows/test_engine_idempotent_lifecycle.py`.

Modify (records, Task 6): `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `CHANGELOG.md`, `Docs/Published/...`, `backlog/tasks/`.

---

### Task 1: The blocked-owner helper and its cache (both backends)

**Files:**
- Create: `core/AuthNZ/blocked_owners.py`
- Modify: `core/AuthNZ/repos/users_repo.py` (a module-level function after the class), `core/AuthNZ/account_lock.py:184-191` (`set_lock`), `tests/conftest.py` (autouse fixture)
- Test: `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`; add the names marked below to the import list of `tests/AuthNZ/integration/test_account_lock_postgres.py:23-55`

**Interfaces:**
- Produces, in `users_repo.py`: `def read_blocked_user_ids_sync(database_url: str, *, auth_mode: str, timeout_seconds: float) -> frozenset[int]` running the SQL in "Decisions the plan makes". PostgreSQL when `settings._database_url_is_postgres(database_url)`: `psycopg.connect(database_url, connect_timeout=int(timeout_seconds), options=f"-c statement_timeout={int(timeout_seconds * 1000)}")`, imported inside the branch. SQLite: the path from `startup_integrity._resolve_authnz_sqlite_path(database_url=..., auth_mode=...)`, opened with `sqlite3.connect(startup_integrity._sqlite_ro_uri(path), uri=True, timeout=timeout_seconds)`; a missing path raises `FileNotFoundError` (a failure, not an empty set).
- Produces, in `core/AuthNZ/blocked_owners.py` (PR 4b uses these names):
  - `BLOCKED_OWNER_CACHE_SECONDS = 30.0`, `LOOKUP_TIMEOUT_SECONDS = 2.0`, `READ_DEADLINE_SECONDS = 2 * LOOKUP_TIMEOUT_SECONDS + 1.0` (5 seconds), `OWNER_BLOCKED_REASON = "owner_blocked"`
  - `PAUSE_EXEMPT_JOB_DOMAINS: frozenset[str] = frozenset({"admin_backups", "maintenance", "byok", "privilege_maps"})` (owner decision, 2026-11-28)
  - `def blocked_owner_ids() -> frozenset[int]`: the current snapshot; empty while none has been read.
  - `def blocked_owner_keys() -> tuple[str, ...] | None`: the same ids as sorted decimal strings, built once per refresh; `None` only on an event-loop thread while the first read for the current key has not finished and started less than `READ_DEADLINE_SECONDS` ago; after that deadline `()` and one warning per key (`"Background pause not applied yet: no read of blocked owners finished within {} s; claiming with nothing blocked"`), until a read finishes. In single-user mode it returns `()` at once, on the loop and off it, because no read is ever made (a `None` there would make every single-user worker's first claim back off).
  - Refreshes run in `threading.Thread(..., daemon=True)`. A running refresh older than `READ_DEADLINE_SECONDS` counts as abandoned: the next read due starts another. Each refresh records its start time, and its result is stored only if no refresh that started later has stored one.
  - `def _after_fork_in_child() -> None`, registered with `os.register_at_fork(after_in_child=_after_fork_in_child)` at import: a new `threading.Lock`, the running-refresh flag cleared, the snapshot marked stale.
  - Single flight off the loop too: a caller off the loop that finds a refresh already running waits for it at most `READ_DEADLINE_SECONDS`, then uses the current snapshot.
  - `def owner_blocked(user_id: object) -> bool`: `str(user_id).strip()`, then `isascii() and isdigit()` and within 1..2,147,483,647, then membership in `blocked_owner_ids()` (looked up through the module, so tests patch `blocked_owners.blocked_owner_ids`); anything else is False.
  - `async def owner_blocked_async(user_id: object) -> bool`: `await asyncio.to_thread(owner_blocked, user_id)`, so a due read runs off the loop.
  - `def invalidate() -> None`: the next read refreshes; the last snapshot is kept for the fallback.
  - `def reset() -> None`: drops the snapshot entirely (tests and configuration reloads).
- `blocked_owners` calls `users_repo.read_blocked_user_ids_sync` and `get_settings` through module attributes (`users_repo.read_blocked_user_ids_sync(...)`, and a module-level `get_settings` name), so `monkeypatch.setattr(users_repo, ...)` and `monkeypatch.setattr(blocked_owners, "get_settings", ...)` take effect.

**Decisions:**
- State is one module-level instance of a small class (`key`, `ids`, `keys`, `fetched_at` and `first_read_started_at` from `time.monotonic()`, `refreshing`, `deadline_warned`, a `threading.Lock`), never a `global`.
- Warnings: first failure for a key `"Background pause off: blocked owners could not be read ({}); work of locked or deactivated accounts may run"`; later failure `"Blocked owners not refreshed ({}); keeping {} known id(s)"`, both with `type(exc).__name__`.
- `tests/conftest.py` gains `@pytest.fixture(autouse=True) def _reset_blocked_owner_cache():`, which imports `blocked_owners` inside the function (so collection does not import AuthNZ settings), calls `blocked_owners.reset()` and yields.

- [ ] **Step 1: Write the failing tests.**

```python
# test_account_lock_schema_sqlite.py. The first five run on PostgreSQL too (add them to test_account_lock_postgres.py);
# the last six patch the reader, settings or AUTH_MODE and stay SQLite-only.
def _down(*_args, **_kwargs):
    raise OSError("down")

def _warnings():
    found = []
    return found, logger.add(lambda m: found.append(str(m)), level="WARNING")

async def test_blocked_owner_ids_lists_locked_and_deactivated_users(lock_db) -> None:
    other = await create_authnz_test_user(lock_db.pool, username="gone", email="gone@example.com", is_active=False)
    bystander = await create_authnz_test_user(lock_db.pool, username="here", email="here@example.com")
    assert await set_lock(lock_db.user_id) is not None
    ids = await asyncio.to_thread(blocked_owner_ids)
    assert lock_db.user_id in ids and other in ids and bystander not in ids
    assert await asyncio.to_thread(blocked_owner_keys) == tuple(sorted(str(i) for i in ids))

async def test_unlock_is_seen_after_the_next_read(lock_db) -> None:
    await lock_user(lock_db.user_id)
    assert await owner_blocked_async(lock_db.user_id)
    await unlock_user(lock_db.user_id)
    blocked_owners.invalidate()
    assert not await owner_blocked_async(lock_db.user_id)

async def test_owner_blocked_reads_ids_given_as_int_or_digit_string(lock_db) -> None:
    await lock_user(lock_db.user_id)
    for value in (lock_db.user_id, str(lock_db.user_id), f" {lock_db.user_id} "):
        assert await owner_blocked_async(value)
    for value in (None, "system", "", "99999999999", "²"):
        assert not await owner_blocked_async(value)

async def test_lookup_failure_keeps_the_last_set_and_logs(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    assert await owner_blocked_async(lock_db.user_id)
    found, sink = _warnings()
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _down)
    blocked_owners.invalidate()
    try:
        assert await owner_blocked_async(lock_db.user_id)
    finally:
        logger.remove(sink)
    assert any("not refreshed" in w and "OSError" in w for w in found)

async def test_on_the_event_loop_the_read_runs_in_a_background_thread(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    loop_thread, threads = threading.get_ident(), []
    real = users_repo.read_blocked_user_ids_sync
    def _recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _recording)
    assert blocked_owner_keys() is None  # the first read for this key, asked on the loop
    for _ in range(100):
        if blocked_owner_keys() is not None:
            break
        await asyncio.sleep(0.05)
    assert blocked_owner_keys() == (str(lock_db.user_id),)
    assert threads and loop_thread not in threads

async def test_first_lookup_failure_pauses_nothing_and_logs(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _down)
    found, sink = _warnings()
    try:
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    finally:
        logger.remove(sink)
    assert any("Background pause off" in w and "OSError" in w for w in found)

async def test_settings_that_do_not_load_pause_nothing_and_log(lock_db, monkeypatch) -> None:
    def _no_settings():
        raise ValueError("JWT_SECRET_KEY must be set")
    monkeypatch.setattr(blocked_owners, "get_settings", _no_settings)
    found, sink = _warnings()
    try:
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    finally:
        logger.remove(sink)
    assert any("ValueError" in w for w in found)

async def test_single_user_mode_reads_nothing(lock_db, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", lambda *a, **k: calls.append(1) or frozenset({1}))
    monkeypatch.setenv("AUTH_MODE", "single_user"); reset_settings()
    assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    assert await asyncio.to_thread(blocked_owner_keys) == ()
    assert blocked_owner_keys() == ()  # called on the loop: not None, so single-user claims never back off
    assert not calls

def _hung_reader(release: threading.Event, real):
    def _read(*args, **kwargs):
        release.wait(10)
        return real(*args, **kwargs)
    return _read

async def test_a_hung_first_read_stops_holding_claims_after_its_deadline(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release = threading.Event()
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, users_repo.read_blocked_user_ids_sync))
    monkeypatch.setattr(blocked_owners, "READ_DEADLINE_SECONDS", 0.2)
    found, sink = _warnings()
    try:
        assert blocked_owner_keys() is None
        await asyncio.sleep(0.3)
        assert blocked_owner_keys() == () and blocked_owner_keys() == ()
    finally:
        release.set()
        logger.remove(sink)
    assert sum("Background pause not applied yet" in w for w in found) == 1

async def test_a_late_first_read_applies_when_it_finishes(lock_db, monkeypatch) -> None:
    # as above until blocked_owner_keys() == (); then release.set() and poll (up to 5 s) until
    assert blocked_owner_keys() == (str(lock_db.user_id),)

async def test_a_refresh_after_a_hung_one_applies(lock_db, monkeypatch) -> None:
    # the hung reader and a 0.2 s deadline as above; after the deadline, patch the reader back to the real one
    # (the first thread is still waiting on its Event); poll (up to 5 s) while calling blocked_owner_keys() until
    assert blocked_owner_keys() == (str(lock_db.user_id),)  # a second refresh ran while the first still hangs
    # then release the first; after it returns, blocked_owner_keys() is still (str(lock_db.user_id),)

async def test_a_forked_child_starts_its_own_refresh(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release = threading.Event()
    real = users_repo.read_blocked_user_ids_sync
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, real))
    assert blocked_owner_keys() is None  # a refresh is now running in a thread the "child" will not have
    blocked_owners._after_fork_in_child()
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", real)
    try:
        # poll (up to 5 s) until blocked_owner_keys() is not None, then
        assert blocked_owner_keys() == (str(lock_db.user_id),)
    finally:
        release.set()
```

The PostgreSQL `lock_db` (`test_account_lock_postgres.py:61-95`) proves the `psycopg` branch against the per-test database that `isolated_test_environment` put in `DATABASE_URL`. The autouse reset makes each test's first read a first read.

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`. Expected: collection error, `ModuleNotFoundError: ... core.AuthNZ.blocked_owners`.
- [ ] **Step 3: Implement** the interfaces above. In `set_lock`, call `blocked_owners.invalidate()` after `set_security_lock` returned True.
- [ ] **Step 4: Run, expect PASS.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, then `run_py t1pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`, then `run_py t1lint tldw_Server_API/tests/lint/test_service_singleton_ratchet.py tldw_Server_API/tests/lint/test_noncritical_exception_tuples.py tldw_Server_API/tests/lint/test_env_read_ratchet.py`. Expected: all pass, none skipped in the PostgreSQL file.
- [ ] **Step 5: Commit** `feat(authnz): one cached, non-blocking answer to whether an account's background work is paused (TASK-15701)`.

### Task 2: The Jobs claim skips blocked owners (both backends)

**Files:**
- Modify: `core/Utils/jobs_operation_contracts.py:1379-1404` (`AcquireJobCommand`), `core/Jobs/operations/sqlite/lifecycle.py:152-215` (`_candidate_sql`), `core/Jobs/operations/postgres/lifecycle.py:445-462` (`_candidate_sql`), `core/Jobs/manager.py:6960-7118` (`acquire_next_job`)
- Test: `tests/Jobs/test_jobs_acquire_operations_sqlite.py`, `tests/Jobs/test_jobs_acquire_operations_postgres.py`

**Interfaces:**
- Consumes: `blocked_owners.blocked_owner_keys() -> tuple[str, ...] | None`, `blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS` (Task 1).
- Produces: `AcquireJobCommand.excluded_owner_ids: tuple[str, ...] = ()`. The SQL clauses in "Decisions the plan makes", appended after the job-type clause and before the order clause when the tuple is not empty; its parameter follows the job-type parameters, so the single-update forms (`WHERE id IN (<candidate>)` on SQLite, the `WITH picked` CTE on PostgreSQL) bind it in order.
- Produces: in `acquire_next_job`, before `conn = self._connect()`: `excluded = () if domain in blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS else blocked_owners.blocked_owner_keys()`; `if excluded is None: return None` (debug log); pass `excluded_owner_ids=excluded` to both commands. Import `blocked_owners` inside the function. At most 5 added lines.

- [ ] **Step 1: Write the failing tests.** SQLite file, lifecycle level (`_command` gains `excluded_owner_ids: tuple[str, ...] = ()`):

```python
def test_acquire_skips_a_blocked_owner_and_keeps_ownerless_jobs(conn) -> None:
    blocked = _insert_job(conn, uuid="blocked", owner_user_id="7", created_at="2026-01-01 00:00:00")
    nobody = _insert_job(conn, uuid="nobody", owner_user_id=None, created_at="2026-01-01 00:00:01")
    system = _insert_job(conn, uuid="system", owner_user_id="system", created_at="2026-01-01 00:00:02")
    ids = [acquire_job(conn, command=_command(lease_id=f"l{i}", excluded_owner_ids=("7",)), counters_enabled=False, now=NOW).row["id"] for i in range(2)]
    assert ids == [nobody, system]
    third = acquire_job(conn, command=_command(lease_id="l2", excluded_owner_ids=("7",)), counters_enabled=False, now=NOW)
    assert third.reason is NoTransitionReason.NO_ELIGIBLE_JOB
    assert tuple(conn.execute("SELECT status, retry_count FROM jobs WHERE id = ?", (blocked,)).fetchone()) == ("queued", 0)

def test_acquire_skip_holds_in_single_update_mode(conn) -> None:
    # the same three rows with single_update=True: the same two ids, then NO_ELIGIBLE_JOB

@pytest.fixture()
def manager(tmp_path) -> JobManager:
    return JobManager(tmp_path / "jobs.db")  # the first positional argument is the SQLite path

def _work(manager, owner, domain="acquire"):
    return manager.create_job(domain=domain, queue="default", job_type="work", payload={}, owner_user_id=owner)

def _claim(manager, domain="acquire"):
    return manager.acquire_next_job(domain=domain, queue="default", lease_seconds=30, worker_id="w")

def test_blocked_owners_older_job_does_not_hold_back_a_newer_one(manager, monkeypatch) -> None:
    _work(manager, "7"); new = _work(manager, "8")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager)["id"] == new["id"]
    assert _claim(manager) is None

def test_job_of_an_unblocked_owner_is_claimed_with_its_retry_count_kept(manager, monkeypatch) -> None:
    job = _work(manager, 7)  # an int, as reminders pass it
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager) is None
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ())
    claimed = _claim(manager)
    assert (claimed["id"], claimed["retry_count"]) == (job["id"], 0)

@pytest.mark.parametrize("domain", sorted(PAUSE_EXEMPT_JOB_DOMAINS))
def test_administrator_domains_of_a_blocked_owner_still_run(manager, monkeypatch, domain) -> None:
    job = _work(manager, "7", domain)
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: ("7",))
    assert _claim(manager, domain)["id"] == job["id"]

def test_claim_waits_for_the_first_read_on_the_event_loop(manager, monkeypatch) -> None:
    job = _work(manager, "8")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: None)
    assert _claim(manager) is None
    assert manager.get_job(job["id"])["status"] == "queued"
```

PostgreSQL file: the same tests with the `_pg` suffix against its `manager` and `conn` fixtures (`test_jobs_acquire_operations_postgres.py:28-44`), arranging rows with its `_create_job` helper (`:45-60`), which takes `owner_user_id` (pass `None` and `"system"` where the SQLite test inserts them). The int-owner test there is the first proof that an int bind is stored as `'7'` on PostgreSQL.

- [ ] **Step 2: Run, expect FAIL.** `run_py t2 tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py`. Expected: `TypeError: AcquireJobCommand.__init__() got an unexpected keyword argument 'excluded_owner_ids'`; the manager tests claim the blocked job.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run, expect PASS.** `run_py t2 tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py tldw_Server_API/tests/Jobs/test_jobs_acquire_ordering_sqlite.py`, then `RUN_JOBS=1 run_py t2pg tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_postgres.py tldw_Server_API/tests/Jobs/test_jobs_acquire_ordering_postgres.py`, then `run_py t2lint tldw_Server_API/tests/lint/test_scope_predicate_ratchet.py tldw_Server_API/tests/lint/test_function_size_ratchet.py tldw_Server_API/tests/lint/test_layering_contract.py`. Expected: all pass; the PostgreSQL run shows its tests passed, not skipped.
- [ ] **Step 5: Commit** `feat(jobs): the claim skips queued jobs of locked or deactivated owners (TASK-15701)`.

### Task 3: Scheduled fires of a blocked owner are skipped

**Files:**
- Modify: `services/workflows_scheduler.py:501-570` (`_run_acp_schedule`, after the `enabled` check at `:509`), `:572-670` (`_run_schedule`, after the `enabled` check at `:588`, before `set_history(... "pending")`), `services/scheduled_task_automation_scheduler.py:538-547` (`_fire`, after `_agent_execution_ready`), `services/companion_reflection_scheduler.py:83-120` (`_enqueue_all_users`, top of the user loop), `services/claims_review_metrics_scheduler.py:250-334` (`run_claims_review_metrics_once`, top of the owner loop at `:320`, before both modes)
- Test: `tests/Workflows/test_workflows_scheduler.py`, `tests/Notifications/test_automation_definition_feed.py`, `tests/Personalization/test_companion_reflection_scheduler.py`, `tests/Claims/test_claims_review_metrics_jobs_scheduler.py`

**Interfaces:**
- Consumes: `owner_blocked_async` (Task 1).
- Produces: both workflow-scheduler fires, for a blocked owner, call `db.set_history(schedule_id, last_status="skipped_owner_blocked", next_run_at=_next_run_iso(s))` and return; `def _next_run_iso(schedule: WorkflowSchedule) -> str | None` is the next-fire computation moved out of the `require_online` branch (`:614-619`), which calls it too. `_fire` returns (its `_rearm_after` in `finally`, `:533-536`, arms the next slot). The companion loop and the claims metrics loop `continue` with a DEBUG line naming the user id and `owner_blocked`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/Workflows/test_workflows_scheduler.py (models: test_list_all_schedules_preserves_acp_config_json :240,
# _CoreSchedulerStub :54; the stub is set with monkeypatch.setattr, never by assignment)
@pytest.mark.parametrize("acp", [False, True])
async def test_schedule_due_while_blocked_is_skipped_and_records_the_next_run(monkeypatch, tmp_path, acp):
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "s.db"))
    db = WorkflowsSchedulerDB()
    db.create_schedule(id="s1", tenant_id="default", user_id="7", workflow_id=None, name="s1", cron="*/5 * * * *",
                       timezone="UTC", inputs={}, acp_config_json='{"prompt": "x"}' if acp else None)
    stub = _CoreSchedulerStub()
    svc = workflows_scheduler_mod._WFRecurringScheduler()
    monkeypatch.setattr(svc, "_core_scheduler", stub)
    monkeypatch.setattr(svc, "_get_db", lambda uid: db)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    await (svc._run_acp_schedule("s1", 7) if acp else svc._run_schedule("s1", 7))
    row = db.get_schedule("s1")
    assert stub.submissions == [] and row.last_status == "skipped_owner_blocked" and row.next_run_at is not None
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    await (svc._run_acp_schedule("s1", 7) if acp else svc._run_schedule("s1", 7))
    assert len(stub.submissions) == 1 and db.get_schedule("s1").last_status == "queued"

# tests/Notifications/test_automation_definition_feed.py (model: test_due_slot_enqueues_job_once, :240)
async def test_due_slot_of_a_blocked_owner_enqueues_nothing(automation_scheduler_env, monkeypatch) -> None:
    # user_id = 991; definition = _create_definition(...); scheduler = _bare_scheduler(user_id); created = _capture_jobs(scheduler)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({991}))
    await scheduler._run_definition_schedule(definition.id, user_id, _normalize_slot_to_utc_iso(slot))
    assert created == []
    assert scheduler._get_db(user_id).get_definition(owner_id=user_id, definition_id=definition.id).lifecycle == "configured"

# tests/Personalization/test_companion_reflection_scheduler.py
async def test_blocked_owner_gets_no_reflection_job(...) -> None:
    # two enabled profiles, users "5" and "6", arranged as the file's existing enqueue test; blocked {5}
    await scheduler._enqueue_all_users("daily")
    # assert the Jobs rows the file's existing test reads show one job, owner "6"

# tests/Claims/test_claims_review_metrics_jobs_scheduler.py
async def test_blocked_owner_gets_no_review_metrics_job(...) -> None:
    # two owners discovered as the file's existing callback test arranges; blocked the first
    # assert one claims review metrics job, for the second owner
```

The `_capture_jobs` list is not the automation test's only assert (the definition read is), so the tautology rule does not flag it.

- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/Workflows/test_workflows_scheduler.py tldw_Server_API/tests/Notifications/test_automation_definition_feed.py tldw_Server_API/tests/Personalization/test_companion_reflection_scheduler.py tldw_Server_API/tests/Claims/test_claims_review_metrics_jobs_scheduler.py`. Expected: the new tests fail with work submitted for the blocked owner.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The same command, plus `tldw_Server_API/tests/Services/test_claims_review_metrics_scheduler.py`; all pass.
- [ ] **Step 5: Commit** `feat(scheduler): skip, not catch up, fires of a locked or deactivated owner (TASK-15701)`.

### Task 4: Core Scheduler tasks and webhook retries of a blocked owner

**Files:**
- Modify: `core/Scheduler/handlers/workflows.py:42-92` (`workflow_run`, right after `metadata = raw_metadata or {}` at `:92`, before the quota check and run creation), `core/Scheduler/handlers/watchlists.py:49-133` (each of the three handlers, right after it validates its user id), `core/Scheduler/handlers/acp.py:48-60` (`acp_run`, after the missing-user check), `core/Watchlists/output_enrichment_handler.py` (new function near `_update_enrichment_status`, `:343`), `core/Watchlists/briefing_delivery.py` (two new functions near `record_audio_workflow_terminal`, `:579`; add both to `__all__`), `services/workflows_webhook_dlq_service.py:247-260` (row loop, before the attempt write), `services/meetings_webhook_dlq_service.py:157-171` (target loop, before `claim_due_integration_dispatches`)
- Test: `tests/Workflows/test_scheduled_workflow_execution.py`, `tests/Watchlists/test_watchlists_scheduler_handler.py`, `tests/Agent_Client_Protocol/test_acp_run_handler.py`, `tests/Workflows/test_webhook_dlq_worker.py`, `tests/Meetings/test_meetings_webhook_dlq_worker.py`

**Interfaces:**
- Consumes: `owner_blocked_async`, `OWNER_BLOCKED_REASON` (Task 1).
- Produces: each handler returns `{"status": "skipped", "reason": "owner_blocked"}` for a blocked owner, before any quota, run, pipeline, runner, provider or network call (`workflow_run` has already built its database handle at `:58` and may have read a saved definition at `:75-84`).
- Produces, to close what a skip would leave pending:
  - `def mark_enrichment_skipped(*, output_id: int, user_id: int, reason: str) -> None` in `output_enrichment_handler.py`: reads the output's metadata as `enrich_output` does (`:205-215`) and calls `_update_enrichment_status(db, output_id, metadata, "failed", error=reason)`. End state: `enrichment_status == "failed"`, `enrichment_error == "owner_blocked"`; the output itself is kept unenriched.
  - `def record_delivery_skipped(*, user_id: int, occurrence_id: int, requested_adapters: set[str], reason: str) -> None` in `briefing_delivery.py`: for each requested adapter writes stage `deliver:<adapter>` as `{"status": "failed", "code": reason, "retryable": True, "finished_at": _utcnow_iso(), "outcome": "failed"}` through `_save_stages(..., changed_stage=f"deliver:{adapter}")`, the shape the `sending` branch writes at `:813-820`. When `requested_adapters` is empty (the handler passes `set()` when the payload names none, `core/Scheduler/handlers/watchlists.py:118-130`), it uses the occurrence's external adapters, `external_delivery_adapters(...)` (`:55`) of the occurrence's delivery contract, as `deliver_briefing_occurrence` resolves them, so nothing stays pending.
  - `def record_audio_workflow_skipped(*, user_id: int, metadata: Mapping[str, Any], reason: str) -> None` in `briefing_delivery.py`: loads the occurrence and attempt from `metadata` as `record_audio_workflow_terminal` does (`:593-602`) and calls `_persist_audio_terminal_failure(..., state="failed", code=reason, workflow_run_id="")`. Called by `workflow_run` when `metadata.get("source") == "watchlist_audio_briefing"`.
- Produces: the workflows DLQ loop reads `run = db.get_run(str(r.get("run_id") or ""))`; when the run exists and its `user_id` is blocked it calls `db.update_webhook_dlq_failure(dlq_id=dlq_id, last_error=r.get("last_error") or "", next_attempt_at_iso=(datetime.now(timezone.utc) + timedelta(seconds=interval)).isoformat(), attempts=attempts)` and continues. A row whose run is gone is delivered as today. The meetings loop `continue`s for a blocked `user_id`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/Agent_Client_Protocol/test_acp_run_handler.py
async def test_acp_run_skips_a_blocked_owner(monkeypatch) -> None:
    async def _no_runner():
        raise AssertionError("runner reached")
    monkeypatch.setattr(runner_client, "get_runner_client", _no_runner)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    assert await acp_run({"user_id": 7, "prompt": "x"}) == {"status": "skipped", "reason": "owner_blocked"}

# tests/Watchlists/test_watchlists_scheduler_handler.py
async def test_watchlist_run_skips_a_blocked_owner(monkeypatch) -> None:
    # run_watchlist_job patched to raise AssertionError; blocked {7}
    assert await watchlist_run({"inputs": {"watchlist_job_id": 1}, "user_id": "7"}) == {"status": "skipped", "reason": "owner_blocked"}

async def test_skipped_enrichment_ends_failed_owner_blocked(...) -> None:
    # a real output artifact for user 7 in CollectionsDatabase.for_user(7), as the file's existing enrichment test
    # creates it; blocked {7}; await watchlists_enrich_output({"output_id": oid, "user_id": 7})
    # assert the stored metadata has enrichment_status == "failed" and enrichment_error == "owner_blocked"

async def test_skipped_delivery_ends_failed_owner_blocked(...) -> None:
    # a briefing occurrence for user 7 (model: tests/Watchlists/test_audio_output_delivery.py); blocked {7}
    # await watchlists_deliver_briefing({"user_id": 7, "occurrence_id": occ, "requested_adapters": ["email"]})
    # assert the occurrence's stage "deliver:email" has status "failed", code "owner_blocked", retryable True,
    # and that no mail was sent (the mail sender patched to raise)

# tests/Workflows/test_scheduled_workflow_execution.py
async def test_workflow_run_skips_a_blocked_owner(...) -> None:
    # the file's workflow_run arrangement with user_id "7"; blocked {7}
    assert await workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    # and the workflows database has no run for user "7"

async def test_skipped_audio_briefing_workflow_closes_its_attempt(...) -> None:
    # metadata of a watchlist audio briefing (model: tests/Watchlists/test_audio_output_delivery.py); blocked {7}
    # assert the audio attempt's stage is failed with code "owner_blocked"

# tests/Workflows/test_webhook_dlq_worker.py
async def test_dlq_defers_a_blocked_owners_row_without_spending_an_attempt(...) -> None:
    # runs of users "7" and "8" with one DLQ row each (attempts 0); blocked {7}; one loop cycle
    # assert the "8" row was delivered and the "7" URL never called; the "7" row has attempts 0 and a later next_attempt_at

# tests/Meetings/test_meetings_webhook_dlq_worker.py
async def test_meetings_dlq_leaves_a_blocked_owners_dispatches_unclaimed(...) -> None:
    # two user databases with one due dispatch each; blocked the first user; one cycle
    # assert only the second dispatch was attempted and the first is still due with attempts unchanged
```

Arrange HTTP and mail fakes with `monkeypatch.setattr` on the module function each file already patches; never assign a test-defined class instance to an attribute.

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/Agent_Client_Protocol/test_acp_run_handler.py tldw_Server_API/tests/Watchlists/test_watchlists_scheduler_handler.py tldw_Server_API/tests/Workflows/test_scheduled_workflow_execution.py tldw_Server_API/tests/Workflows/test_webhook_dlq_worker.py tldw_Server_API/tests/Meetings/test_meetings_webhook_dlq_worker.py`. Expected: the new tests fail with `AssertionError: runner reached` (and the like), records left pending, or a delivery to the blocked owner's URL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The same command, plus `tldw_Server_API/tests/Watchlists/test_audio_output_delivery.py`; all pass.
- [ ] **Step 5: Commit** `feat(scheduler): queued tasks and webhook retries of a locked or deactivated owner do nothing and close their records (TASK-15701)`.

### Task 5: A blocked owner's running workflow is cancelled at its next boundary

Built as option (c) of the still-open owner question 1, on the coordinator's advice; the coordinator confirms with the owner before dispatching this task. If the owner overrules: with (a), Step 3 instead makes the loop in `_wait_if_paused` also wait while `await owner_blocked_async(run.user_id)` (keeping the step-lease heartbeat), `cancel` and `_update_run_status_guarded` are not changed, and the tests assert that the wait returns once the owner is unblocked and that no step adapter ran meanwhile. With (b), add `WorkflowScheduler.release_admission(run_id: str) -> None` and `async def reacquire_admission(run_id: str) -> None` and call them around that wait; the tests also assert that another run of the tenant starts while the blocked one waits.

**Files:**
- Modify: `core/Workflows/engine.py:519-533` (`_wait_if_paused`), `:414-476` (`_update_run_status_guarded`), `:1676-1722` (`cancel`), `:1884-1892` (the human-timeout `run_failed` event)
- Test: `tests/Workflows/test_engine_idempotent_lifecycle.py`

**Interfaces:**
- Consumes: `owner_blocked_async`, `OWNER_BLOCKED_REASON` (Task 1).
- Produces: `def cancel(self, run_id: str, *, reason: str = "cancelled_by_user") -> str`: `status_reason=reason`, `self._append_cancel_acknowledged(run_id, reason=reason, source="control_run")` (`:1717`), and the `run_cancelled` event's `by` is `"user"` for the default reason, else the reason.
- Produces: `_update_run_status_guarded`, after it reads the current run (`:432-435`): when the stored status is `cancelled` and the target is `cancelled`, write with the stored `status_reason` instead of the passed one and return True; when the stored status is `cancelled` and the target is anything else, write nothing, append no event and return False. Every caller returns on False except the human-timeout path (`engine.py:1884-1892`), which appends `run_failed` whatever the update returned; change it to append only when the update returned True, so a cancelled run waiting for a human gets no spurious `run_failed`. Whenever the call leaves the run `cancelled` (a write to `cancelled`, or the stored status already `cancelled`), every step run of the run still `running` in `self.db.list_step_runs(run_id=run_id)` is completed with `self.db.complete_step_run(step_run_id=..., status="cancelled")`: the top-of-step check (`:735-754`) runs after the next step's row was created `running` (`:712-725`).
- Produces: in `_wait_if_paused`, after each `run = self.db.get_run(run_id)`: when `run` exists and `await owner_blocked_async(run.user_id)`, log `"WorkflowEngine: run {} cancelled, owner {} is blocked"` at INFO, call `self.cancel(run_id, reason=OWNER_BLOCKED_REASON)` and return. No line is added to `_start_run_impl` or `_continue_run_impl`.

- [ ] **Step 1: Write the failing tests** (model: `test_cancel_records_acknowledged_event_once`, `:37`; use two or three steps of a type that needs no network, as the file's existing runs do).

```python
def _block_from_step(db, run_id, n):
    """Blocked once the run has n step runs, i.e. at the attempt of step n."""
    return lambda: frozenset({7}) if len(db.list_step_runs(run_id=run_id)) >= n else frozenset()

async def test_queued_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    # a queued one-step run of user "7"; blocked {7}
    await engine.start_run(run_id, RunMode.SYNC)
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked") and db.list_step_runs(run_id=run_id) == []

async def test_run_blocked_at_its_last_step_ends_cancelled_owner_blocked(tmp_path, monkeypatch):
    # a two-step run of user "7"
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))
    await engine.start_run(run_id, RunMode.SYNC)
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")  # not failed/invariant_violation
    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 2 and "running" not in [r["status"] for r in rows]  # step 2's adapter ran once
    acks = db.get_events(run_id, types=["cancel_acknowledged"])
    # assert the first ack's payload reason is "owner_blocked" (read the payload as the file's existing cancel tests do)

async def test_run_blocked_at_a_middle_step_never_starts_the_next(tmp_path, monkeypatch):
    # a three-step run of user "7", blocked from step 2: step 2's adapter runs once, step 3's row is created
    # running before the top-of-step check stops the run (engine.py:712-725, :735-754)
    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 3
    assert [r["status"] for r in rows][-1] == "cancelled" and "running" not in [r["status"] for r in rows]
    # step 3's adapter never ran (its patched adapter raises AssertionError), and the run is cancelled/owner_blocked

async def test_resumed_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    # engine.continue_run(run_id, after_step_id="", next_step_id=<the step id>) with blocked {7}
    # assert cancelled/owner_blocked and no new step run (engine.py:1228-1236 exits on a cancelled run)

async def test_human_timeout_of_a_cancelled_run_appends_no_run_failed(tmp_path, monkeypatch):
    # a run waiting at a human step with a short timeout and no on_timeout target, cancelled before the timeout
    # (model: the existing human-step timeout tests under tests/Workflows); after the timeout
    # assert the run is still cancelled and get_events(run_id, types=["run_failed"]) is empty

async def test_user_cancel_during_the_last_step_ends_cancelled(tmp_path, monkeypatch):
    # a one-step run whose adapter calls engine.cancel(run_id) and then returns normally
    # assert (status, status_reason) == ("cancelled", "cancelled_by_user")  # was failed/invariant_violation
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t5 tldw_Server_API/tests/Workflows/test_engine_idempotent_lifecycle.py`. Expected: runs keep going, or end `cancelled_by_user` or `failed`/`invariant_violation`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t5 tldw_Server_API/tests/Workflows tldw_Server_API/tests/lint/test_function_size_ratchet.py`. Expected: all pass. An existing test that pins `failed`/`invariant_violation` after a cancel is the behaviour change named above: update its expectation and say so in the commit body.
- [ ] **Step 5: Commit** `feat(workflows): a run of a locked or deactivated owner is cancelled at its next step boundary (TASK-15701)`.

### Task 6: Records, follow-up task, verification, pull request (TASK-15701)

**Files:** the records in Files; `backlog/tasks/`.

- [ ] **Step 1: Backlog.** Create the task this PR closes: `task create "Pause background work of a security-locked or deactivated account" --id TASK-15701 -l authnz,security --dep TASK-15679 -d "PR 4a of the session feature (design section 4): queued, scheduled and retried background work of a locked or deactivated account waits or is skipped, and resumes on unlock." --ac "Jobs of a locked or deactivated owner are not claimed and keep their retry count; they are claimed within 30 seconds of the unlock; tests on SQLite and PostgreSQL" --ac "Workflow, watchlist and ACP schedules, scheduled-task automations, companion reflections and claims review metrics skip a blocked owner's fires and do not catch up" --ac "Core Scheduler tasks of a blocked owner complete as skipped and close the records waiting on them; workflow and meetings webhook retries of a blocked owner wait without spending an attempt" --ac "A running workflow of a blocked owner is handled as the owner decided (ADR 104)" --ac "A failed lookup of blocked owners never stops other owners' work, never raises into a claim and is logged; the API's event loop never waits on it" --ac "ADR 104 records the pause and what it does not reach"`. File the follow-up (no such task exists in `backlog/tasks` at `112bc78457`): `task create "Pause the background work the account lock does not reach yet" --id TASK-15702 -l authnz,security --dep TASK-15701 -d "TASK-15701 pauses Jobs claims, scheduled fires, core Scheduler tasks, webhook retries and workflow runs of a locked or deactivated account. Not paused: the embeddings workers on Redis Streams (core/Embeddings/services/redis_worker.py _worker_loop); detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion); claims-alert emails (services/claims_alerts_scheduler.py run_claims_alerts_once); WebSub renewal (core/Watchlists/websub.py renew_expiring_subscriptions); jobs already executing (no cooperative pause)." --ac "Each listed producer skips a locked or deactivated owner, or ADR 104 records why it does not" --ac "Claims-alert emails and WebSub renewal are not sent for a blocked owner, proven by tests"`.
- [ ] **Step 2: ADR 104.** Header "Related task": add TASK-15701 and TASK-15702. New section "Background work (PR 4a)" after "Other behaviour": the helper, who counts as blocked, the cache and its key, the synchronous read, the event-loop rule, fail-open with logs, each enforcement point (Jobs claim, schedulers, core Scheduler handlers and the records they close, webhook dead-letter loops, workflow runs as built for owner question 1, with the owner's final answer), the exempt administrator domains (owner decision, 2026-11-28), the owner values matched. Other behaviour: "Lock-time work is not touched here ..." points at the new section. Known limits: "Jobs already running finish; queued and scheduled work is PR 4" becomes the first line of "Known limits after this PR" below; add the rest of that list.
- [ ] **Step 3: Other docs.** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`: a section "Changes from the PR 4a plan (2026-11-28)": the synchronous per-process read and why; the event-loop rule; producers added (companion reflections, claims review metrics, meetings webhook retries); handlers read the payload and close records; DLQ rows rescheduled; the engine decision and the slot cost behind it; the exempt administrator domains. `CHANGELOG.md` `[Unreleased]` under Security: "Background work of a security-locked or deactivated account is paused: queued jobs are not claimed, scheduled fires are skipped, queued Scheduler tasks complete as skipped, webhook retries wait and running workflows stop (TASK-15701)". No "Before upgrading" note. Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff.
- [ ] **Step 4: Full verification**, one process at a time. Compare any failure with the same test on the base branch head before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py`
  - `run_py full-c tldw_Server_API/tests/Jobs` and `RUN_JOBS=1 run_py full-c2 tldw_Server_API/tests/Jobs` (the claim changed for every worker; report the second run's skips)
  - `run_py full-d tldw_Server_API/tests/Workflows tldw_Server_API/tests/Watchlists tldw_Server_API/tests/Agent_Client_Protocol tldw_Server_API/tests/Notifications tldw_Server_API/tests/Personalization tldw_Server_API/tests/Meetings tldw_Server_API/tests/Claims tldw_Server_API/tests/Admin`
  - `run_py full-e $(git grep -l -e acquire_next_job -e get_workflows_scheduler -e WorkflowEngine -e workflow_run -e acp_run -e watchlist_run -e webhook_dlq -e scheduled_task_automation_scheduler -e companion_reflection_scheduler -e claims_review_metrics_scheduler -- tldw_Server_API/tests | grep -v -e '^tldw_Server_API/tests/Jobs/' -e '^tldw_Server_API/tests/Workflows/' -e '^tldw_Server_API/tests/Watchlists/' -e '^tldw_Server_API/tests/lint/' | tr '\n' ' ')` (at `112bc78457` this reaches `AuthNZ_Unit`, `CI`, `Chat`, `Chat_Workflows`, `DB_Management`, `Embeddings`, `Flashcards`, `Governance`, `Infrastructure`, `Moderation`, `Resource_Governance`, `Services`, `Usage`, `Web_Scraping`, `Workspaces`, `tests/test_watchlist_alert_rules.py`, `tests/test_public_private_boundary.py`)
  - `run_py full-f tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - Claim timing: one throwaway script (not committed, its databases under `$TMPDIR`) on SQLite and on the local PostgreSQL: 10,000 blocked ids, 1,000 queued jobs of blocked owners that sort ahead of one eligible job of another owner in the same domain and queue; time 20 `acquire_next_job` calls that claim the eligible job (re-queued between calls) and record the median of each backend in the PR body. A median above 100 ms on either backend opens a follow-up task (an owner index, or excluding blocked owners through a join table).
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`, the OpenAPI `--check`, `Helper_Scripts/ci/check_shard_coverage.py`, `git diff --check origin/dev...HEAD`.
  - Bandit on the touched app files when installed (`.venv/bin/python -m bandit -q <files>`), else record the skip.
- [ ] **Step 5: Close the task.** TASK-15701: every AC and the DoD items that hold, `--final-summary` (what changed, the test proving each AC, the PostgreSQL runs' pass and skip counts, the owner's answers), `--status Done`. Commit `docs(authnz): ADR 104 records the background pause; close TASK-15701`.
- [ ] **Step 6: PR.** Push; open against `dev`. Body: Behaviour changes, Known limits after this PR, the owner's answers and what was built, the decisions the owner should see, "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips, the claim timing, what was not run, and "Change summary: waived by the owner (2026-11-23, session-feature PRs)". Then the clean-subagent review, its outcome posted on the PR.

## Known limits after this PR

- A job that is already executing when the lock is set finishes; Jobs have no cooperative pause. A lease that expires meanwhile is requeued by the claim's recovery step and spends a retry, as today.
- The pause takes up to 30 seconds plus one refresh in every process except the one that set the lock, and always for administrator deactivation; work resumes up to 30 seconds after an unlock or reactivation. Each process claims nothing until its first read finishes or 5 seconds pass; after a hung first read, locked accounts' work runs until the read finishes.
- A process that cannot read the AuthNZ database pauses nothing until it can, with a warning every 30 seconds; an account unlocked during such an outage stays paused in a process that read it earlier.
- For a deactivated account the hold lasts until reactivation, which may be never: its queued jobs are never failed or cancelled and slow every claim in their queue, and its dead-letter rows are deferred again every interval (15 seconds by default).
- Not paused (TASK-15702): the embeddings workers on Redis Streams, detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion), claims-alert emails, WebSub renewal. System-wide loops (prune, metrics, usage aggregation) act for no single user.
- Reminders, reading digests, connector syncs, ingestion sources and recurring questions keep one queued slot per schedule or source; that slot runs once on unlock. A child job that a cancelled workflow run had queued stays queued and runs on unlock.
- A claim walks past every queued job of a blocked owner that sorts ahead of the next eligible job.
- The claim pauses only owners stored as a plain decimal user id; padded values, chat platform ids, `''`, `'None'` and `'system'` are never paused there. A raw chat platform id equal to a blocked user's id is paused.
- Jobs of the exempt administrator domains run for a blocked owner, including any an intruder queued through a locked administrator account (owner decision, 2026-11-28).
- Workflow runs: as built for owner question 1 (open; (c) on the coordinator's advice). With (c), the step about to start still runs once (webhook and MCP steps send their request), the run's completion webhook fires once with status `cancelled`, and nothing resumes on unlock or reactivation.
- A skipped enrichment, briefing delivery or audio-briefing workflow ends failed with code `owner_blocked` and is not retried on unlock; the owner delivers or generates it again.
- Public share links, prototype links and what an intruder set up to act later are PR 4b's.

## Not verified

- On PostgreSQL, that an int `owner_user_id` bind (`services/reminders_scheduler.py:350`, `services/scheduled_task_automation_scheduler.py:590`, `services/reading_digest_scheduler.py:310`, `services/scheduled_task_automation_service.py:1003`) is stored as decimal text in every statement `create_job` runs; PostgreSQL allows an assignment cast from integer to text. Task 2's `_pg` int-owner test pins one path.
- How long a claim takes with thousands of blocked ids on each backend (Task 6 measures it).
- Whether any existing async test runs in multi-user mode and claims a job on its first poll, which now returns nothing until the first read finishes or 5 seconds pass (the root `tests/conftest.py:53` sets `AUTH_MODE=single_user`, where no read happens). Task 6 Step 4 runs the reachable suites.
- The exact stage and attempt shapes `record_delivery_skipped` and `record_audio_workflow_skipped` write, whether the occurrence's aggregate delivery status follows a failed adapter stage, and where the occurrence's delivery contract is read for an empty adapter list; the tests read them back.
- Whether the orphan reaper's resumed runs go through `WorkflowScheduler` admission (matters only for owner question 1, option b).
- The shape of a `cancel_acknowledged` event's payload as `get_events` returns it (`core/DB_Management/Workflows_DB.py:2540`), and the key that holds a row's status in what `list_step_runs` returns (`:2703`).
- No consumer was found for the Jobs domains `slack`, `discord` and `telegram` (`services/telegram_delivery_service.py:68`, `api/v1/utils/chatops/ingress.py:55`); the filter applies if one exists.
- The embeddings Redis Streams worker (`core/Embeddings/services/redis_worker.py:270`) runs as a separate process; its start path was not found in the app.
- The arrangement of the companion-reflection, claims-metrics, watchlist-handler, workflow-handler and dead-letter tests follows each file's existing tests, which were located but not read line by line.

## Review history

- 2026-11-28, one independent review of the combined PR 4 plan against `112bc78457`: "ready after the fixes below", 1 blocker, 11 should-fix, 4 added owner questions, a recommendation to split. What changed in this plan:
  - Split: the take-back sweep, the link refusals and the notice moved to `2026-11-28-account-lock-take-back-sweep.md` (PR 4b). The argument against splitting was removed.
  - S1: owner question 1 now describes the in-loop case, what still runs and sends, the real end states, and three options with whose slots and who waits; Task 5 passes the reason to the acknowledgement, keeps the stored reason on a cancelled run and adds the last-step, middle-step and user-cancel tests.
  - S3: the workflow-scheduler test sets the stub with `monkeypatch.setattr`; Global Constraints state the triage rules; every test was checked against them.
  - S4 and ruling 8: deactivation is in scope as the design says; the indefinite hold is a known limit; owner question 2 covers the administrator domains (recommended: exempt all four, from what they do and who is recorded as owner).
  - S8: the read runs off the event loop through a background refresh, a claim waits for the first read, one `except Exception` boundary covers settings, path, connect, query and parsing; tests for a failing `get_settings` and for the thread the read runs on.
  - S9: the full verification greps every symbol the review named and lists the directories it reaches; the cache key includes the settings generation; an autouse fixture resets the cache.
  - S10: skipped enrichment, delivery and audio-briefing records end failed with code `owner_blocked`, each with a test.
  - Minors applied: `tuple(...)` around the `sqlite3.Row` compare; the PostgreSQL twins use `_create_job`; module-level lookups for patching; `isascii() and isdigit()`; integer `connect_timeout`; NULL `is_active` counts as inactive; claims review metrics skipped at the producer (it accumulates, `core/Claims_Extraction/claims_jobs.py:306-320`); the whitespace limit reworded; the recurring-question producer skip dropped (the service refuses a second queued run, `services/scheduled_task_recurring_question_service.py:531-540`); the AuthNZ job budget stated; the child-job limit added; the `workflow_run` wording about its database handle; a claim timing added to verification.
  - Moved to PR 4b with their fixes: B1, S2, S5, S6, S7, S11 and the minors about the take-back (the invalidation claim, the gap before the sweep, the window source, the notice copy, ADR 104 line 57, the deleted-workspace answer, the PostgreSQL orchestration test, Q1's wording on definitions).
- 2026-11-28, re-check after revision and split ("ready after the fixes below"; B1 and the eleven earlier should-fix items resolved). New items for this plan:
  - A1: the hold on claims before the first read has a 5-second deadline (`READ_DEADLINE_SECONDS`, the refresh's own 2 + 2 second bound plus one; the review's "about 10 s" was not taken, it only lengthens the hold at every start). After it claims go on with nothing blocked and one warning; refreshes run in daemon threads; a refresh older than the deadline no longer blocks a new one, and an older result never replaces a newer one; a forked child starts its own refresh (`os.register_at_fork`). Tests for the hung read, the late read, a refresh after a hung one, and the fork.
  - A2: the middle-step test expects 3 step runs (the next step's row is created `running` before the top-of-step check, `core/Workflows/engine.py:712-725`, `:735-754`). Instead of the review's known limit for the dangling `running` row, `_update_run_status_guarded` completes a cancelled run's `running` step rows as `cancelled` (the coordinator's ruling); both cancel tests assert no row is left `running` and that step 3's adapter never ran.
  - A3: single-user mode returns `()` from `blocked_owner_keys()` at once, also on the loop; `test_single_user_mode_reads_nothing` asserts it on the loop.
  - Owner question 1: with a waiting option PR 4b must cancel waiting runs on a take-back; a temporary deactivation cancels running workflows for good. Owner question 2: `byok` makes outbound provider calls, and PR 4b does not cancel exempt jobs.
  - Minors applied: the claims metrics function is `run_claims_review_metrics_once` (`services/claims_review_metrics_scheduler.py:250`, loop `:320`); the human-timeout path (`engine.py:1884-1892`) appends `run_failed` only when its update succeeded; `record_delivery_skipped` with no requested adapters uses the occurrence's external adapters; the root conftest fixture imports `blocked_owners` inside the function; the claim timing fixes its arrangement and opens a follow-up above a 100 ms median. Minors declined: none.
  - Global Constraints: no test opens a database under `Databases/`.
- 2026-11-28, owner answers:
  - Question 1 (running workflow): open; the owner asked for advice; the coordinator advised (c) cancel and builds Task 5 as (c) unless the owner overrules, confirming before dispatching Task 5.
  - Question 2 (administrator job domains): yes, exempt all four; moved to "Owner decisions".
