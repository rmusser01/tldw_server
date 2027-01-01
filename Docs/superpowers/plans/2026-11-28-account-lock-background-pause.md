# Account Lock Background Pause (PR 4a, TASK-15851) Implementation Plan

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
- A core Scheduler task of a blocked owner (`workflow_run`, `watchlist_run`, `watchlists_enrich_output`, `watchlists_deliver_briefing`, `acp_run`) completes with `{"status": "skipped", "reason": "owner_blocked"}` and does no work. The records waiting on it end: an output's enrichment `failed` with error `owner_blocked`; each requested briefing delivery adapter's stage and attempt `failed` with code `owner_blocked` (retryable, so a later delivery claims a new attempt); an audio-briefing attempt `failed` with code `owner_blocked`.
- Workflow webhook and meetings webhook retries of a blocked owner wait; no attempt is spent.
- A running workflow of a blocked owner is cancelled with `status_reason = "owner_blocked"` (open owner question 1, built as option (c) on the coordinator's advice unless the owner overrules). The step whose attempt was about to start still runs: at least once, and up to `max_retries + 1` times when it fails retriably. A cancelled run no longer ends as `failed`/`invariant_violation` when its last step completes after the cancel, and leaves no step run in `running`, also after a user's own cancel.

## Owner decisions

- **Administrator job domains (2026-11-28): exempt all four.** Jobs of `admin_backups`, `maintenance`, `byok` and `privilege_maps` are never paused: `maintenance` re-encrypts Jobs payloads with keys from the environment (`services/admin_maintenance_rotation_service.py:70-77`), `byok` validates stored provider keys (`services/admin_byok_validation_jobs_worker.py:251-258`), `privilege_maps` builds a privilege report (`api/v1/endpoints/privileges.py:446-471`), and `admin_backups` backs up a target user's data (`services/admin_backup_scheduler.py:259-267`); none acts for the recorded user or sends their data out. Cost accepted: a run an intruder requested through an administrator account still runs while that account is locked (re-encryption with server keys, outbound provider calls with stored keys, a report), and PR 4b's take-back does not cancel it.
  - Not chosen: exempt only `admin_backups` (a deactivated administrator's queued rotation, validation or snapshot would never run).

## Decisions the owner should see

### Questions

1. **A blocked owner's running workflow. Open: the owner asked for advice on 2026-11-28; coordinator's advice: (c) cancel; Task 5 is built as (c) unless the owner overrules before it starts; the coordinator confirms this before dispatching Task 5. Tasks 1 to 4 and 6 do not wait for it.** A run that is already executing reaches `_wait_if_paused(run_id, step_run_id)` inside its step's attempt loop (`core/Workflows/engine.py:787`, `:1387`), once per attempt (`:769-787`); a run that has not started reaches the run-level boundary of `start_run` (`:584`), and a resumed run that of `continue_run` (`:1227`: approve or reject, retry `:1634`, a human step's timeout `:1875`, the orphan reaper `:2123`). Runs hold admission in the in-process `WorkflowScheduler`, one per process: per tenant, `WORKFLOWS_TENANT_CONCURRENCY` (default 2, `engine.py:2353`), and per saved workflow definition, `WORKFLOWS_WORKFLOW_CONCURRENCY` (default 1, `:2354`); ad-hoc runs (`workflow_id` None) take only the tenant slot (`:2414-2419`). A slot is given back only by `notify_finished` (`:2384-2398`). Every user without a tenant claim is in tenant `"default"` (`api/v1/endpoints/workflows.py:208-214`).
   - (a) Wait at the next boundary and resume on unlock, as the design says. Nothing more runs for the blocked owner. Cost: the run keeps its tenant slot and its workflow slot; two such runs in one process stop every other workflow run of that tenant (in multi-user mode usually every user's) until the unlock, or for a deactivated owner until reactivation; other runs of the same saved workflow wait too. A run an intruder started resumes when the owner unlocks, which the design's own rule for scheduled fires ("skipped, not caught up") was written to avoid.
   - (b) Wait, but give the slots back while waiting and take them again before resuming. About 40 lines in `WorkflowScheduler` (`release_admission(run_id)`, `reacquire_admission(run_id)` polling `_can_start`) called from `_wait_if_paused` through `WorkflowScheduler.instance()`. Risks: double release (`notify_finished` must not count a released run again), a resumed run competing with the FIFO queue, and runs resumed outside the scheduler holding no admission to give back (settled: the orphan reaper `:2123`, the human timeout `:1875` and retry `:1634` start `continue_run` with `asyncio.create_task`, and `notify_finished` then releases nothing, `:2388-2390`). An intruder's run still resumes on unlock.
   - **(c) Cancel (recommended).** The run is cancelled with reason `owner_blocked` and not resumed; the owner re-runs it. What really happens: the step whose attempt was about to start still has its adapter called (`engine.py:813-816`): at least once, and on every remaining attempt when it fails retriably, because `_wait_if_paused` returns at once for a cancelled run and nothing in the retry loop checks cancellation (`:865-884`); webhook steps default to one retry (`:1764`), so a failing webhook step can send twice, as after a user's cancel today. Adapters that check `is_cancelled()` return cancelled at once (37 adapter files do); `adapters/integration/webhook.py` and `adapters/integration/mcp.py` do not, so a webhook or MCP step sends its request. If more steps follow, the next step's top-of-step check stops the run and sends its completion webhook with status `cancelled` (`:735-754`); when that step was the last, the refused `succeeded` update returns (`:1036-1046`) with no `run_completed` event and no completion webhook. Today the run would then show `cancelled_by_user`, or `failed`/`invariant_violation` when that step was the last (`_ALLOWED_TRANSITIONS` has no entry for `cancelled`, `:78-84`; the rejected `succeeded` update fails the run, `:437-461`, `:1036-1046`). The step run of the next step is created `running` (`:712-725`) before that top-of-step check, so today it stays `running` after the cancel. This plan changes `_update_run_status_guarded` so a `cancelled` update of a cancelled run writes nothing (the stored reason stays), any other update of it is ignored, and every step run of the run still `running` is completed as `cancelled`; the run ends `cancelled`/`owner_blocked`. That also changes a user's cancel during a last step from `failed`/`invariant_violation` to `cancelled`/`cancelled_by_user`, and closes the step row a user's cancel leaves `running` today. A run blocked before it starts ends `cancelled`/`owner_blocked` with no step run. For deactivation the cancel is final: an administrator who deactivates a user for an hour cancels every workflow that user had running, and reactivation does not bring them back.
   - With (a) or (b), PR 4b has to cancel the account's waiting runs on a take-back, or they resume when the take-back unlocks the account (its Task 3 has that step).

### Decisions the plan makes

- **A synchronous read with a per-process cache.** `acquire_next_job` is synchronous (`core/Jobs/manager.py:6960`) and is called directly inside async worker loops (`core/Jobs/worker_sdk.py:677`, `:827`) in the API process and in sidecar workers. Sidecars have `DATABASE_URL` and the `Databases` volume (`Dockerfiles/docker-compose.workers.yml:11`, `:26-27`), so each process reads the AuthNZ database itself: `sqlite3` read-only on SQLite, `psycopg` (a core dependency, `pyproject.toml:49`) on PostgreSQL with `connect_timeout=2` (an integer) and a 2-second statement timeout. Alternative: mirror blocked ids into a Jobs-database table. Cost: a new table on both backends, a writer on every lock, unlock, deactivation and reactivation, and a reconcile loop.
- **The event loop never waits on the read.** On an event-loop thread (`asyncio.get_running_loop()` succeeds), a stale snapshot is returned at once and one background thread (single-flight) refreshes it. Off the loop (threads, `asyncio.to_thread`), a stale snapshot is refreshed inline. Until the first read of a process finishes, an on-loop claim gets `None` from `blocked_owner_keys()` and `acquire_next_job` claims nothing that poll (the worker backs off and polls again), so a locked account's job is not claimed in the first moments after a start. That hold has a deadline, `READ_DEADLINE_SECONDS = 5.0`: the refresh's own bound is the 2-second connect plus the 2-second statement timeout, plus one second. The bound does not always hold: `statement_timeout` is enforced by the server, libpq has no client-side read timeout, and DNS time is not bounded by `connect_timeout`, so a read can hang. After the deadline, claims go on with nothing blocked and one warning is logged; a refresh that has run longer than the deadline no longer blocks a new one, so the next read due starts a fresh daemon thread; whichever read finishes applies, unless a refresh that started later has already stored its result or `reset()` has run since it started (each refresh carries a token: its start time, the cache key and a reset counter). A child forked while a refresh runs starts its own (`os.register_at_fork(after_in_child=...)`, registered only under `hasattr(os, "register_at_fork")` because Windows has no such function, gives the child a new lock and clears the running-refresh mark the parent's thread would never clear). Cost: a job queued when a process starts waits one poll back-off there (1 s for the direct worker loops, 2 s for WorkerSDK by default, `core/Jobs/worker_sdk.py:287-288`), up to about 6 s after a hung first read; while reads hang, locked accounts' work runs, with a warning; a lock applies up to 30 seconds plus one refresh later in other processes. Every refresh runs in the background thread, never on the loop. The 5 seconds is the refresh's own bound; the review's "about 10 s" would only lengthen the hold at every start.
- **The check never raises into a caller.** Two boundaries, each `except Exception as exc:  # noqa: BLE001 - the background pause fails open`, cover everything the check does: `blocked_owners._current_key()`, which reads `get_settings()` (it raises `ValueError` in multi-user mode without a JWT secret, `core/AuthNZ/settings.py:979-984`) for the cache key and the mode before any refresh, and `blocked_owners._refresh`, which covers the SQLite path resolution, the connect, the query and the row parsing. `asyncio.CancelledError` and other `BaseException`s are not caught. When the key cannot be read, both public functions return the empty answer (`frozenset()` and `()`, never `None`) and a warning is logged at most once per 30 seconds: a `ValueError` reaching the claim would be swallowed by WorkerSDK at DEBUG as "no job" (`core/Jobs/worker_sdk.py:836-838`), so that process would claim nothing, silently. The first refresh failure for a cache key leaves the empty set and logs a warning; a later failure keeps the last set and logs a warning. Each failure retries 30 seconds after the attempt (the state keeps the last attempt time). Falling closed would stop every job on the server while the AuthNZ database is unreachable from one process. Cost: in a process that never reads the database, or whose settings do not load, locked accounts' work runs, with a warning every 30 seconds; an account unlocked during an outage stays paused in a process that read it earlier.
- **Cache key: `(AUTH_MODE, DATABASE_URL)`.** A change of `get_settings_generation()` (`core/AuthNZ/settings.py:1632`) acts as `invalidate()`: the next read refreshes, the last set is kept meanwhile, and no claim is held. The generation does change in production: an administrator's registration-settings update (`services/admin_registration_service.py:81`) and an AuthNZ pool reset (`core/AuthNZ/database.py:1906-1913`) call `reset_settings()`; with the generation in the key, each would restart the first-read hold and, during an outage, drop the set read earlier. `set_lock` calls `invalidate()` after its write. Administrator deactivation, reactivation and every unlock apply within 30 seconds. Single-user mode returns the empty set with no query (lock is not offered there and the single user is always active).
- **Who counts as blocked:** `SELECT id FROM users WHERE security_locked_at IS NOT NULL OR NOT COALESCE(is_active, FALSE)`, the same text on both backends (SQLite accepts `FALSE` since 3.23). A NULL `is_active` counts as inactive, as sign-in refuses `not user.get("is_active")`. No index: a full scan of `users` once per 30 seconds per process (about 10 ms at 100,000 users).
- **The id list reaches SQL as one parameter.** SQLite: `AND (owner_user_id IS NULL OR owner_user_id NOT IN (SELECT value FROM json_each(?)))` with a JSON array of strings, the form `_candidate_sql` already uses for `job_types` (`core/Jobs/operations/sqlite/lifecycle.py:180-182`). PostgreSQL: `AND (owner_user_id IS NULL OR NOT (owner_user_id = ANY(%s)))` with a `list[str]`, as for `job_types` (`.../postgres/lifecycle.py:458-460`). No parameter-count limit; the JSON text is bounded by `SQLITE_MAX_LENGTH` (10^9 bytes, about 90 million ids). The clause is added only when the tuple is not empty. `IS NULL OR` is required: `NOT IN` and `NOT = ANY` drop NULL owners. Alternative: `IN (?, ?, ...)`. Cost: SQLite refuses more than 32,766 parameters. The blocked set includes every deactivated account ever; Task 6 times one claim with 10,000 blocked ids on each backend.
- **Owner values are compared as exact decimal strings in the SQL.** `owner_user_id` is `TEXT` on both backends (`core/Jobs/migrations.py:358`, `core/Jobs/pg_migrations.py:245`) and is stored unnormalized (`core/Jobs/manager.py:3161-3195`). Most producers pass `str(user_id)`; reminders, scheduled tasks and reading digests pass an int, which SQLite stores as `'5'`. Never paused by the claim: NULL, `''` (`api/v1/endpoints/audio/audiobooks.py:761`), `'None'` (`services/audio_jobs_worker.py:138`), `'system'` (`api/v1/endpoints/privileges.py:446`), padded values, Slack ids, Discord snowflakes. A raw chat platform id equal to a blocked user's decimal id is paused, the rule `locked_actor_error` applies (`api/v1/utils/chatops/policy.py:329`). Producers and handlers use `owner_blocked()`, which strips whitespace. No consumer claims the Jobs domains `slack`, `discord` and `telegram` (only producers exist, and every `acquire_next_job` caller in the app uses a fixed domain); the filter applies if one is added.
- **No fairness change in the claim.** Fair share runs at admission (`_prepare_job_admission`, `core/Jobs/manager.py:3731-3758`); the claim orders by priority, time and id and the exclusion is in `WHERE`, so a blocked owner's job at the head of a queue is skipped, not waited on. `AUDIO_JOBS_OWNER_STRICT` (`services/audio_jobs_worker.py:276-356`, off by default) falls back to an unscoped claim when the chosen owner's claim returns nothing. Cost: each claim walks past the blocked owner's queued rows ahead of it.
- **Producers skipped at the fire:** workflow and ACP schedules and scheduled-task automations (named by the design); companion reflections (one job per cadence slot per user, `services/companion_reflection_scheduler.py:104`) and claims review metrics (one job per owner per interval slot, `core/Claims_Extraction/claims_jobs.py:306-320`; in local mode it runs inline, `services/claims_review_metrics_scheduler.py:324-334`), because a deactivated user would otherwise queue one per slot forever. Left to the claim filter, each holds one queued slot: reminders (`services/reminders_scheduler.py:322-329`), reading digests (`services/reading_digest_scheduler.py:257-264`), connector syncs (`services/connectors_sync_scheduler.py:135`), ingestion sources (`services/ingestion_sources_scheduler.py:76`), recurring questions (`services/scheduled_task_recurring_question_service.py:531-540` refuses a second run while one is queued). That slot runs on unlock.
- **Handlers skip by payload and close what waits on them.** The core Scheduler's `tasks` table has no user column (`core/Scheduler/backends/sqlite_backend.py:152-215`); handlers read `payload["user_id"]`. A skipped enrichment, briefing delivery or audio-briefing workflow would otherwise leave its watchlist record pending forever, so the handler records it as failed with code `owner_blocked` through new public helpers next to the code that owns those records, and finalizes the delivery and audio attempts as `failed`, so a later delivery or generation claims a new attempt. Nothing retries them on unlock.
- **Dead-letter rows are rescheduled, not skipped in place.** `workflow_webhook_dlq` rows carry `tenant_id` and `run_id`, not a user (`services/workflows_webhook_dlq_service.py:256-259`); the owner is the run's `user_id`. A blocked owner's row gets `next_attempt_at = now + interval` with `attempts` unchanged, so it neither spends an attempt nor fills every batch. The meetings loop skips a blocked user's database before its claim (`services/meetings_webhook_dlq_service.py:157-171`).
- **Tests reset the cache.** An autouse fixture in `tests/conftest.py` calls `blocked_owners.reset()` before each test, so no test sees a set read by an earlier one, and, since `reset()` bumps the reset counter, no refresh an earlier test left running can store into the next.

## Global Constraints

- **Worktree and base.** Branch `feat/account-lock-background-pause`, created from `origin/dev` at `3d95d14ce8` (PR #3703 merged on 2026-11-29). It is checked out in the worktree `/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/account-lock-webui` (the executing session is confined to that worktree, so no second one was created; the directory name is the earlier PR's). Work only there. The first commit adds this file as `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md`. One PR against `dev`. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **Re-verify every cited line at branch time.** Anchors were read at `112bc78457` (branch `fix/account-lock-followups`). Cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`.
- **Tests run one pytest process at a time** through `run_py <id> <files...>`, which means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/abp-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/abp-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/abp-<id>` when the run ends. `tests/lint` runs always carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. Every implementer brief carries this rule.
- **PostgreSQL.** AuthNZ tests use `isolated_test_environment` (`tests/AuthNZ/conftest.py:665`) through `test_account_lock_postgres.py`'s `lock_db`, which re-runs the SQLite module's `lock_db` tests it imports. Jobs tests use `jobs_pg_dsn` (`tests/Jobs/conftest.py:141`) and carry the `pg_jobs` marker, which `tests/conftest.py:699-716` skips unless `RUN_JOBS=1`: run them as `RUN_JOBS=1 run_py ...`. All against the local Docker container. A skipped PostgreSQL test is reported, never counted as passed; `test_account_lock_postgres.py` allows no skips, so its runs (Task 1 Step 4, Task 6 Step 4) and the full verification's Jobs run set `TLDW_TEST_POSTGRES_REQUIRED=1`, under which an unreachable PostgreSQL fails the run instead of skipping it (`tests/AuthNZ/conftest.py:677-683`, `tests/_plugins/postgres.py:181-187`).
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106, 2026-11-28).** The local runs are the test evidence, and the PR body says so and lists each run with its pass and skip counts.
- **Shards.** No new test file; every test goes into an existing file. Run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` before the PR. It already fails at `3d95d14ce8` for two files of TASK-15695, `tests/Watchlists/test_feed_discovery.py` and `tests/Watchlists/test_item_published_order.py` (`new_uncovered=2`): a base-branch failure, recorded as such in the PR body. This PR adds no test file, so `new_uncovered` must not grow beyond those two.
- **AuthNZ coverage job budget.** The required job runs `tests/AuthNZ_SQLite` at about 38 of 45 minutes (about 6.5 s per test). This PR adds 12 tests there (about 80 s).
- **No test in this plan opens a database under the repository's `Databases/` directory.** Every test points its stores at `tmp_path` (the AuthNZ database through `lock_db`, Jobs through `JobManager(tmp_path / ...)`, the scheduler through `WORKFLOWS_SCHEDULER_SQLITE_PATH`). Outside them, any existing multi-user test now reads the AuthNZ database at `DATABASE_URL` wherever a numeric owner is checked or a claim runs on an event loop; one left on the default `sqlite:///./Databases/users.db` opens the repository's `Databases/users.db` read-only (`mode=ro` creates nothing; a missing file only logs the fail-open warning). Task 6 Step 4 greps the run logs for that warning.
- **Gates that fail and the room each has:**
  - `tests/lint/test_function_size_ratchet.py` (300 lines, or the baseline ceiling): `acquire_next_job` 235, `run_workflows_webhook_dlq_worker` 175, `workflow_run` 156, `run_meetings_webhook_dlq_worker` 115, `_run_schedule` 99, `_update_run_status_guarded` 62. `WorkflowEngine._start_run_impl` is at its ceiling (528 of 528) and `_continue_run_impl` has 14 lines of room (412 of 426): no line is added to either.
  - `tests/lint/test_layering_contract.py`: new edges `core.Jobs`, `core.Scheduler`, `core.Workflows` and `services` to `core.AuthNZ` are same-layer or downward and not sibling-banned.
  - `tests/lint/test_scope_predicate_ratchet.py`: the new clause is guarded by `if command.excluded_owner_ids:`, not by a truthiness test on `owner_user_id`, `user_id` or `owner_id`.
  - `tests/lint/test_service_singleton_ratchet.py`: no `global` statement; the cache is a module-level object whose attributes change.
  - `tests/lint/test_env_read_ratchet.py`: no new environment read; 30 seconds and 2 seconds are module constants.
  - `tests/lint/test_noncritical_exception_tuples.py`: no `BaseException` member in any tuple. `blocked_owners` has exactly two `except Exception` boundaries (`_current_key()`, the key read; `_refresh`, the read), each with its `# noqa: BLE001` reason.
  - Ruff, `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/ruff check <files>`, in each task's Step 4 on the files it touched and in Task 6 on every file of the PR. Ruff's `BLE001` is what checks each `except Exception` for its `# noqa: BLE001` reason, and a new file is not grandfathered (`pyproject.toml:724`, `:765-766`); `test_noncritical_exception_tuples.py` only scans `*_NONCRITICAL_EXCEPTIONS` tuples (`:101-132`). A task adds no finding: at `3d95d14ce8` the plan's app files already carry 8 (`I001`, `F401`, `SIM103`) and its test files 34, so run it on the task's files before the first edit and compare.
  - `tests/lint/test_endpoint_monkeypatch_ratchet.py`, `test_no_raw_sql_in_endpoints.py`: no endpoint module is touched.
  - Test quality: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce`. It flags (`Helper_Scripts/ci/test_quality_triage.py:287-447`): an assignment `obj.attr = _TestClass(...)` of a class defined in the test module (`stub_injection`, one is enough); `dependency_overrides[...]` set to such a class; four or more `patch`/`monkeypatch`/`Mock` calls in one test of an integration-marked file (`mock_density`); asserts inside a test-defined class, or a test whose only asserts compare a list its own nested function appended to (`tautology_suspect`). So: patch with `monkeypatch.setattr` and plain functions; set attributes with `monkeypatch.setattr(obj, "attr", value)`, never `obj.attr = Stub()`; every test asserts a stored effect or a return value besides any call list.
  - OpenAPI: no schema change; `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` passes.
  - `git diff --check` is clean; no trailing whitespace in any committed file, this plan included.
  - Docs mirror: an edit under `Docs/ADR` or `Docs/API-related` needs `bash Helper_Scripts/refresh_docs_published.sh` and its `Docs/Published` diff in the same commit. `Docs/Design` is not mirrored (`Helper_Scripts/refresh_docs_published.sh:137-169`), so in this PR only the ADR 104 edit has a `Docs/Published` diff.
- **No migration.** No column or index is added, so there is no SQLite migration number, no PostgreSQL ensure step, no serving-catalog entry and no CHANGELOG "Before upgrading" note.
- No new dependency, setting or environment variable. Use loguru; log user ids, never tokens, addresses or schedule inputs.
- **Each task** ends with tests that fail before its change and pass after, then a commit whose message cites `TASK-15851` and ends with the `Co-Authored-By` trailer from the executing session's attribution reminder (second `-m`).
- **Backlog:** create and edit only with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task ...`, explicit ids taken by the coordinator at execution time; stage with `git add -A backlog/tasks`.
- **Before merge:** the Change summary is waived by the owner for this PR (2026-11-23, session-feature PRs; record it in the PR body). A clean-subagent `/superpowers:requesting-code-review` with its outcome posted on the PR; merge only when CLEAN.
- A lookup failure never stops everyone's background work (it falls open) and never un-pauses a locked account without a warning log line.

## Review Focus

1. **Jobs nobody owns, or owned by something that is not a user id, while someone is blocked.** Without `IS NULL OR` every ownerless admin job would stop. Task 2 `test_acquire_skips_a_blocked_owner_and_keeps_ownerless_jobs` (SQLite and PostgreSQL).
2. **A process that cannot read the AuthNZ database, or whose settings do not load:** other owners' work goes on, a warning is logged, a set read earlier is kept, and nothing raises into the claim. Task 1 `test_first_lookup_failure_pauses_nothing_and_logs`, `test_lookup_failure_keeps_the_last_set_and_logs`, `test_settings_that_do_not_load_pause_nothing_and_log`.
3. **The read on the API's event loop:** it never runs on the loop thread; claims wait for the first read for at most 5 seconds, then go on; a late read still applies. Task 1 `test_on_the_event_loop_the_read_runs_in_a_background_thread`, `test_a_hung_first_read_stops_holding_claims_after_its_deadline`, `test_a_late_first_read_applies_when_it_finishes`; Task 2 `test_claim_claims_nothing_while_the_first_read_is_pending`.
4. **Unlock:** queued jobs run with no retry spent, and a fire that was due while blocked does not run late. Task 2 `test_job_of_an_unblocked_owner_is_claimed_with_its_retry_count_kept`; Task 3 `test_schedule_due_while_blocked_is_skipped_and_records_the_next_run`.
5. **A run blocked in the middle:** it stops after one more step and ends `cancelled`/`owner_blocked`, also when that step is the last. Task 5 `test_run_blocked_at_its_last_step_ends_cancelled_owner_blocked`, `test_run_blocked_at_a_middle_step_never_starts_the_next`.

## Files

Create: `core/AuthNZ/blocked_owners.py`.

Modify (app): `core/AuthNZ/repos/users_repo.py`, `core/AuthNZ/account_lock.py`, `core/Utils/jobs_operation_contracts.py`, `core/Jobs/operations/sqlite/lifecycle.py`, `core/Jobs/operations/postgres/lifecycle.py`, `core/Jobs/manager.py`, `services/workflows_scheduler.py`, `services/scheduled_task_automation_scheduler.py`, `services/companion_reflection_scheduler.py`, `services/claims_review_metrics_scheduler.py`, `core/Scheduler/handlers/workflows.py`, `core/Scheduler/handlers/watchlists.py`, `core/Scheduler/handlers/acp.py`, `core/Watchlists/briefing_delivery.py`, `core/Watchlists/output_enrichment_handler.py`, `services/workflows_webhook_dlq_service.py`, `services/meetings_webhook_dlq_service.py`, `core/Workflows/engine.py`.

Modify (tests): `tests/conftest.py`, `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/Jobs/test_jobs_acquire_operations_sqlite.py`, `tests/Jobs/test_jobs_acquire_operations_postgres.py`, `tests/Workflows/test_workflows_scheduler.py`, `tests/Notifications/test_automation_definition_feed.py`, `tests/Personalization/test_companion_reflection_scheduler.py`, `tests/Claims/test_claims_review_metrics_jobs_scheduler.py`, `tests/Workflows/test_scheduled_workflow_execution.py`, `tests/Watchlists/test_watchlists_scheduler_handler.py`, `tests/Agent_Client_Protocol/test_acp_run_handler.py`, `tests/Workflows/test_webhook_dlq_worker.py`, `tests/Meetings/test_meetings_webhook_dlq_worker.py`, `tests/Workflows/test_engine_idempotent_lifecycle.py`.

Modify (records, Task 6): `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `CHANGELOG.md`, `Docs/Published/ADR/104-account-security-lock.md`, `backlog/tasks/`; and, only if PR 3b (#3712) has merged into `dev` first (Task 6 Step 5), `apps/packages/ui/src/assets/locale/en/settings.json`, `AccountLockControl.tsx` and its test.

---

### Task 1: The blocked-owner helper and its cache (both backends)

**Files:**
- Create: `core/AuthNZ/blocked_owners.py`
- Modify: `core/AuthNZ/repos/users_repo.py` (a module-level function after the class), `core/AuthNZ/account_lock.py:184-191` (`set_lock`), `tests/conftest.py` (autouse fixture)
- Test: `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`; add the five test names Step 1 lists to the import list of `tests/AuthNZ/integration/test_account_lock_postgres.py:23-55`

**Interfaces:**
- Produces, in `users_repo.py`: `def read_blocked_user_ids_sync(database_url: str, *, auth_mode: str, timeout_seconds: float) -> frozenset[int]` running the SQL in "Decisions the plan makes". PostgreSQL when `settings._database_url_is_postgres(database_url)`: `psycopg.connect(database_url, connect_timeout=int(timeout_seconds), options=f"-c statement_timeout={int(timeout_seconds * 1000)}")`, imported inside the branch. SQLite: `path = startup_integrity._resolve_authnz_sqlite_path(database_url=..., auth_mode=...)`, which returns `Path | None` and never raises (`core/AuthNZ/startup_integrity.py:27-42`); `if path is None or not path.exists(): raise FileNotFoundError(...)` (a failure, not an empty set; a missing file opened `mode=ro` would raise `sqlite3.OperationalError`); then `with contextlib.closing(sqlite3.connect(startup_integrity._sqlite_ro_uri(path), uri=True, timeout=timeout_seconds)) as conn:`. A bare `with sqlite3.connect(...)`, as at `startup_integrity.py:59`, commits but does not close, and would leak one handle per refresh.
- Produces, in `core/AuthNZ/blocked_owners.py` (PR 4b uses these names):
  - `BLOCKED_OWNER_CACHE_SECONDS = 30.0`, `LOOKUP_TIMEOUT_SECONDS = 2.0`, `READ_DEADLINE_SECONDS = 2 * LOOKUP_TIMEOUT_SECONDS + 1.0` (5 seconds), `OWNER_BLOCKED_REASON = "owner_blocked"`, `REFRESH_THREAD_NAME = "blocked-owners-refresh"`, and the clock `_monotonic = time.monotonic`. The code reads `BLOCKED_OWNER_CACHE_SECONDS`, `READ_DEADLINE_SECONDS` and `_monotonic` as module globals at each use, never through a default argument or a local copy, so tests patch them with `monkeypatch.setattr(blocked_owners, ...)`.
  - `PAUSE_EXEMPT_JOB_DOMAINS: frozenset[str] = frozenset({"admin_backups", "maintenance", "byok", "privilege_maps"})` (owner decision, 2026-11-28)
  - `def _current_key() -> tuple[str, str, int] | None`: `(AUTH_MODE, DATABASE_URL, get_settings_generation())` from `get_settings()`, inside its own `except Exception as exc:  # noqa: BLE001 - the background pause fails open`. On failure it logs `"Background pause off: settings could not be read ({}); work of locked or deactivated accounts may run"` with `type(exc).__name__`, at most once per 30 seconds, and returns None. The cache key is `(AUTH_MODE, DATABASE_URL)`; a generation different from the one stored with the snapshot acts as `invalidate()` (the last set is kept and no claim is held).
  - `def blocked_owner_ids() -> frozenset[int]`: the current snapshot; empty while none has been read, in single-user mode (no read is ever made) and while `_current_key()` returns None. The mode is checked here and in `blocked_owner_keys()`, never in `owner_blocked`.
  - `def blocked_owner_keys() -> tuple[str, ...] | None`: the same ids as `tuple(sorted(str(i) for i in ids))` (a string sort, not a numeric one), built once per refresh; `None` only on an event-loop thread while the first read for the current key has not finished and started less than `READ_DEADLINE_SECONDS` ago; after that deadline `()` and one warning per key (`"Background pause not applied yet: no read of blocked owners finished within {} s; claiming with nothing blocked"`), until a read finishes. It returns `()` at once, on the loop and off it, in single-user mode, because no read is ever made (a `None` there would make every single-user worker's first claim back off), and while `_current_key()` returns None (a `None` there would make a process whose settings do not load claim nothing, silently).
  - Refreshes run in `threading.Thread(..., name=REFRESH_THREAD_NAME, daemon=True)`. A running refresh older than `READ_DEADLINE_SECONDS` counts as abandoned: the next read due starts another. Each refresh carries a token `(started_at, key, reset_count)`, `started_at` from `_monotonic()`. It stores its result only while its key and reset count still match the state and no refresh that started later has stored a result, and it clears the running-refresh mark only while the mark is still its own token. `reset()` and `_after_fork_in_child()` bump the reset count, so a refresh started before either never stores.
  - `def _after_fork_in_child() -> None`, registered at import under `if hasattr(os, "register_at_fork"):` with `os.register_at_fork(after_in_child=_after_fork_in_child)` (Windows has no `register_at_fork`, and every claim imports this module; the guard is the one at `core/Web_Scraping/safe_regex.py:74-75`): a new `threading.Lock` and `threading.Condition`, the running-refresh mark cleared, the reset count bumped, the snapshot marked stale.
  - Single flight off the loop too: a caller off the loop that finds a refresh already running waits on the state's `threading.Condition` (notified when a refresh ends) at most `READ_DEADLINE_SECONDS`, then uses the current snapshot.
  - `def is_blocked(ids: frozenset[int], user_id: object) -> bool`: `str(user_id).strip()`, then `isascii() and isdigit()` and within 1..2,147,483,647, then membership in `ids`; anything else is False. Task 3's loops read the set once and call this for each user, so the id parsing is written once.
  - `def owner_blocked(user_id: object) -> bool`: `is_blocked(blocked_owner_ids(), user_id)`, with `blocked_owner_ids` looked up through the module, so tests patch `blocked_owners.blocked_owner_ids`. It consults nothing else and has no mode check of its own: Tasks 3 to 5 run under `AUTH_MODE=single_user` (`tests/conftest.py:53`) and patch only `blocked_owner_ids`.
  - `async def owner_blocked_async(user_id: object) -> bool`: `await asyncio.to_thread(owner_blocked, user_id)`, so a due read runs off the loop.
  - `def invalidate() -> None`: the next read refreshes; the last snapshot is kept for the fallback.
  - `def reset() -> None`: drops the snapshot entirely and bumps the reset count (tests and configuration reloads).
- `blocked_owners` calls `users_repo.read_blocked_user_ids_sync` and `get_settings` through module attributes (`users_repo.read_blocked_user_ids_sync(...)`, and a module-level `get_settings` name), so `monkeypatch.setattr(users_repo, ...)` and `monkeypatch.setattr(blocked_owners, "get_settings", ...)` take effect.

**Decisions:**
- State is one module-level instance of a small class, never a `global`: `key`, `generation`, `ids`, `keys`, `fetched_at`, `last_attempt_at` (a failed refresh retries 30 seconds after it), `first_read_started_at`, `stored_started_at` (the start time of the refresh whose result is stored), `refreshing` (the running refresh's token, or None), `reset_count`, `deadline_warned`, `key_warned_at`, a `threading.Lock` and a `threading.Condition` on it. Times come from `_monotonic()`.
- Warnings: the key-read warning in Interfaces; first refresh failure for a key `"Background pause off: blocked owners could not be read ({}); work of locked or deactivated accounts may run"`; later failure `"Blocked owners not refreshed ({}); keeping {} known id(s)"`, both with `type(exc).__name__`.
- `tests/conftest.py` gains `@pytest.fixture(autouse=True) def _reset_blocked_owner_cache():`, which imports `blocked_owners` inside the function (so collection does not import AuthNZ settings), calls `blocked_owners.reset()` and yields.

- [ ] **Step 1: Write the failing tests.** `test_account_lock_schema_sqlite.py` has none of these imports yet (`:7-46`). Add `import threading`, `from loguru import logger`, `blocked_owners` to `from tldw_Server_API.app.core.AuthNZ import account_lock, api_key_audit, migrations`, `from tldw_Server_API.app.core.AuthNZ.blocked_owners import blocked_owner_ids, blocked_owner_keys, owner_blocked_async`, `from tldw_Server_API.app.core.AuthNZ.repos import users_repo` and `from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import lock_user, unlock_user` (`lock_user` goes through `set_lock`, `:14-22`).

```python
# test_account_lock_schema_sqlite.py. The first five tests run on PostgreSQL too: add
# test_blocked_owner_ids_lists_locked_and_deactivated_users, test_unlock_is_seen_after_the_next_read,
# test_owner_blocked_reads_ids_given_as_int_or_digit_string, test_lookup_failure_keeps_the_last_set_and_logs and
# test_on_the_event_loop_the_read_runs_in_a_background_thread to the import list of test_account_lock_postgres.py.
# The other seven stay SQLite-only: they exercise a first read that fails, the settings, the mode, the deadline and
# the fork, none of which depends on the backend. No test sleeps or polls: they replace the clock and join threads.
def _down(*_args, **_kwargs):
    raise OSError("down")

def _warnings():
    found = []
    return found, logger.add(lambda m: found.append(str(m)), level="WARNING")

def _refresh_threads():
    return [t for t in threading.enumerate() if t.name == blocked_owners.REFRESH_THREAD_NAME]

def _join_refreshes(skip=None):
    """Wait for every refresh thread except ``skip``; no test leaves one running."""
    for thread in _refresh_threads():
        if thread is not skip:
            thread.join(5)

def _fake_clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(blocked_owners, "_monotonic", lambda: now[0])
    return now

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
    blocked_owners.reset()  # on PostgreSQL the app's lifespan (tests/AuthNZ/conftest.py:1404) may have read already
    assert blocked_owner_keys() is None  # the first read for this key, asked on the loop
    _join_refreshes()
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
        assert blocked_owner_keys() == ()  # on the loop: never None, so a claim is not held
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

def _hung_reader(release: threading.Event, then):
    def _read(*args, **kwargs):
        release.wait(10)
        return then(*args, **kwargs)
    return _read

async def test_a_hung_first_read_stops_holding_claims_after_its_deadline(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, users_repo.read_blocked_user_ids_sync))
    found, sink = _warnings()
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        assert blocked_owner_keys() == () and blocked_owner_keys() == ()
    finally:
        release.set()
        _join_refreshes()
        logger.remove(sink)
    assert sum("Background pause not applied yet" in w for w in found) == 1

async def test_a_late_first_read_applies_when_it_finishes(lock_db, monkeypatch) -> None:
    # as above until blocked_owner_keys() == (); then release.set() and _join_refreshes(), and
    assert blocked_owner_keys() == (str(lock_db.user_id),)

async def test_a_refresh_after_a_hung_one_applies(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release, now = threading.Event(), _fake_clock(monkeypatch)
    real = users_repo.read_blocked_user_ids_sync
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    assert blocked_owner_keys() is None
    [hung] = _refresh_threads()
    try:
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", real)
        assert blocked_owner_keys() == ()  # past the deadline: the hung refresh is abandoned and a second one starts
        _join_refreshes(skip=hung)
        assert blocked_owner_keys() == (str(lock_db.user_id),)  # the second refresh stored while the first hangs
    finally:
        release.set()
        hung.join(5)
    assert blocked_owner_keys() == (str(lock_db.user_id),)  # the hung refresh's late frozenset() was dropped

async def test_a_forked_child_starts_its_own_refresh(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release = threading.Event()
    real = users_repo.read_blocked_user_ids_sync
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    assert blocked_owner_keys() is None  # a refresh is now running in a thread the "child" will not have
    [parent] = _refresh_threads()
    try:
        blocked_owners._after_fork_in_child()
        monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", real)
        blocked_owner_keys()  # the parent's mark is gone, so this starts the child's own refresh
        _join_refreshes(skip=parent)
        assert blocked_owner_keys() == (str(lock_db.user_id),)
    finally:
        release.set()
        parent.join(5)
    assert blocked_owner_keys() == (str(lock_db.user_id),)  # the parent's refresh, released late, stored nothing
```

The PostgreSQL `lock_db` (`test_account_lock_postgres.py:61-95`) proves the `psycopg` branch against the per-test database that `isolated_test_environment` put in `DATABASE_URL`. The autouse reset makes each test's first read a first read; on PostgreSQL the event-loop test resets again right before its first assert, because `isolated_test_environment` yields inside `with TestClient(app)`, whose lifespan runs in the same process. Every test that starts a hung refresh releases it and joins its thread before it returns.

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`. Expected: collection error, `ModuleNotFoundError: ... core.AuthNZ.blocked_owners`.
- [ ] **Step 3: Implement** the interfaces above. In `set_lock`, call `blocked_owners.invalidate()` after `set_security_lock` returned True.
- [ ] **Step 4: Run, expect PASS.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, then `TLDW_TEST_POSTGRES_REQUIRED=1 run_py t1pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`, then `run_py t1lint tldw_Server_API/tests/lint/test_service_singleton_ratchet.py tldw_Server_API/tests/lint/test_noncritical_exception_tuples.py tldw_Server_API/tests/lint/test_env_read_ratchet.py`, then `ruff check` on the files this task touched (Global Constraints). Expected: all pass, none skipped in the PostgreSQL file, no new ruff finding.
- [ ] **Step 5: Commit** `feat(authnz): one cached, non-blocking answer to whether an account's background work is paused (TASK-15851)`.

### Task 2: The Jobs claim skips blocked owners (both backends)

**Files:**
- Modify: `core/Utils/jobs_operation_contracts.py:1379-1404` (`AcquireJobCommand`), `core/Jobs/operations/sqlite/lifecycle.py:152-215` (`_candidate_sql`), `core/Jobs/operations/postgres/lifecycle.py:445-462` (`_candidate_sql`), `core/Jobs/manager.py:6960-7118` (`acquire_next_job`)
- Test: `tests/Jobs/test_jobs_acquire_operations_sqlite.py`, `tests/Jobs/test_jobs_acquire_operations_postgres.py`

**Interfaces:**
- Consumes: `blocked_owners.blocked_owner_keys() -> tuple[str, ...] | None`, `blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS` (Task 1).
- Produces: `AcquireJobCommand.excluded_owner_ids: tuple[str, ...] = ()`. The SQL clauses in "Decisions the plan makes", appended after the job-type clause and before the order clause when the tuple is not empty; its parameter follows the job-type parameters, so the single-update forms (`WHERE id IN (<candidate>)` on SQLite, the `WITH picked` CTE on PostgreSQL) bind it in order.
- Produces: in `acquire_next_job`, before `conn = self._connect()`: `excluded = () if domain in blocked_owners.PAUSE_EXEMPT_JOB_DOMAINS else blocked_owners.blocked_owner_keys()`; `if excluded is None: return None` (debug log); pass `excluded_owner_ids=excluded` to both commands. Import `blocked_owners` inside the function. At most 7 added lines (the import, the assignment, the `if`, the debug log, the `return` and the two keyword arguments; room 65, 235 of 300).

- [ ] **Step 1: Write the failing tests.** SQLite file, lifecycle level (`_command` gains `excluded_owner_ids: tuple[str, ...] = ()`, in both files). The manager tests add the `manager` fixture below and the imports `from tldw_Server_API.app.core.Jobs.manager import JobManager`, `from tldw_Server_API.app.core.AuthNZ import blocked_owners` and `from tldw_Server_API.app.core.AuthNZ.blocked_owners import PAUSE_EXEMPT_JOB_DOMAINS`:

```python
def test_acquire_skips_a_blocked_owner_and_keeps_ownerless_jobs(conn) -> None:
    blocked = _insert_job(conn, uuid="blocked", owner_user_id="7", created_at="2026-01-01 00:00:00")
    nobody = _insert_job(conn, uuid="nobody", owner_user_id=None, created_at="2026-01-01 00:00:01")
    system = _insert_job(conn, uuid="system", owner_user_id="system", created_at="2026-01-01 00:00:02")
    ids = [acquire_job(conn, command=_command(lease_id=f"l{i}", excluded_owner_ids=("7",)), counters_enabled=False, now=NOW).row["id"] for i in range(2)]
    assert ids == [nobody, system]
    third = acquire_job(conn, command=_command(lease_id="l2", excluded_owner_ids=("7",)), counters_enabled=False, now=NOW)
    assert third.no_transition_reason is NoTransitionReason.NO_ELIGIBLE_JOB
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

def test_claim_claims_nothing_while_the_first_read_is_pending(manager, monkeypatch) -> None:
    job = _work(manager, "8")
    monkeypatch.setattr(blocked_owners, "blocked_owner_keys", lambda: None)
    assert _claim(manager) is None
    assert manager.get_job(job["id"])["status"] == "queued"
```

PostgreSQL file: the same cases with the `_pg` suffix against its `manager` and `conn` fixtures (`test_jobs_acquire_operations_postgres.py:28-42`), which cannot be literally the same tests. They arrange rows with its `_create_job` helper (`:45-60`), which takes `owner_user_id` (pass `None` and `"system"` where the SQLite test inserts them) and no `created_at`, so rows sort by `NOW()` and then id: create them in the order the SQLite test dates them. They call `acquire_job(conn, manager._pg_cursor, command=..., counters_enabled=False, now=NOW)` (`:105-111`) and read `status` and `retry_count` with a `%s` query through `manager._pg_cursor` (as `_execute` opens it, `:63-69`). The int-owner test there is the first proof that an int bind is stored as `'7'` on PostgreSQL.

- [ ] **Step 2: Run, expect FAIL.** `run_py t2 tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py`. Expected: `TypeError: AcquireJobCommand.__init__() got an unexpected keyword argument 'excluded_owner_ids'`; the manager tests claim the blocked job. `test_administrator_domains_of_a_blocked_owner_still_run` is a guard test: it passes before the change and must still pass after it.
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run, expect PASS.** `run_py t2 tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py tldw_Server_API/tests/Jobs/test_jobs_acquire_ordering_sqlite.py`, then `RUN_JOBS=1 run_py t2pg tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_postgres.py tldw_Server_API/tests/Jobs/test_jobs_acquire_ordering_postgres.py`, then `run_py t2lint tldw_Server_API/tests/lint/test_scope_predicate_ratchet.py tldw_Server_API/tests/lint/test_function_size_ratchet.py tldw_Server_API/tests/lint/test_layering_contract.py`, then `ruff check` on the files this task touched (Global Constraints). Expected: all pass; the PostgreSQL run shows its tests passed, not skipped; no new ruff finding.
- [ ] **Step 5: Commit** `feat(jobs): the claim skips queued jobs of locked or deactivated owners (TASK-15851)`.

### Task 3: Scheduled fires of a blocked owner are skipped

**Files:**
- Modify: `services/workflows_scheduler.py:501-570` (`_run_acp_schedule`, after the `enabled` check, `:511-516`), `:572-670` (`_run_schedule`, after `owner_user_id = self._resolve_schedule_owner_id(...)` at `:599`, before `set_history(... "pending")` at `:601-605`), and a new module function `_next_run_iso` outside those ranges; `services/scheduled_task_automation_scheduler.py:538-547` (`_fire`, after `_agent_execution_ready`), `services/companion_reflection_scheduler.py:83-120` (`_enqueue_all_users`: the blocked set read before the user loop, the check at its top), `services/claims_review_metrics_scheduler.py:293-380` (`run_review_metrics_callback`: the blocked set read before the owner loop at `:320`, the check at its top, before the local-mode branch at `:324`, so it covers both modes; `run_claims_review_metrics_once`, `:250-285`, has no caller in the app and is left alone)
- Test: `tests/Workflows/test_workflows_scheduler.py`, `tests/Notifications/test_automation_definition_feed.py`, `tests/Personalization/test_companion_reflection_scheduler.py`, `tests/Claims/test_claims_review_metrics_jobs_scheduler.py`

**Interfaces:**
- Consumes: `owner_blocked_async`, `blocked_owner_ids`, `is_blocked` (Task 1).
- Produces: for a blocked owner, both workflow-scheduler fires call `db.set_history(schedule_id, last_status="skipped_owner_blocked", next_run_at=_next_run_iso(s))` inside a `try`/`except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS` that logs at DEBUG, as the sibling writes do (`:512-515`), and return. The ACP fire tests its `user_id` argument; `_run_schedule` tests the resolved `owner_user_id`, because its `user_id` argument is None when `services/admin_e2e_support_service.py:805` calls it. `def _next_run_iso(schedule: WorkflowSchedule) -> str | None` is the next-fire computation moved out of the `require_online` branch (`:614-619`), which calls it too; it catches `_WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS` and returns None, so an error there never reaches the branch's outer `except` (`:624`), which would log and go on to submit the run for an offline user. The `WORKFLOWS_SCHEDULER_TZ` read moves into it and is not copied (the env-read ratchet holds the file at 9 reads, `tests/lint/env_read_baseline.json:616`). `_fire` returns (its `_rearm_after` in `finally`, `:533-536`, arms the next slot). The companion loop and the claims metrics loop read `ids = await asyncio.to_thread(blocked_owners.blocked_owner_ids)` once before the loop (one thread hop per fire, not per user) and `continue` for `blocked_owners.is_blocked(ids, user_id)` with a DEBUG line naming the user id and `owner_blocked`.

- [ ] **Step 1: Write the failing tests.** Each of the four files imports `from tldw_Server_API.app.core.AuthNZ import blocked_owners`; the companion file also imports `COMPANION_REFLECTION_DOMAIN` from `tldw_Server_API.app.core.Personalization.companion_reflection_jobs`.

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

# tests/Notifications/test_automation_definition_feed.py (model: test_due_slot_enqueues_job_once, :240; real Jobs
# rows, no _capture_jobs: the fixture already puts JOBS_DB_PATH under tmp_path, :62)
@pytest.mark.asyncio
async def test_due_slot_of_a_blocked_owner_enqueues_nothing(automation_scheduler_env, monkeypatch) -> None:
    user_id = 991
    definition = _create_definition(user_id, schedule={"kind": "cron", "cron": "* * * * *"})
    slot = _normalize_slot_to_utc_iso(datetime.now(timezone.utc).replace(second=0, microsecond=0))
    scheduler = _bare_scheduler(user_id)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({991}))
    await scheduler._run_definition_schedule(definition.id, user_id, slot)
    assert scheduler._jobs.list_jobs(domain=AUTOMATION_DOMAIN) == []
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    await scheduler._run_definition_schedule(definition.id, user_id, slot)  # the same slot, once unblocked
    assert len(scheduler._jobs.list_jobs(domain=AUTOMATION_DOMAIN)) == 1

# tests/Personalization/test_companion_reflection_scheduler.py (model: test_scheduler_skips_users_with_companion_reflections_disabled, :43)
@pytest.mark.asyncio
async def test_blocked_owner_gets_no_reflection_job(companion_scheduler_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))  # before the scheduler builds its JobManager
    _seed_profile("5")
    _seed_profile("6")
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({5}))
    scheduler = _CompanionReflectionScheduler()
    await scheduler._enqueue_all_users("daily")
    jobs = scheduler._jobs.list_jobs(domain=COMPANION_REFLECTION_DOMAIN)
    assert [job["owner_user_id"] for job in jobs] == ["6"]

# tests/Claims/test_claims_review_metrics_jobs_scheduler.py (model: test_callback_isolates_owner_failure_and_offloads_admission, :248)
async def test_blocked_owner_gets_no_review_metrics_job(monkeypatch) -> None:
    monkeypatch.setattr(service, "_iter_owner_ids", owners)  # yields "42" and "43"
    admitted = []
    def admit(**kwargs):
        admitted.append(kwargs["owner_user_id"])
        return AdmissionResult.applied(row={"id": 2})
    monkeypatch.setattr(service.claims_jobs, "enqueue_claims_review_metrics", admit)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({42}))
    result = await service.run_review_metrics_callback(config(), job_manager=object())
    assert result["accepted"] == 1 and admitted == ["43"]
```

The companion fixture sets no `JOBS_DB_PATH` (`test_companion_reflection_scheduler.py:19-35`), and `_CompanionReflectionScheduler()` builds `JobManager()` (`services/companion_reflection_scheduler.py:40`), which would otherwise open the repository's `Databases/jobs.db`.

- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/Workflows/test_workflows_scheduler.py tldw_Server_API/tests/Notifications/test_automation_definition_feed.py tldw_Server_API/tests/Personalization/test_companion_reflection_scheduler.py tldw_Server_API/tests/Claims/test_claims_review_metrics_jobs_scheduler.py`. Expected: the new tests fail with work submitted for the blocked owner.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The same command, plus `tldw_Server_API/tests/Services/test_claims_review_metrics_scheduler.py`, then `ruff check` on the files this task touched (Global Constraints); all pass, no new ruff finding.
- [ ] **Step 5: Commit** `feat(scheduler): skip, not catch up, fires of a locked or deactivated owner (TASK-15851)`.

### Task 4: Core Scheduler tasks and webhook retries of a blocked owner

**Files:**
- Modify: `core/Scheduler/handlers/workflows.py:42-92` (`workflow_run`, right after `metadata = raw_metadata or {}` at `:92`, before the quota check and run creation), `core/Scheduler/handlers/watchlists.py:49-133` (`watchlist_run` after its user-id check, `:57-63`; `watchlists_enrich_output` after its id checks, `:80-90`; `watchlists_deliver_briefing` between `:120` and `:121`, after its adapter lists are parsed, `:117-120`, and before `assert_audio_dependency_ready`, `:121-127`, which raises for a skipped audio dependency and would leave the records pending), `core/Scheduler/handlers/acp.py:48-60` (`acp_run`, after the missing-user check, `:52-59`), `core/Watchlists/output_enrichment_handler.py` (`_load_output_metadata`, extracted from `enrich_output`, `:200-218`, and the new function near `_update_enrichment_status`, `:343`), `core/Watchlists/briefing_delivery.py` (`_load_audio_attempt`, extracted from `record_audio_workflow_terminal`, `:593-603`, and two new functions near it, `:579`; add both new public functions to `__all__`), `services/workflows_webhook_dlq_service.py:1-19` (the `datetime` import) and `:247-260` (row loop, before the attempt write), `services/meetings_webhook_dlq_service.py:157-171` (target loop, before `claim_due_integration_dispatches`)
- Test: `tests/Workflows/test_scheduled_workflow_execution.py`, `tests/Watchlists/test_watchlists_scheduler_handler.py`, `tests/Agent_Client_Protocol/test_acp_run_handler.py`, `tests/Workflows/test_webhook_dlq_worker.py`, `tests/Meetings/test_meetings_webhook_dlq_worker.py`

**Interfaces:**
- Consumes: `owner_blocked_async`, `OWNER_BLOCKED_REASON` (Task 1).
- Produces: each handler returns `{"status": "skipped", "reason": "owner_blocked"}` for a blocked owner, before any quota, run, pipeline, runner, provider or network call (`workflow_run` has already built its database handle at `:58` and may have read a saved definition at `:75-84`).
- Produces, to close what a skip would leave pending:
  - `def mark_enrichment_skipped(*, output_id: int, user_id: int, reason: str) -> None` in `output_enrichment_handler.py`: loads the output's metadata through `_load_output_metadata(*, output_id: int, user_id: int) -> tuple[CollectionsDatabase, dict[str, Any]] | None`, the database open, output read and metadata decode that `enrich_output` does today (`:200-218`; the helper logs and returns None on either failure, and `enrich_output` calls it in place of those lines, so the load is written once), and calls `_update_enrichment_status(db, output_id, metadata, "failed", error=reason)`. End state: `enrichment_status == "failed"`, `enrichment_error == "owner_blocked"`; the output itself is kept unenriched.
  - `def record_delivery_skipped(*, user_id: int, occurrence_id: int, requested_adapters: set[str], reason: str) -> None` in `briefing_delivery.py`, on `WatchlistsDatabase.for_user(user_id)`. The adapters are `requested_adapters`, or, when it is empty (the handler passes `set()` when the payload names none, `core/Scheduler/handlers/watchlists.py:117-133`), every external adapter of the occurrence's delivery contract, `external_delivery_adapters(_json_object(occurrence.contract_json))` (`:55`), as `deliver_briefing_occurrence` resolves them (`:780-782`), so nothing stays pending. An adapter whose stage outcome is already `successful` or `unknown` is left alone, as `:810-853` do. For every other adapter the stage `deliver:<adapter>` becomes the terminal failed shape of `:941-949`: `{"status": "failed", "code": reason, "retryable": True, "finished_at": _utcnow_iso(), "outcome": "failed", "attempt_count": <the attempt's attempt>}`. Its latest attempt, `get_latest_briefing_attempt(occurrence_id=..., artifact_version=_artifact_version(stages), adapter=adapter)`, which `schedule_briefing_delivery` leaves `queued` (`:443-454`, `:495-509`), is closed with `finalize_briefing_attempt(int(attempt.id), expected_states={"intent", "queued"}, state="failed", stage_updates={f"deliver:{adapter}": stage}, configured_delivery_adapters=set(adapters), code=reason)`, as `:951-962` does. Only when no attempt exists is the stage written with `_save_stages(..., changed_stage=f"deliver:{adapter}")`, `attempt_count` then from `_attempt_count` of the old stage. An attempt left `queued` would be reused by the next delivery, which would get the same Scheduler task key, and idempotency would return the completed skipped task, so delivering again would silently do nothing (`Watchlists_DB.py:3409-3414`, `core/Scheduler/backends/sqlite_backend.py:287-293`). Both writes recompute the occurrence's aggregate delivery status from the configured adapters (`:209-221`, `Watchlists_DB.py:3637-3645`): all failed, or failed and not started, gives `failed`.
  - `def record_audio_workflow_skipped(*, user_id: int, metadata: Mapping[str, Any], reason: str) -> None` in `briefing_delivery.py`: loads the occurrence and attempt through `_load_audio_attempt(watchlists_db: Any, metadata: Mapping[str, Any]) -> tuple[Any, Any]`, the four-id parse (the same `audio_workflow_identity_missing` error) and the occurrence and attempt loads that `record_audio_workflow_terminal` does today (`:593-603`; it calls the helper in place of them and keeps its own identity comparisons), and calls `_persist_audio_terminal_failure(watchlists_db=..., occurrence=..., attempt=..., stages=_read_stages(occurrence), state="failed", code=reason, workflow_run_id="")`. That writes stage `attempt.requested_stage` (default `generate_audio`) as failed with `code`, `retryable` True and `attempt_count`, finalizes the attempt `failed` with `workflow_run_id` `""` stored on it (`Watchlists_DB.py:3612-3619`), and sets the occurrence's `artifact_status` to `failed`. It returns normally: a dependent Scheduler task runs only after a `completed` dependency (`core/Scheduler/backends/sqlite_backend.py:395-400`), so raising would leave the delivery task queued for good. Called by `workflow_run` when `metadata.get("source") == "watchlist_audio_briefing"`.
- Produces: the workflows DLQ loop reads `run = db.get_run(str(r.get("run_id") or ""))`; when the run exists and its `user_id` is blocked it calls `db.update_webhook_dlq_failure(dlq_id=dlq_id, last_error=r.get("last_error") or "", next_attempt_at_iso=(datetime.now(timezone.utc) + timedelta(seconds=interval)).isoformat(), attempts=attempts)` and continues. The module gains `from datetime import datetime, timedelta, timezone` (it has no such import at `:1-19`; the local `import datetime as _dt` at `:355` stays); SQLite's due check compares `datetime(next_attempt_at)` (`Workflows_DB.py:3596`), so an aware ISO string works. A row whose run is gone is delivered as today. The meetings loop `continue`s for a blocked `user_id`.

- [ ] **Step 1: Write the failing tests.** Every file imports `from tldw_Server_API.app.core.AuthNZ import blocked_owners`; add `json`, `CollectionsDatabase`, `WatchlistsDatabase` and `briefing_delivery` where a test uses them, and `from datetime import datetime, timezone` in the workflows DLQ file.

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

async def test_skipped_enrichment_ends_failed_owner_blocked(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    # oid = CollectionsDatabase.for_user(7).create_output_artifact(...).id, a real output (Collections_DB.py:5653; the
    # file's existing enrichment test fakes enrich_output and creates none, :34-58);
    # output_enrichment_handler.enrich_output patched to raise AssertionError; blocked {7}
    assert await watchlists_enrich_output({"output_id": oid, "user_id": 7}) == {"status": "skipped", "reason": "owner_blocked"}
    metadata = json.loads(CollectionsDatabase.for_user(7).get_output_artifact(oid).metadata_json)
    assert (metadata["enrichment_status"], metadata["enrichment_error"]) == ("failed", "owner_blocked")

async def test_skipped_delivery_ends_failed_owner_blocked(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    # real per-user stores for user 7 under tmp_path: WatchlistsDatabase.for_user(7).create_job and create_run (as
    # test_briefing_occurrences_db.py:31-46 does), create_or_get_briefing_occurrence (Watchlists_DB.py:3197) with an
    # email adapter in its contract, claim_briefing_attempt(adapter="email", ...) moved to queued, as
    # schedule_briefing_delivery leaves it (attempt_id); briefing_delivery.deliver_briefing_for_user patched to raise
    # AssertionError, so no mail is sent; blocked {7}
    payload = {"user_id": 7, "occurrence_id": occ, "requested_adapters": ["email"]}
    assert await watchlists_deliver_briefing(payload) == {"status": "skipped", "reason": "owner_blocked"}
    db = WatchlistsDatabase.for_user(7)
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(occ))["deliver:email"]
    assert (stage["status"], stage["code"], stage["retryable"]) == ("failed", "owner_blocked", True)
    assert db.get_briefing_attempt(attempt_id).state == "failed"  # so the next delivery claims a new attempt

# tests/Workflows/test_scheduled_workflow_execution.py (integration-marked: at most three patch calls in a test body)
async def test_workflow_run_skips_a_blocked_owner(owned_db, monkeypatch) -> None:
    # the file's workflow_run arrangement with user_id "7"; blocked {7}
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    # and the workflows database has no run for user "7"

async def test_skipped_audio_briefing_workflow_closes_its_attempt(owned_db, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    # real stores for user 7 arranged as in the delivery test, with an audio attempt (claim_briefing_attempt(adapter=
    # "audio", ...), moved to queued); payload: the file's workflow_run arrangement with user_id "7" and metadata
    # {"source": "watchlist_audio_briefing", "briefing_occurrence_id", "briefing_attempt_id", "watchlist_job_id",
    # "watchlist_run_id"} naming those rows; blocked {7}
    assert await handler.workflow_run(payload) == {"status": "skipped", "reason": "owner_blocked"}
    db = WatchlistsDatabase.for_user(7)
    attempt = db.get_briefing_attempt(attempt_id)
    stage = briefing_delivery._read_stages(db.get_briefing_occurrence(occ))[attempt.requested_stage or "generate_audio"]
    assert (attempt.state, stage["status"], stage["code"]) == ("failed", "failed", "owner_blocked")

# tests/Workflows/test_webhook_dlq_worker.py (integration-marked, triage baseline mock_density=3: the arrangement of
# test_dlq_worker_backoff_and_delivery, :43-81, moves into a fixture, so the test body has at most three patch calls)
@pytest.fixture
def dlq_env(monkeypatch, tmp_path):
    # db = WorkflowsDatabase(str(tmp_path / "wf.db")); the allowlist, interval and database patches of :55-81; a fake
    # afetch (a plain async function) that records each URL in urls, answers 200 and sets stop on the "8" URL
    return SimpleNamespace(db=db, stop=stop, urls=urls)

async def test_dlq_defers_a_blocked_owners_row_without_spending_an_attempt(dlq_env, monkeypatch) -> None:
    # runs "r7" of user "7" and "r8" of user "8" in dlq_env.db, one DLQ row each (attempts 0), URLs
    # https://post.test/hook-7 and https://post.test/hook-8; the "7" row is enqueued first, so it is fetched first
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    await asyncio.wait_for(dlq_mod.run_workflows_webhook_dlq_worker(dlq_env.stop), 5)  # ends on the "8" delivery
    assert dlq_env.urls == ["https://post.test/hook-8"]
    [row] = [r for r in dlq_env.db.list_webhook_dlq_all() if r["run_id"] == "r7"]
    assert int(row["attempts"]) == 0 and datetime.fromisoformat(row["next_attempt_at"]) > datetime.now(timezone.utc)

# tests/Meetings/test_meetings_webhook_dlq_worker.py (model: test_meetings_webhook_dlq_worker_retries_then_delivers, :14)
async def test_meetings_dlq_leaves_a_blocked_owners_dispatches_unclaimed(monkeypatch, tmp_path) -> None:
    # MEETINGS_WEBHOOK_DLQ_ENABLED=true (without it the worker returns at once, meetings_webhook_dlq_service.py:135-137);
    # two MeetingsDatabase files under tmp_path for users "7" and "8", one queued webhook dispatch each (dispatch7,
    # dispatch8), queued as the model queues it; discover_meetings_db_targets patched to return both targets, "7"
    # first; a fake afetch that records each URL in urls, answers 200 and sets stop_event on the "8" dispatch's URL;
    # blocked {7}
    await asyncio.wait_for(worker_mod.run_meetings_webhook_dlq_worker(stop_event), 5)  # ends on the "8" delivery
    assert urls == ["https://hooks.example.test/meeting-8"]
    first = db7.get_integration_dispatch(dispatch_id=int(dispatch7["id"]))
    assert int(first.get("attempts") or 0) == 0 and first.get("status") != "delivered"
```

Arrange HTTP and mail fakes with `monkeypatch.setattr` on the module function each file already patches; never assign a test-defined class instance to an attribute. The enrichment, delivery and audio tests use real per-user stores under `tmp_path`: the new helpers open `WatchlistsDatabase.for_user` and `CollectionsDatabase.for_user` themselves, and without `USER_DB_BASE_DIR` those stores land in the shared `/tmp/tldw_user_databases_test/<run_tag>` (`core/DB_Management/db_path_utils.py:466-480`). Do not copy the fake database classes of `tests/Watchlists/test_audio_output_delivery.py:19-91`: they assert inside a test-defined class (`tautology_suspect`). No new test ends a worker loop with a fixed sleep; each fake `afetch` sets the stop event.

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/Agent_Client_Protocol/test_acp_run_handler.py tldw_Server_API/tests/Watchlists/test_watchlists_scheduler_handler.py tldw_Server_API/tests/Workflows/test_scheduled_workflow_execution.py tldw_Server_API/tests/Workflows/test_webhook_dlq_worker.py tldw_Server_API/tests/Meetings/test_meetings_webhook_dlq_worker.py`. Expected: the acp test fails on a dict mismatch (today `acp_run` catches the `AssertionError` and returns it as `error="runner reached"`, `core/Scheduler/handlers/acp.py:115-124`); the others fail with work reached, records left pending, or a delivery to the blocked owner's URL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The same command, plus `tldw_Server_API/tests/Watchlists/test_audio_output_delivery.py`, then `ruff check` on the files this task touched (Global Constraints); all pass, no new ruff finding.
- [ ] **Step 5: Commit** `feat(scheduler): queued tasks and webhook retries of a locked or deactivated owner do nothing and close their records (TASK-15851)`.

### Task 5: A blocked owner's running workflow is cancelled at its next boundary

Built as option (c) of the still-open owner question 1, on the coordinator's advice; the coordinator confirms with the owner before dispatching this task. If the owner overrules: with (a), Step 3 instead makes the loop in `_wait_if_paused` also wait while `await owner_blocked_async(run.user_id)` (keeping the step-lease heartbeat), `cancel` and `_update_run_status_guarded` are not changed, and the tests assert that the wait returns once the owner is unblocked and that no step adapter ran meanwhile. With (b), add `WorkflowScheduler.release_admission(run_id: str) -> None` and `async def reacquire_admission(run_id: str) -> None` and call them around that wait; the tests also assert that another run of the tenant starts while the blocked one waits.

**Files:**
- Modify: `core/Workflows/engine.py:519-533` (`_wait_if_paused`), `:414-476` (`_update_run_status_guarded`), `:1676-1722` (`cancel`), `:1884-1892` (the human-timeout `run_failed` event)
- Test: `tests/Workflows/test_engine_idempotent_lifecycle.py`

**Interfaces:**
- Consumes: `owner_blocked_async`, `OWNER_BLOCKED_REASON` (Task 1).
- Produces: `def cancel(self, run_id: str, *, reason: str = "cancelled_by_user") -> str`: `status_reason=reason`, `self._append_cancel_acknowledged(run_id, reason=reason, source="control_run")` (`:1717`), and the `run_cancelled` event's `by` is `"user"` for the default reason, else the reason.
- Produces: `_update_run_status_guarded`, after it reads the current run (`:432-435`): when the stored status is `cancelled` and the target is `cancelled`, write nothing and return True (the stored `status_reason` stays; a write would re-run `update_run_status`, which sets `outputs_json` and `error` unconditionally and moves `ended_at` later, `Workflows_DB.py:2249-2257`); when the stored status is `cancelled` and the target is anything else, write nothing, append no event and return False. Every caller returns on False except the human-timeout path (`engine.py:1884-1892`), which appends `run_failed` whatever the update returned; change it to append only when the update returned True, so a cancel that lands while a human step's timeout task runs (after its cancel check at `:1855`) leaves no spurious `run_failed`. Whenever the call leaves the run `cancelled` (a write to `cancelled`, or the stored status already `cancelled`), every step run of the run still `running` in `self.db.list_step_runs(run_id=run_id)` is completed with `self.db.complete_step_run(step_run_id=..., status="cancelled")`, inside `contextlib.suppress(*_WF_NONCRITICAL_EXCEPTIONS)`, so a database error never raises into `cancel()` (the API route) or the engine: the top-of-step check (`:735-754`) runs after the next step's row was created `running` (`:712-725`). Each step writes its own completion after the sweep, and the run-status write comes after that (`:893`, `:972`, `:1006` before `:1036`), so the sweep never overwrites a finished step.
- Produces: in `_wait_if_paused`, after each `run = self.db.get_run(run_id)`: when `run` exists, `run.status` is one of `queued`, `running`, `paused`, `waiting_human` and `waiting_approval`, and `await owner_blocked_async(run.user_id)`, call `self.cancel(run_id, reason=OWNER_BLOCKED_REASON)`, log `"WorkflowEngine: run {} cancelled, owner {} is blocked"` at INFO only when it returned `"applied"`, and return. The first call in `start_run` (`:584`) comes before the duplicate-start check (`:585-606`): without the status test a `succeeded` or `failed` run would get a spurious `transition_rejected` event (`:491-499`), and an already-cancelled run a log line at every attempt. No line is added to `_start_run_impl` or `_continue_run_impl`.

- [ ] **Step 1: Write the failing tests** (model: `test_engine_step_own_cancelled_error.py:44-68`; the file's own `_create_run`, `:12-21`, makes empty runs of user `"user"`, so add `_create_owned_run` below). Steps 1 and 2 are `log` steps: they do not check `is_cancelled` (`adapters/control/flow.py:204-265`) and have 0 retries (`engine.py:1766`), so the last-step test reaches the refused `succeeded` at `:1036`. Other step types go through `monkeypatch.setattr(engine_mod, "get_adapter", ...)` with a plain function (model `test_engine_state_contracts.py:107`). Imports: `asyncio`, `from tldw_Server_API.app.core.AuthNZ import blocked_owners`, `from tldw_Server_API.app.core.Workflows import engine as engine_mod` and `RunMode` from `engine`. `get_events` returns dicts whose `payload_json` is already decoded (`Workflows_DB.py:2561-2574`, `:2593`); `list_step_runs` returns dicts keyed `"status"`, `"step_id"` and `"step_run_id"`, ordered by `started_at` (`:2703-2717`); `complete_step_run` is an unconditional UPDATE (`:2645-2664`). The Workflows SQLite connection is opened `check_same_thread=False` (`:554`), so `_block_from_step` may call `db.list_step_runs` from the `asyncio.to_thread` worker.

```python
def _create_owned_run(db, run_id, steps, user_id="7"):
    db.create_run(run_id=run_id, tenant_id="default", user_id=user_id, inputs={}, workflow_id=None,
                  definition_version=1, definition_snapshot={"name": run_id, "version": 1, "steps": steps})

def _log(step_id):
    return {"id": step_id, "type": "log", "config": {"message": step_id}}

def _block_from_step(db, run_id, n):
    """Blocked once the run has n step runs, i.e. at the attempt of step n."""
    return lambda: frozenset({7}) if len(db.list_step_runs(run_id=run_id)) >= n else frozenset()

async def test_queued_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    # db = WorkflowsDatabase(str(tmp_path / "wf.db")); engine = WorkflowEngine(db);
    # _create_owned_run(db, run_id, [_log("a")]); blocked {7}
    await engine.start_run(run_id, RunMode.SYNC)
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked") and db.list_step_runs(run_id=run_id) == []

async def test_run_blocked_at_its_last_step_ends_cancelled_owner_blocked(tmp_path, monkeypatch):
    # _create_owned_run(db, run_id, [_log("a"), _log("b")])
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))
    await engine.start_run(run_id, RunMode.SYNC)
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")  # not failed/invariant_violation
    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 2 and "running" not in [r["status"] for r in rows]  # step 2's adapter ran once
    acks = db.get_events(run_id, types=["cancel_acknowledged"])
    assert acks[0]["payload_json"]["reason"] == "owner_blocked"  # a later ack may carry the default reason (Known limits)

async def test_run_blocked_at_a_middle_step_never_starts_the_next(tmp_path, monkeypatch):
    # _create_owned_run(db, run_id, [_log("a"), _log("b"), {"id": "c", "type": "summarize", "config": {}}]), with
    # get_adapter patched so that "summarize" raises AssertionError; blocked from step 2: step 2's adapter runs once,
    # and step 3's row is created running before the top-of-step check stops the run (engine.py:712-725, :735-754)
    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 3 and "running" not in [r["status"] for r in rows]
    # step 3's adapter never ran: an adapter call would have failed its row (`:837` swallows the AssertionError)
    assert [r["status"] for r in rows if r["step_id"] == "c"] == ["cancelled"]
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")

async def test_resumed_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    # _create_owned_run(db, run_id, [_log("a")]); db.update_run_status(run_id, status="waiting_human"), as the approve
    # route leaves it (model: test_engine_step_own_cancelled_error.py:58-59); blocked {7}
    await engine.continue_run(run_id, after_step_id="", next_step_id="a")
    run = db.get_run(run_id)  # engine.py:1228-1236 exits on a cancelled run
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked") and db.list_step_runs(run_id=run_id) == []

async def test_human_timeout_of_a_cancelled_run_appends_no_run_failed(tmp_path, monkeypatch):
    # _create_owned_run(db, run_id, [{"id": "h", "type": "wait_for_human", "config": {}}]) waiting at "h":
    # db.update_run_status(run_id, status="waiting_human") and db.create_step_run(..., step_id="h", ...)
    real = db.get_latest_step_run
    def _cancel_then_read(**kwargs):
        engine.cancel(run_id)  # lands after the timeout task's cancel check (engine.py:1855), before its status update
        return real(**kwargs)
    monkeypatch.setattr(db, "get_latest_step_run", _cancel_then_read)
    before = asyncio.all_tasks()
    engine._schedule_human_timeout(run_id, "h", 0.01, None)
    [timeout_task] = [t for t in asyncio.all_tasks() - before if t.get_coro().__name__ == "_timeout_task"]
    await timeout_task  # model: test_engine_detached_tasks_chacha_operation.py:112-124
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "cancelled_by_user")  # today failed/invariant_violation
    assert db.get_events(run_id, types=["run_failed"]) == []  # today two run_failed events

async def test_user_cancel_during_the_last_step_ends_cancelled(tmp_path, monkeypatch):
    # a one-step run whose adapter calls engine.cancel(run_id) and then returns normally
    # assert (status, status_reason) == ("cancelled", "cancelled_by_user")  # was failed/invariant_violation
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t5 tldw_Server_API/tests/Workflows/test_engine_idempotent_lifecycle.py`. Expected: runs keep going, or end `cancelled_by_user` or `failed`/`invariant_violation`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t5 tldw_Server_API/tests/Workflows tldw_Server_API/tests/lint/test_function_size_ratchet.py`, then `ruff check` on the files this task touched (Global Constraints). Expected: all pass, no new ruff finding. No existing expectation changes: no test pins `failed`/`invariant_violation` after a cancel (`test_engine_state_contracts.py:121`, `:150` and `:218` pin it with no cancel), a `run_failed` after a cancelled run's timeout, or a step row left `running`, and no control moves a run out of `cancelled` (`retry` needs `failed`, `engine.py:1621`; `resume` needs `paused`, `:1658`), so the new refusal only replaces today's fail-the-run outcome.
- [ ] **Step 5: Commit** `feat(workflows): a run of a locked or deactivated owner is cancelled at its next step boundary (TASK-15851)`.

### Task 6: Records, follow-up task, verification, pull request (TASK-15851)

**Files:** the records in Files; `backlog/tasks/`.

- [ ] **Step 1: Backlog.** Create the task this PR closes: `task create "Pause background work of a security-locked or deactivated account" --id TASK-15851 -l authnz,security --dep TASK-15679 -d "PR 4a of the session feature (design section 4): queued, scheduled and retried background work of a locked or deactivated account waits or is skipped, and resumes on unlock." --ac "Jobs of a locked or deactivated owner are not claimed and keep their retry count; they are claimed within 30 seconds of the unlock; tests on SQLite and PostgreSQL" --ac "Workflow, watchlist and ACP schedules, scheduled-task automations, companion reflections and claims review metrics skip a blocked owner's fires and do not catch up" --ac "Core Scheduler tasks of a blocked owner complete as skipped and close the records waiting on them; workflow and meetings webhook retries of a blocked owner wait without spending an attempt" --ac "A running workflow of a blocked owner is handled as the owner decided (ADR 104)" --ac "A failed lookup of blocked owners never stops other owners' work, never raises into a claim and is logged; the API's event loop never waits on it" --ac "ADR 104 records the pause and what it does not reach"`. File the follow-up (no such task exists in `backlog/tasks` at `112bc78457`): `task create "Pause the background work the account lock does not reach yet" --id TASK-15852 -l authnz,security --dep TASK-15851 -d "TASK-15851 pauses Jobs claims, scheduled fires, core Scheduler tasks, webhook retries and workflow runs of a locked or deactivated account. Not paused: the embeddings workers on Redis Streams (core/Embeddings/services/redis_worker.py _worker_loop); detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion); claims-alert emails (services/claims_alerts_scheduler.py run_claims_alerts_once); WebSub renewal (core/Watchlists/websub.py renew_expiring_subscriptions); jobs already executing (no cooperative pause)." --ac "Each listed producer skips a locked or deactivated owner, or ADR 104 records why it does not" --ac "Claims-alert emails and WebSub renewal are not sent for a blocked owner, proven by tests"`. File the older defect the pre-flight scan found (TASK-15853 is free at `3d95d14ce8`; it is outside the pause and not fixed here): `task create "An int owner_user_id breaks Jobs quota and fair-share checks on PostgreSQL" --id TASK-15853 -l jobs -d "Found by the TASK-15851 pre-flight scan; older than that PR. Reminders, scheduled-task automations, reading digests and the scheduled-task automation service pass an int owner_user_id to create_job, and nothing normalizes it (core/Jobs/manager.py _build_create_job_command); psycopg binds it as int2 or int8. The jobs INSERT stores '7' through an assignment cast, but with JOBS_QUOTA_MAX_QUEUED* or JOBS_QUOTA_SUBMITS_PER_MIN* set, _quota_rejection (core/Jobs/operations/postgres/admission.py) and count_recent_job_admissions (core/DB_Management/jobs_failed_requeue.py) compare text with smallint and create_job fails with 'operator does not exist'; with JOBS_MAX_PER_USER or JOBS_MAX_PER_ORG set, _count_active_jobs_for_user (core/Jobs/manager.py) fails the same way, the error is swallowed and the limit silently does not apply." --ac "_build_create_job_command stores the owner as text" --ac "A PostgreSQL test with a quota set admits a job from an int-owner producer"`.
- [ ] **Step 2: ADR 104.** Header "Related task": add TASK-15851 and TASK-15852. New section "Background work (PR 4a)" after "Other behaviour": the helper, who counts as blocked, the cache and its key, the synchronous read, the event-loop rule, fail-open with logs, each enforcement point (Jobs claim, schedulers, core Scheduler handlers and the records they close, webhook dead-letter loops, workflow runs as built for owner question 1, with the owner's final answer), the exempt administrator domains (owner decision, 2026-11-28), the owner values matched. Other behaviour: "Lock-time work is not touched here ..." points at the new section. Known limits: move only the sentence "Jobs already running finish; queued and scheduled work is PR 4." out of its line (`:100`, which also holds the streams limit, and that limit stays); it becomes the first line of "Known limits after this PR" below; add the rest of that list.
- [ ] **Step 3: Other docs.** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`: a section "Changes from the PR 4a plan (2026-11-28)": the synchronous per-process read and why; the event-loop rule; producers added (companion reflections, claims review metrics, meetings webhook retries); handlers read the payload and close records; DLQ rows rescheduled; the engine decision and the slot cost behind it; the exempt administrator domains. `CHANGELOG.md` `[Unreleased]` under `### Changed` (it has Added, Changed, Fixed and Removed and no Security subsection, and the release-helper tests check its subsections, `tests/Utils/test_release_helper.py:203-209`; no new subsection): "Background work of a security-locked or deactivated account is paused: queued jobs are not claimed, scheduled fires are skipped, queued Scheduler tasks complete as skipped, webhook retries wait and running workflows stop (TASK-15851)". No "Before upgrading" note. Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff, which holds only the ADR 104 edit (`Docs/Design` is not mirrored).
- [ ] **Step 4: Full verification**, one process at a time. Compare any failure with the same test on the base branch head before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `TLDW_TEST_POSTGRES_REQUIRED=1 run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py`
  - `run_py full-c tldw_Server_API/tests/Jobs` and `TLDW_TEST_POSTGRES_REQUIRED=1 RUN_JOBS=1 run_py full-c2 tldw_Server_API/tests/Jobs` (the claim changed for every worker; report the second run's skips)
  - `run_py full-d tldw_Server_API/tests/Workflows tldw_Server_API/tests/Watchlists tldw_Server_API/tests/Agent_Client_Protocol tldw_Server_API/tests/Notifications tldw_Server_API/tests/Personalization tldw_Server_API/tests/Meetings tldw_Server_API/tests/Claims tldw_Server_API/tests/Admin`
  - `run_py full-e $(git grep -l -e acquire_next_job -e get_workflows_scheduler -e WorkflowEngine -e workflow_run -e acp_run -e watchlist_run -e webhook_dlq -e scheduled_task_automation_scheduler -e companion_reflection_scheduler -e claims_review_metrics_scheduler -- tldw_Server_API/tests | grep -v -e '^tldw_Server_API/tests/Jobs/' -e '^tldw_Server_API/tests/Workflows/' -e '^tldw_Server_API/tests/Watchlists/' -e '^tldw_Server_API/tests/lint/' | tr '\n' ' ')` (at `112bc78457` this reaches `AuthNZ_Unit`, `CI`, `Chat`, `Chat_Workflows`, `DB_Management`, `Embeddings`, `Flashcards`, `Governance`, `Infrastructure`, `Moderation`, `Resource_Governance`, `Services`, `Usage`, `Web_Scraping`, `Workspaces`, `tests/test_watchlist_alert_rules.py`, `tests/test_public_private_boundary.py`)
  - `run_py full-f tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - Claim timing: one throwaway script (not committed, its databases under `$TMPDIR`) on SQLite and on the local PostgreSQL: 10,000 blocked ids, 1,000 queued jobs of blocked owners that sort ahead of one eligible job of another owner in the same domain and queue; time 20 `acquire_next_job` calls that claim the eligible job (re-queued between calls) and record the median of each backend in the PR body. A median above 100 ms on either backend opens a follow-up task (an owner index, or excluding blocked owners through a join table).
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`, the OpenAPI `--check`, `Helper_Scripts/ci/check_shard_coverage.py` (it fails at the base for the two TASK-15695 Watchlists files, Global Constraints: record that as a base-branch failure; `new_uncovered` stays 2), `git diff --check origin/dev...HEAD`, and `ruff check` on every file the PR touches (no finding beyond the base's, Global Constraints).
  - Bandit is not installed in the venv at `3d95d14ce8` (`No module named bandit`): record the skip, or, if it has been installed since, run `.venv/bin/python -m bandit -q <files>` on the touched app files.
  - Fail-open warnings: keep the output of the suite runs above (`... 2>&1 | tee "$TMPDIR/abp-<id>.log"`, with `-rfEsP` added after the files so that passing tests' captured output is kept too), `grep -l "Background pause off" "$TMPDIR"/abp-*.log`, and name in the PR body every suite that logged it (an existing multi-user test left on the default `DATABASE_URL`, Global Constraints). Remove the logs once grepped.
- [ ] **Step 5: The lock confirmation line of PR 3b (#3712).** #3712 (open at the time of writing) adds the WebUI lock confirmation line "Scheduled tasks and queued jobs are not paused yet and keep running" (the locale key `lockConfirm3` in `apps/packages/ui/src/assets/locale/en/settings.json`, its fallback in `AccountLockControl.tsx` and its test) and ADR 104 text saying so; this PR makes both false. If #3712 has merged into `dev` by now: rebase onto `origin/dev`; change that sentence, its fallback, its test and that ADR 104 text to say the account's background work is paused until the unlock and jobs already running finish (the limits are in "Known limits after this PR"); run that component's test (`npx vitest run <its test file>` from `apps/packages/ui`) and again the Step 4 runs whose files the rebase changed; refresh `Docs/Published`; commit `fix(webui): the lock confirmation says background work is paused (TASK-15851)`. If it has not merged, record in the PR body, as a required follow-up, that whichever of the two PRs merges second changes that line.
- [ ] **Step 6: Close the task.** TASK-15851: every AC and the DoD items that hold, `--final-summary` (what changed, the test proving each AC, the PostgreSQL runs' pass and skip counts, the owner's answers), `--status Done`. Commit `docs(authnz): ADR 104 records the background pause; close TASK-15851`.
- [ ] **Step 7: PR.** Push; open against `dev`. Body: Behaviour changes, Known limits after this PR, the owner's answers and what was built, the decisions the owner should see, "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips, the claim timing, what was not run, the shard check's base-branch failure, the bandit skip, the suites that logged "Background pause off", the follow-up of Step 5 if #3712 has not merged, and "Change summary: waived by the owner (2026-11-23, session-feature PRs)". Then the clean-subagent review, its outcome posted on the PR.

## Known limits after this PR

- A job that is already executing when the account is locked or deactivated runs to its end; Jobs have no cooperative pause. A lease that expires meanwhile is recovered by the claim as before, which by default (`expired_lease_policy` `consume_retry`) spends a retry.
- The blocked set is normally read at most every 30 seconds in each process (an invalidation or an abandoned read makes an earlier read possible). A lock set through `POST /api/v1/auth/account/lock` applies in the process that set it once its next read finishes; an unlock, a deactivation, a reactivation and a lock set in another process apply up to 30 seconds plus one read later. After an unlock or reactivation has been read, a queued job starts at its worker's next poll (a WorkerSDK worker that has been polling empty backs off up to 30 seconds), and a workflow or meetings webhook retry at its dead-letter loop's next pass (every 15 seconds by default). Until a process's first read finishes, for at most 5 seconds, its Jobs claims made on an event-loop thread take nothing, and each empty poll costs the worker its back-off (WorkerSDK starts at 2 seconds and doubles), so a job queued as a process starts can wait there about 6 seconds when that first read hangs. After a first read that hangs, the work of locked and deactivated accounts runs until a read finishes. An administrator's registration-settings update or an AuthNZ pool reset (both call `reset_settings()`) makes that process read again; the set read earlier is used meanwhile.
- Off the event loop a due read runs on the calling thread, which for the schedulers, the Scheduler handlers, the dead-letter loops and the workflow engine is a worker thread they await: a read that hangs past its timeouts holds that caller until it returns. Other callers wait for a running read at most 5 seconds; when that wait times out before any read for the key has finished, they go on with nothing blocked, with one warning per key ("Background pause not applied yet").
- While blocked-owner reads hang past the 5-second deadline, a new read is started for each call that finds the running one abandoned (about one every 5 seconds), a caller off the event loop waits up to 5 seconds, and `owner_blocked_async` callers hold a thread of the default executor meanwhile. A refused or timed-out connection fails in about 2 seconds, so this needs a read that stalls after connecting (TASK-15852).
- A refresh thread that cannot be started is retried, with its warning, at most once per 30 seconds, as a failed read is (sooner after an `invalidate()`).
- A process whose AuthNZ settings do not load pauses nothing. A process that cannot read the AuthNZ database pauses nothing if it has not read it before, and otherwise keeps the set it read last, so an account locked during the outage is not paused there and one unlocked during it stays paused there. Each case logs a warning about every 30 seconds.
- A deactivated account stays paused until it is reactivated, which may be never: its queued jobs are never failed or cancelled, and each of its workflow dead-letter rows is read and rewritten once per interval (15 seconds by default) for as long as the account is blocked, as a locked account's rows are until the unlock.
- Where an SLA policy sets `max_queue_latency_seconds` for a domain, queue and job type, a blocked owner's queued job of that kind that waits past it is listed as a `queue_latency` breach (`api/v1/endpoints/jobs_admin.py`), until the unlock and, for a deactivated owner, indefinitely.
- Not paused (TASK-15852): the embeddings workers on Redis Streams (a separate process, started as `python -m ...core.Embeddings.services.redis_worker` from `Dockerfiles/Dockerfile.worker` and `Dockerfiles/docker-compose.embeddings.yml`, which no app module imports), detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion), claims-alert emails, WebSub renewal. System-wide loops (prune, metrics, usage aggregation) act for no single user and are not paused.
- A skipped scheduled-task automation fire leaves no record beyond a debug log line, so a one-shot automation that fell due while its owner was blocked is lost without a trace for the owner (TASK-15852).
- Reminders, reading digests, connector syncs, ingestion sources and recurring questions keep one queued job per schedule or source while the owner is blocked, and it runs once after the unlock. A job that a cancelled workflow run had queued is not cancelled with the run; if the blocked user owns it, it waits and runs after the unlock.
- Each claim passes over the queued jobs of blocked owners that sort ahead of the next eligible one and sends the whole blocked list, every deactivated account included, so many such jobs at the head of a queue slow every claim in it.
- On SQLite, in the `chatbooks` domain with its default tie order and `JOBS_SQLITE_SINGLE_UPDATE_ACQUIRE` off (the default), the probe that picks the order among equal-priority jobs does not exclude blocked owners: a blocked owner's job scheduled for later can change the order in which other owners' ready jobs are taken. No job is starved.
- The claim pauses only owners stored as a plain decimal user id: a NULL owner, `''`, `'None'`, `'system'`, a value with spaces or leading zeros, Slack ids and Discord snowflakes are never paused there. An all-digit chat actor id equal to a blocked user's id is paused.
- Jobs of the exempt administrator domains run for a blocked owner, including any an intruder queued through a locked administrator account (owner decision, 2026-11-28).
- Workflow runs (owner question 1; the owner asked for advice and the advice, cancel, was built): a blocked owner's run is cancelled, not paused, and nothing resumes it after the unlock or reactivation, so even a short deactivation cancels every run of that user that starts, resumes or begins a step attempt meanwhile. The step attempt that is running when the account is blocked finishes, because the block is seen at the next boundary; when it is the last step, the run ends `succeeded` or `failed` and sends no completion webhook. A cancelled run starts no further step ("Changes during execution"). A run waiting for a human or an approval is cancelled only when something resumes it, and a human step's timeout without `on_timeout` still fails it with `human_timeout`.
- Every workflow run reads its cancel flag once more per step attempt. If that read fails with a database error, the attempt fails without its adapter being called and is handled as any failed step is, retries and the `on_failure` branch included.
- That check reads only the cancel flag, which `cancel()` writes just after the run's status. A cancel made from another thread (the API's cancel while the run executes on its engine thread) can let one adapter call start in between; the run stays cancelled. If the flag write fails (it is suppressed, as before this PR), the adapter call under way finishes, and the run's next start, resume or step attempt finds the run cancelled in `_wait_if_paused`, writes the flag and calls no adapter; only if that write fails too does the next step run, and the run's status still cannot leave `cancelled`.
- A cancelled run sends no completion webhook when it is cancelled before it starts or resumes, when the orphan reaper cancels it, or when only its next status update meets the cancel and is refused (the step under way ends without the cancelled result and is the last step, fails the run, or waits for a human or an approval). An owner-blocked cancel never sends one, and neither does any run that ends while its owner is blocked, whatever its status (it is not sent after the unlock). Whether the owner is blocked is read from the process's snapshot when the run ends, so a run ending within the snapshot's age after a lock (normally at most 30 seconds plus one read) can still send. ADR 104, "Background work (PR 4a)", lists when a cancelled run's webhook is and is not sent.
- After an owner-blocked cancel at a step attempt, the run's event log also carries `step_cancelled`, a second `cancel_acknowledged` with reason `cancelled_by_user` and a second `run_cancelled` with `"by": "user"`, written by `_finish_cancelled_during_step`; the run's stored `status_reason` stays `owner_blocked`.
- A skipped enrichment, briefing delivery or audio briefing ends failed with code `owner_blocked` and is not retried after the unlock; the owner asks for it again. A skipped delivery finalizes only an attempt still `intent` or `queued` (an attempt in any other state keeps its state and stage), so a later delivery request naming that adapter claims a new attempt; when the attempt leaves `intent` or `queued` between the read and the write (for any state but `failed`), or a newer attempt is claimed meanwhile, nothing is written for that adapter. A skipped audio briefing fails the stage the attempt was at (its `requested_stage`, `generate_audio` by default).
- After a skipped audio-briefing task, `GET /api/v1/watchlists/runs/{run_id}/audio` (`get_run_audio`) answers status `completed` with no audio URL and no reason (unless a projection was mirrored for the run earlier), while the occurrence's audio stage says failed with code `owner_blocked` (TASK-15852).
- If the owner is unblocked between a skipped audio-briefing task and its dependent delivery task, the delivery task fails its audio-dependency check and its delivery attempts stay `queued`, as after any audio failure.
- If the per-user store cannot be opened when an audio-briefing task of a blocked owner is skipped, on both tries of the task (it is queued with one retry), the task fails and its dependent delivery task stays queued.
- Public share links, prototype links and what an intruder set up to act later are PR 4b's (TASK-15683).

## Not verified

The pre-flight scan settled every earlier item but the claim timing. Its results are in the passages that need them (Task 4's Interfaces for the stage and attempt shapes, Task 5's Step 1 for the event payload and step-run keys, owner question 1 (b) for the orphan reaper, "Decisions the plan makes" for the chat domains, Known limits for the Redis Streams worker, each task's test code for the arrangements). Two settled results stay here because a later reader needs them. Of the two items the corrections opened, the run-audio projection is now settled (Known limits after this PR) and the log capture stays.

- Settled: an int `owner_user_id` on PostgreSQL. psycopg binds the int (from `services/reminders_scheduler.py:345-352`, `services/scheduled_task_automation_scheduler.py:585-592`, `services/reading_digest_scheduler.py:305-312`, `services/scheduled_task_automation_service.py:1000-1007`) as int2 or int8, and nothing normalizes it before the SQL (`core/Jobs/manager.py:3161-3197`). In the default configuration every statement `create_job` runs works: the jobs INSERT stores `'7'` through an assignment cast, the `job_events` INSERT takes the stored text, the quota lock key is an f-string and the idempotency probes do not bind the owner. With `JOBS_QUOTA_MAX_QUEUED*` or `JOBS_QUOTA_SUBMITS_PER_MIN*` set, `create_job` fails with "operator does not exist" (`core/Jobs/operations/postgres/admission.py:226-229`, `core/DB_Management/jobs_failed_requeue.py:197-231`); with `JOBS_MAX_PER_USER` or `JOBS_MAX_PER_ORG` set, the per-user count fails, the error is swallowed and the limit silently does not apply (`core/Jobs/manager.py:713-716`, `:725`). The defect is older than this PR and outside the pause: TASK-15853 (Task 6 Step 1). Task 2's `_pg` int-owner test pins the default path.
- How long a claim takes with thousands of blocked ids on each backend (Task 6 measures it).
- Settled: no existing async test runs in real multi-user mode and claims a job on its first poll. The root conftest forces `single_user` (`tests/conftest.py:53`) and resets settings per test; the suites that set multi-user have no claiming worker loop, fake their worker (`maintenance` is exempt anyway), or fake `get_auth_settings` on the worker module. The pattern at risk is a WorkerSDK run under `asyncio.wait_for(..., timeout <= 2)` in real multi-user mode: the first poll gets `None` and the 2-second back-off outlasts the timeout. Two existing tests have that shape and are not at risk at this base (`prompt_studio/unit/test_jobs_worker_owner_and_quarantine.py:227`, `Files/test_files_jobs_integration.py:66`). A new multi-user worker-loop test must patch `blocked_owners.blocked_owner_keys` or allow one back-off.
- Whether loguru's output reaches pytest's captured output in every suite, so that Task 6's grep for "Background pause off" sees warnings from passing tests; check it once on a test known to warn (`test_first_lookup_failure_pauses_nothing_and_logs`) before reading a zero as none.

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
  - Minors applied: the claims metrics function is `run_review_metrics_callback` (`services/claims_review_metrics_scheduler.py:293`, loop `:320`; this review named `run_claims_review_metrics_once`, `:250`, which has no caller, and the pre-flight scan corrected it, #23); the human-timeout path (`engine.py:1884-1892`) appends `run_failed` only when its update succeeded; `record_delivery_skipped` with no requested adapters uses the occurrence's external adapters; the root conftest fixture imports `blocked_owners` inside the function; the claim timing fixes its arrangement and opens a follow-up above a 100 ms median. Minors declined: none.
  - Global Constraints: no test opens a database under `Databases/`.
- 2026-11-28, owner answers:
  - Question 1 (running workflow): open; the owner asked for advice; the coordinator advised (c) cancel and builds Task 5 as (c) unless the owner overrules, confirming before dispatching Task 5.
  - Question 2 (administrator job domains): yes, exempt all four; moved to "Owner decisions".
- 2026-11-29, pre-flight scan before execution (`.superpowers/sdd/2026-11-28-account-lock-background-pause/preflight.md`, kept out of the repo): 1 blocker, 25 to fix, 36 notes, every one confirmed against the plan and applied under the coordinator's rulings. What changed, by finding:
  - #1 (blocker): the cache key and the mode are read by `_current_key()` behind its own fail-open boundary; when settings do not load, both public functions return the empty answer, never `None`, with a warning at most every 30 seconds; Global Constraints allow two boundaries; the settings test also asserts `()` on the loop.
  - #2: the cache key is `(AUTH_MODE, DATABASE_URL)`; a settings generation change acts as `invalidate()`; Known limits name the refresh an administrator's settings update or a pool reset triggers.
  - #3, #4: each refresh carries a token (start time, key, reset counter) and stores, or clears the running mark, only while it is current; refresh threads are named and the tests join them; the hung readers of the refresh and fork tests return `frozenset()`, so an overwrite would fail them.
  - #5: `os.register_at_fork` is registered only where it exists.
  - #6, #7: the five PostgreSQL tests are named; the event-loop test resets the cache right before its first assert.
  - #8 to #12: the SQLite read raises `FileNotFoundError` for a missing file and closes its connection; a Condition and a last-attempt time join the state; the deadline, the cache time and the clock are read through module names; Task 1's tests replace the clock and join threads, with no sleep or poll loop; the string sort is written out.
  - #13 to #16: the PostgreSQL runs of Task 1 and Task 6 set `TLDW_TEST_POSTGRES_REQUIRED=1`; the test imports are listed; `ruff check` joins each task's Step 4; `owner_blocked` has no mode check of its own.
  - #17 to #21: `no_transition_reason`; 7 added lines in `acquire_next_job`; the pending-read test renamed and the administrator-domain test called a guard test; the PostgreSQL twins' differences stated; fair share cited at `_prepare_job_admission`.
  - #22: the int-owner result recorded under "Not verified"; Task 6 Step 1 files TASK-15853.
  - #23 to #25: the claims skip moved to `run_review_metrics_callback` (and the earlier review's minor corrected); the workflow fire tests the resolved owner; `_next_run_iso` swallows errors and holds the moved timezone read.
  - #26, #27: the automation and companion tests read real Jobs rows under `tmp_path`; the line about the lifecycle assert deleted.
  - #28, #29: the skip's history write is wrapped; the companion and claims loops read the blocked set once and test it with `is_blocked`.
  - #30 to #33: the delivery skip sits before the audio dependency check; the failed stage shape with `attempt_count`; delivery attempts finalized `failed`, so delivering again works; the metadata and attempt loads extracted, not copied.
  - #34 to #37: real per-user stores under `tmp_path`; the DLQ tests use a fixture and end through the stop event the fake `afetch` sets.
  - #38 to #41: the acp failure text; `stages=` and the stored `workflow_run_id=""` named; the DLQ module's `datetime` import; the audio projection after a skip goes to Known limits.
  - #42: the human-timeout test and change kept, with a deterministic race through `get_latest_step_run`.
  - #43 to #48: the step about to start runs at least once, up to `max_retries + 1`; `_wait_if_paused` cancels only an active run and logs only an applied cancel; the completion webhook's two cases; a cancelled-to-cancelled update writes nothing; the step sweep is suppressed on error; the second acknowledgement is a known limit.
  - #49 to #53: `log` steps and the step-3 row; the resumed run starts `waiting_human`; the model test and a `_create_owned_run` helper; two citations fixed; "no existing expectation changes".
  - #54 to #58: only the ADR is mirrored; the CHANGELOG line goes under Changed; only the Jobs sentence of ADR 104 `:100` moves; the shard check's base failure recorded; bandit's absence recorded.
  - #59 to #62: the hold's cost in poll back-offs; the SLA limit; the multi-user first-poll result with the note for implementers; the fail-open grep in Task 6.
  - Not verified: the settled items removed or replaced by their results; the claim timing stays open, and the audio projection and the log capture are added.
  - Coordinator's cross-PR note: Task 6 Step 5 changes or records PR 3b's lock confirmation line, which this PR makes false; close and PR become Steps 6 and 7.

## Changes during execution

Where the code differs from the tasks above, as decided in the task reviews. The task texts stay as the spec that was executed; ADR 104, "Background work (PR 4a)", describes the code.

- Task 1: an `invalidate()` that arrives while a refresh is running is not lost. The state counts invalidations; a refresh that started before one still stores its result but leaves the snapshot stale, so the next call reads again. `set_lock`'s `invalidate()` therefore applies in the process that set the lock at its next read.
- Task 1: on PostgreSQL the read sets `statement_timeout` with `SET LOCAL` inside its own transaction instead of as a startup option (`options=`), which a connection pooler may refuse, and connects with a 2-second connect timeout. On SQLite it opens the file read-only and closes it.
- Task 1: the plan budgeted 12 cache tests; there are 15 test functions, 17 collected items. Added: a refresh started before `reset()` or the fork hook never stores (parametrized, 2 items); an invalidation during a refresh makes the next call read again (parametrized on whether the held read stores or fails, 2 items); a refresh thread that cannot start raises nothing and leaves no running mark.
- Task 4: a skipped delivery decides by the adapter's latest attempt, not by the stage outcome. An attempt in `intent` or `queued` is finalized `failed` with code `owner_blocked` and its failed stage written; an attempt in any other state, and its stage, are left as they are; an adapter with no attempt gets the failed stage unless its stage is already `successful` or `unknown`. A later delivery request naming the adapter then claims a new attempt. This replaces Task 4's "An adapter whose stage outcome is already `successful` or `unknown` is left alone" for an adapter that has an attempt.
- Task 4: a skipped audio-briefing task still returns the skipped result, with a warning, when its briefing ids are missing or its occurrence or attempt row is not found, so the dependent delivery task runs and closes its own records.
- Task 5: a cancelled run starts no further step. `_run_step_adapter` reads the run's cancel flag before it calls the adapter and returns the cancelled result when the flag is set, for an owner-blocked cancel and a user's cancel alike. This replaces every sentence above that says the step about to start still runs once, sends its request, or runs up to `max_retries + 1` times. Cost: one more cancel-flag read per step attempt, for every run. As first built it also cost a run started with `start_run` its `cancelled` completion webhook when this check caught the cancel; the final review's fix (below) removed that.
- Task 5: the sweep of a cancelled run's `running` step rows is one conditional update, `WorkflowsDatabase.cancel_running_step_runs`, behind a fail-open boundary that logs a warning: a step that finished meanwhile keeps its status and outputs, and a failed sweep does not undo the cancel.
- The live check ran before the final fix round.
- The first full test pass ran before the final fix round.
- The branch was rebased onto `dev` after PR #3712 (the lock's WebUI) merged, before the final fix round.
- Owner question 1 is settled: the owner asked for advice on 2026-11-28, the advice was cancel, it is built as cancel, and on 2026-11-29 the owner made clear that this is decided. The "open" wording in "Behaviour changes", "Decisions the owner should see" and "Review history" above records the state before execution.
- Final review, A: `cancel()` reads the run's recorded subprocesses (`find_running_subprocesses_for_run`, step rows still `running` with a pid or process group) before its status write, because that write's sweep completes those rows, and terminates them, with `step_cancelled` and `forced_kill`, only once the cancel has applied. As Task 5 first built it, the lookup ran after the new sweep and found nothing, so no cancel terminated a recorded process.
- Final review, B (first ruling): both during-step cancel branches call one helper, `_finish_cancelled_during_step`, which sends the `cancelled` completion webhook after an accepted status update; a run started with `start_run` now sends it as a resumed run does. Each caller keeps its own finalize.
- Final review, B (second ruling): an owner-blocked cancel sends no completion webhook on any path: `_maybe_send_completion_webhook` returns without sending when the run is stored `cancelled` with `status_reason` `owner_blocked`. A user's own cancel sends its webhook as before.
- Final review, C: `_wait_if_paused` writes the cancel flag of a run stored `cancelled` without it (`cancel()` suppresses a failed flag write), so that attempt's adapter is not called and the next top-of-step check stops the run.
- Final review, D and E: a caller off the event loop whose wait on a pending first read times out logs the one-time "Background pause not applied yet" warning; a refresh thread that cannot start sets the 30-second back-off of a failed read. The warning now ends "going on with nothing blocked" (Task 1's text has "claiming with nothing blocked"), because a caller off the event loop is not claiming.
- After the scoped re-review of the fix round: the WebUI's lock confirmation line was reworded once more, to "While the account is locked, scheduled tasks are skipped and queued jobs wait. Running workflows are cancelled. A job that is already running finishes.", because fires that fall due during a lock are skipped and not caught up, which "paused until you unlock" did not say. The re-review's three other minors are recorded on TASK-15852 and not fixed here: a database error in the subprocess lookup aborts a cancel before it is applied (the next attempt, or the orphan reaper, cancels again; fixed by K below, from the review before the push); a subprocess recorded between that lookup and the sweep is not terminated by `cancel()` (the adapter that started it polls for the cancel and kills it itself); no test pins that a cancel that does not apply terminates nothing.
- Final review, I: `tests/Admin_Webhooks/test_recovery_backend_matrix.py` gains an autouse fixture that reads the blocked owners off the event loop before each test, because its tests claim once on the event loop in multi-user mode and the first read was still pending at that claim (the product's behaviour for a polling worker).
- From the review before the push, J: a run that ends while its owner is blocked sends no completion webhook, whatever its status, and it is not sent later. `_maybe_send_completion_webhook`, right after loading the run and before building the payload, returns when `owner_blocked_async(run.user_id)` is true, beside the stored-state check of B, which stays (an owner-blocked cancel sends nothing, also after an unlock). Before, a run whose last step was in flight at the lock ended `succeeded` or `failed` and posted to the configured URL, because no step boundary follows the last step. No dead-letter row and no new event type.
- From the review before the push, K: `cancel()`'s subprocess lookup catches any `Exception` (with a `# noqa: BLE001` reason, as `_cancel_running_step_runs` does), logs it at debug level and goes on with no rows, so a database error there no longer stops the cancel before it is applied (on the owner-blocked path it escaped `_wait_if_paused` and left the run and its step row `running` until the orphan reaper).
