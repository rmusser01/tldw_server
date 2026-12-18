# Account Take-back Sweep (PR 4b, TASK-15683) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md` (the branch's first commit).

**Goal:** Links of a blocked owner stop working, and a take-back pauses or removes what an intruder set up to keep acting for the account, drops the webhook retries the pause held, and tells the owner what it did.

**Architecture:**
- Links: `ShareTokenService.validate_token` and a new `PrototypeAccessService.decode_active_session_token` refuse a blocked owner, using PR 4a's `blocked_owners.owner_blocked_async`.
- Sweep: inside the take-back's guarded block, before its address restore and its compare-and-set, `core/AuthNZ/take_back_sweep.py` pauses the account's automations, cancels its active workflow runs, removes its recent Telegram links, drops its pending webhook retries, and revokes the links, workspace shares and collaborators made in the take-back window. Each store is best-effort; failures are collected in a report. After the take-back wins, `redeem_unlock` adds the report to the unlock audit event and writes one inbox notification (new kind `account_taken_back`); the security page's take-back notice gains one sentence pointing to it.

**Why two pull requests:** the pause (PR 4a, TASK-15851, `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md`) and this sweep touch different code and need different owner answers; this one uses 4a's helper and its cancel of a blocked owner's workflow runs.

**Tech Stack:** FastAPI, SQLite and PostgreSQL through `DatabasePool`, the per-user SQLite stores, pytest.

**Spec:** `backlog/tasks/task-15683 - Take-back-removes-what-an-intruder-set-up-to-act-later-Telegram-links-agent-triggers-and-scheduled-workflows.md`, `Docs/ADR/104-account-security-lock.md` (the take-back, Known limits), `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` ("Changes from the PR 3 plan (2026-11-26)").

## Behaviour changes

- `GET /api/v1/sharing/public/{token}`, `POST .../verify`, `POST .../prototype-session` and `POST .../import` answer as for an unknown link while the link's owner is locked or deactivated (owner decision 5). `POST /api/v1/prototype-sessions` and `POST /api/v1/prototype-promotions` answer 403 `inactive_session` for a collaborator token of a blocked workspace owner; a token whose workspace is gone gets the answer it gets today.
- A take-back, while the account is still locked: pauses every enabled workflow schedule (including ACP and watchlist schedules), every configured scheduled-task definition and every enabled ACP webhook trigger of the account (owner decision 1); removes the Telegram links bound to the account since the take-back window opened and its unused Telegram pairing codes; deletes its pending workflow webhook retries and sets its pending meetings dispatches `failed`, while its queued jobs are left to run (owner decision 3); revokes the share links, workspace shares and prototype collaborators created since the window opened (owner decision 4 and the 2026-11-29 ruling on workspace shares); cancels every workflow run of the account that is still queued, running, paused or waiting for a human or an approval, whatever its age (2026-11-29 ruling).
- The `auth.account.unlocked` audit event of a take-back lists what was paused, removed and cancelled, and which stores could not be checked. The owner's inbox gets one `account_taken_back` notification saying the same. A plain unlock sweeps nothing (owner decision 2).

## Owner decisions

All five questions were answered on 2026-11-28; none is open.

1. **What a take-back pauses: every enabled workflow schedule (including ACP and watchlist schedules), configured scheduled-task definition and enabled ACP trigger of the account, with the warning to change an agent trigger's secret before turning it back on.** Why: TASK-15683 said "created inside the window", but `workflow_schedules.updated_at` moves on every fire (`core/DB_Management/Workflows_Scheduler_DB.py:462-472`, `set_history` calls `update_schedule`, which sets `updated_at` at `:362`), so an intruder's edit of an existing schedule cannot be told from a run. A paused trigger keeps its HMAC secret (`api/v1/endpoints/acp_triggers.py:50`; firing checks only `enabled` and the lock, `core/Agent_Client_Protocol/triggers.py:421`, `:446-450`; `PUT /api/v1/acp/triggers/{trigger_id}` takes a new `secret`, `acp_triggers.py:65`, `:247`). Cost accepted: every automation of the owner's is paused once, long-standing ones included, and they turn each back on; the notice names at most 10 per kind. Telegram links are deleted, bounded by the window.
   - Not chosen: (A) only what was created in the window (an intruder's edits survive); (B) also what was updated in the window (for workflow schedules, every schedule that ran).
2. **A plain unlock sweeps nothing.** This is the answer TASK-15683 criterion 3 requires; ADR 104 records it. A plain unlock keeps the password and the SSO links (ADR 104, "Known limits"), so a sweep would pause the owner's own work on every lock they set. Cost accepted: nothing created during the lock is listed after a plain unlock.
   - Not chosen: sweep on every unlock (every self-lock pauses every automation).
3. **Queued jobs are left alone (a known limit) and webhook retries are dropped.** The facts behind it are below this list. Cost accepted: jobs queued before the lock, including an intruder's, run within 30 seconds of the take-back, and one stale slot per reminder, digest, connector and ingestion source runs (a recurring question is a scheduled-task definition, which the sweep pauses, and a queued job of a paused definition skips at execution, `agent_task_jobs.py:357`; corrected 2026-11-29).
   - Not chosen: cancel everything queued, or what was queued in the window (wedges reminders and probably digests, leaves Chatbooks and VN export records showing queued, deletes staged uploads; Known limits keeps a one-line pointer).
4. **Share links and prototype collaborators created after the window opened are revoked** (the owner's words: "revoke them"), through `core/AuthNZ/repos/shared_workspace_repo.py:479` `list_tokens_for_user` and `:556` `revoke_token`, and `core/AuthNZ/repos/prototype_workspaces_repo.py:505` `revoke_shared_actor`; the notice counts them so the owner can share again. Cost accepted: the owner's own links and collaborators of that week stop.
   - Not chosen: leave them (an intruder's public link keeps serving the owner's content).
5. **Links of a blocked owner are refused for locked and deactivated owners alike, with one check (`owner_blocked_async`).** The design says nothing about links; ADR 104 listed them as a known limit. Cost accepted: a deactivated user's public links stop serving until reactivation, for example one who left.
   - Not chosen: locked only, through `account_lock.is_user_security_locked` (`core/AuthNZ/account_lock.py:142`).

The facts behind decision 3, from the code:
   - What can be queued. While the account is locked nothing new is queued by a request (every credential of the account is refused, ADR 104) or by the schedules PR 4a skips; what does get queued is one slot per reminder, reading digest, connector sync and ingestion source (PR 4a lets those wait in the claim filter), and child jobs of jobs that were already running. Everything else was queued before the lock.
   - What leaves the server. Webhook retries do: a workflow retry posts run data to the URL it names (`services/workflows_webhook_dlq_service.py`), a meetings dispatch to a webhook or Slack URL (`services/meetings_webhook_dlq_service.py:91`). No Jobs domain found in this review sends a user's data to an address the user configured; queued jobs work inside the account (ingest, exports, LLM calls that spend the owner's quota).
   - What a cancel of a queued job leaves behind, by domain, from the code: `media_ingest`: the staged upload file stays on disk unless the cancel passes `cleanup_cancelled_upload` (`api/v1/endpoints/media/ingest_jobs.py:1190-1199`); the item shows cancelled. `chatbooks`: the export or import record in the Chatbooks list stays pending, because only `ChatbookService.cancel_export_job` and `cancel_import_job` update it before cancelling the Jobs row (`core/Chatbooks/chatbook_service.py:8670-8706`). `notifications` (reminders): the task's `last_status` stays `queued`, because only the reminder worker writes the terminal status (`core/Reminders/reminder_jobs.py:39-43`, `:110`, `:131`, `:165`), and the scheduler refuses every later slot of a task whose status is `queued` (`services/reminders_scheduler.py:322-329`), so the reminder never fires again. `reading` (digests): the same refusal of `pending`, `queued` and `running` (`services/reading_digest_scheduler.py:257-264`), so the same wedge is likely; its worker's status write was not read. `vn_assets` (pack exports): the user's cancel route updates the portability job to `cancelled` after `cancel_job` (`api/v1/endpoints/vn_assets.py:1088-1098`), so a bare Jobs cancel leaves it queued in its own list for good; other routes that update their own records after `cancel_job` behave the same. `audio_studio`: its own cancel route cancels queued jobs with no hook (`api/v1/endpoints/audio/audio_studio.py:1350`); its project record was not read. Every other domain: no queued-cancel hook exists in its code, and what it shows afterwards was not read.
   - Dropping the retries: deleting the workflow retry rows (`core/DB_Management/Workflows_DB.py:3632` `delete_webhook_dlq`) and setting the meetings dispatches `failed` with `last_error = "account_taken_back"` (`core/DB_Management/Meetings_DB.py:983`) is cheap and stops data going to URLs an intruder may have set. Cancelling jobs would have stopped only work that stays inside the account and that the owner can see and cancel.

## Decisions the owner should see

### Questions

None is open. PR 4a shipped option (c), cancel, for a blocked owner's running workflows (ADR 104, "Background work (PR 4a)", settled 2026-11-29): the engine cancels a run with reason `owner_blocked` at its next start, resume or step-attempt boundary. That leaves runs that are mid-step, waiting for a human or an approval, or queued in a process; Task 3 cancels them in the sweep.

### Decisions the plan makes

The coordinator's rulings of 2026-11-29 on the pre-flight scan are marked "(2026-11-29)". The owner's answers stay in "Owner decisions".

- **The sweep runs inside the take-back's guarded block, before the address restore.** In `_clear_once` (`core/AuthNZ/account_lock.py`, step 5), the sweep is called before `_take_address_back`. The account is locked throughout (the take-back's fresh lock, `force_security_lock` in `clear_lock`), and PR 4a skips a blocked owner's fires, but not at once everywhere: today `force_security_lock` invalidates nothing, so Task 2 adds `blocked_owners.invalidate()` after each `force_security_lock` in `clear_lock` (2026-11-29: reword only, no invalidation after the winning compare-and-set; an unlock is seen within the cache interval, as ADR 104 says for every unlock); on the event loop a read returns the stale set while its refresh runs; other processes lag up to 30 seconds; a fire that read `enabled` before the sweep's write runs once. Each store is best-effort and idempotent; a repeated attempt after a lost compare-and-set pauses nothing twice and keeps the earlier attempt's findings. A request cancelled part way leaves the account locked with `previous_email` still set, so `magic-link/request` mails a new take-back link and the next take-back redoes the sweep. Alternative: sweep after the win with a durable "sweep owed" marker completed by the next sign-in or a startup pass. Cost of that: a new column or table on both backends, a migration and a second runner. Cost of the choice: the sweep's time (per-user database reads and writes) is added to the take-back request; a take-back that gives up after three lost compare-and-sets (`:333-349`), or fails after the sweep in `_take_address_back` (another account took the address meanwhile, `TakeBackUnavailableError`, or the SSO link deletion raised, `:230-256`), leaves the account locked with its automations paused and no notice; a later successful take-back finds them already paused and its notice does not list them.
- **A store that cannot be reached never fails the take-back.** Each kind runs inside `except _SWEEP_NONCRITICAL_EXCEPTIONS`, defined in `take_back_sweep.py` (2026-11-29) with the members of `_ACCOUNT_LOCK_NONCRITICAL_EXCEPTIONS` (`core/AuthNZ/account_lock.py`: `UserRegistrationException`, the base of the AuthNZ `DatabaseError` that `get_db_pool()` raises, `ServiceInitializationError`, `sqlite3.Error`, `asyncpg.PostgresError`, `OSError`, `RuntimeError`, `ValueError`, `TimeoutError`) written out, plus `BackendDatabaseError`, `StoragePathValidationError`, `MeetingsDatabaseError`, `asyncpg.InterfaceError`, `KeyError`, `TypeError`, `AttributeError`. It is a copy, not an import: `account_lock` imports `take_back_sweep`, and `take_back_sweep` imports neither `account_lock` nor anything that imports it. `MeetingsDatabaseError` is `core/DB_Management/Meetings_DB.py:36` (a plain `Exception`); `StoragePathValidationError` is `core/exceptions.py:1695`, caught for the same per-user path resolution in `core/AuthNZ/sign_in_alert.py:37-45`; `asyncpg.InterfaceError` (a closed pool) is not a `PostgresError`. Without them such an error would fail `verify` with 500, spend the link and leave the account locked. A failed kind is logged with the user id and named in the audit event and the notice. `asyncio.CancelledError` is not caught. The exposure of a failed `agent_trigger` step is a known limit below; the owner can choose to fail closed for it. **Changed on 2026-11-30:** the tuple is gone and a step catches every error ("Changes during execution"); the mentions of the tuple in Task 2 are the plan as written, not the code as built.
- **The sweep never closes a shared SQLite backend.** `DatabaseBackendFactory.create_backend` returns one shared backend per SQLite file (`core/DB_Management/backends/factory.py:320-328`, `:388-389`), the running workflow scheduler holds it (`services/workflows_scheduler.py:279-285`), and `close_all` refuses every later connection (`core/DB_Management/backends/sqlite_backend.py:132-135`, `:270-282`, `:439-450`). The sweep closes its workflow-scheduler pool only when `db.backend.config.backend_type == BackendType.POSTGRESQL`, as `services/workflows_scheduler.py` (`close_all` on the PostgreSQL pool, near `:158-159`) does. The sweep does close the handles it owns (2026-11-29): the `ACPSessionsDB` it opens (its thread-local connection is closed by `close()`, `ACP_Sessions_DB.py:2295`, called inside the worker function), and the `WorkflowsDatabase` and `MeetingsDatabase` (`close_connection`, `Meetings_DB.py:103`) of Task 3.
- **Scheduled-task definitions are paused, not disabled.** `lifecycle = "paused"` is what the owner can undo through the resume route (`services/scheduled_task_automation_service.py:876-903`); `"disabled"` refuses resume (`:1431-1432`). The sweep writes through `ScheduledTasksDatabase.update_definition` and `create_audit_event` (`core/DB_Management/Scheduled_Tasks_DB.py:2328`, `:2684`), as the scheduler's health writes do (`services/scheduled_task_automation_scheduler.py:463-484`), because `core.AuthNZ` must not import `services` (`tests/lint/layering_baseline.txt:57`).
- **The owner is told by an inbox notification and the removal is audited; the security page points to the inbox (2026-11-29).** TASK-15683 criterion 2 says "unlock mail or the security page". The unlock mail is sent when the account is locked, before the link is redeemed, so it cannot list what the take-back paused. The WebUI has merged (PR 3b, #3712): `ActiveSessionsSettings.tsx` shows a one-time take-back notice (`settings:activeSessions.takenBackBody`) that says nothing about automations, links or retries, and the landing notice comes from the link token's claims, so the page cannot list the sweep without a new API. Task 5 adds one sentence to that body pointing to the notifications; the list needs no new API. The inbox notice persists and the WebUI renders an unknown kind generically (`apps/packages/ui/src/services/notifications.ts:9` types `kind` as a string; the toast bridge skips only `new_sign_in`, so the notice is also toasted). The new kind is added to `NotificationKind` (`api/v1/schemas/reminders_schemas.py:100-118`), whose closed list otherwise makes `GET /notifications` fail. Task 6 rewords criteria 1 and 2 with the Backlog tool before the task is closed. Two properties of the kind are accepted, not built around: `notifications_prune_service.py` has no retention entry for it, so a read or dismissed one falls under the 30-day default (an unread one stays); and unlike `new_sign_in`, a session started after it does not protect it from dismissal, so a credential the take-back did not kill (an API key older than the window) can dismiss the only notice.
- **Names in the notice are cut and cleaned (2026-11-29).** The names of paused automations are chosen by whoever created them, so they reach the owner's inbox and toast as the intruder typed them. Each name is cut to 60 characters and has control characters and line breaks replaced by a space; the notice says the names are shown as they were typed, and at most 10 per kind are listed. One test with a long name that contains a line break.
- **The scope of the sweep (2026-11-29).** (a) Workspace shares to a user, a team or an organisation (`shared_workspaces`) created since the window opened are revoked, with their own count and wording: they are the same class as the share links and collaborators the owner said to revoke. The repository read is `list_active_shares_for_owner` in `shared_workspace_repo.py`, not SQL in the sweep module. (b) Every workflow run of the account in an active status is cancelled, whatever its age, through `WorkflowEngine.cancel(run_id, reason=blocked_owners.OWNER_BLOCKED_REASON)` (`OWNER_BLOCKED_REASON = "owner_blocked"`, `blocked_owners.py:30`): the account is locked while the sweep runs, and the engine never sends a completion webhook for a run cancelled with that reason, also after the unlock; PR 4a's cancel at a boundary leaves mid-step, waiting and queued-in-a-process runs, which would otherwise go on after the unlock. No new reason string, no engine change. (c) Per-user evaluation webhooks and claims-monitoring delivery settings are not swept; they are listed under "Not swept" and a follow-up task, `TASK-15893`, is filed by Task 6. (d) An automation made by a request already in flight when the fresh lock is written is a known limit; there is no second sweep pass.
- **The window comes from the take-back itself.** `clear_lock` computes `since` from its own read (`account_lock.py`, `since = changed_at - 7 days`) and writes it into the report, so the sweep, the audit event and the notice use the window the take-back used. A take-back right after an email change opens the window 7 days back.

## Global Constraints

- **Worktree and base (2026-11-29).** The branch is `feat/account-lock-take-back-sweep`, stacked locally on the background-pause branch (PR #3811, `feat/account-lock-background-pause`) in the worktree `account-lock-webui`, unpushed. Work only there. The first commit adds this file as `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md`. When #3811 merges, rebase the branch onto `origin/dev` before its first push; the pull request targets `dev`. If #3811 has not merged when this branch is ready, the branch waits: it is not opened against the other branch. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **Subagents run on Sonnet until 2026-12-05** (no Opus before then). Every implementer brief and reviewer prompt names the model.
- **Uses from PR 4a, by these names** (`core/AuthNZ/blocked_owners.py`, present on this branch): `owner_blocked_async(user_id: object) -> bool`, `owner_blocked(user_id: object) -> bool` (a Task 2 test calls it off the loop), `blocked_owner_ids() -> frozenset[int]` (tests patch it), `invalidate() -> None`, `OWNER_BLOCKED_REASON = "owner_blocked"`. From PR 4a's engine change, `WorkflowEngine.cancel(self, run_id: str, *, reason: str = "cancelled_by_user") -> str` (`core/Workflows/engine.py`; returns `"applied"` or `"already_applied"`), for Task 3. PR 4a shipped option (c), cancel.
- **No test in this plan opens a database under the repository's `Databases/` or `tldw_Server_API/Databases/` directories.** Without isolation the take-back tests (users 1 and 2 in a fresh users table) would disable the developer's own ACP triggers and delete their webhook retries: `JobManager()` falls back to `<project>/Databases/jobs.db` (`core/Jobs/migrations.py:1361-1371`), `ACPSessionsDB()` to `tldw_Server_API/Databases/acp_sessions.db` (`core/DB_Management/ACP_Sessions_DB.py:293-299`), and the workflows database to the path `DB_Manager` derives at import; the root `tests/conftest.py:256` only snapshots `JOBS_DB_PATH`. The sweep itself never opens the Jobs database; the Jobs path protects Task 3's test, which creates a job. The autouse fixture `take_back_stores_in_tmp` (Task 2) points every store a take-back can open at `tmp_path`. It is defined in `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, made autouse for the whole directory by an import in `tests/AuthNZ_SQLite/conftest.py`, and imported by `tests/AuthNZ/integration/test_account_lock_postgres.py` (a conftest does not reach that file, which imports the SQLite tests). The directory-wide autouse is required, not optional: five SQLite files reach a take-back through HTTP or `redeem_unlock`, namely `test_take_back_sweep_sqlite.py`, `test_account_unlock_sqlite.py`, `test_account_lock_endpoint_sqlite.py`, `test_account_lock_enforcement_sqlite.py` and `test_password_reset_sqlite.py`, besides `tests/AuthNZ/integration/test_account_lock_postgres.py`. `tests/AuthNZ_Federation/test_oidc_login_flow.py` calls `clear_lock(..., take_back=...)` without a report, so it opens no sweep store. `test_take_back_opens_no_database_outside_the_test_directory` fails if any store resolves outside `tmp_path`.
- **Re-verify every cited line at branch time.** Anchors were first read at `112bc78457` and re-read at `4e22dac123` (2026-11-29); several moved by 1 to 27 lines (`account_lock.py`: `_clear_once` 259-279, `clear_lock` 293-353, `redeem_unlock` 378-411; `Workflows_DB.py`: `delete_webhook_dlq` 3659, `list_webhook_dlq_all` 3700). Cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`.
- **Tests run one pytest process at a time** through `run_py <id> <files...>`, which means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/atb-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/atb-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/atb-<id>` when the run ends. `tests/lint` runs always carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. Every implementer brief carries this rule.
- **PostgreSQL.** AuthNZ tests use `isolated_test_environment` (`tests/AuthNZ/conftest.py:665`, which also sets `USER_DB_BASE_DIR`, `:1348`) through `test_account_lock_postgres.py`'s `lock_db`; the shared PostgreSQL workflow-scheduler store uses `pg_temp_db` with `WORKFLOWS_SCHEDULER_DATABASE_URL`, as `tests/Workflows/test_workflows_scheduler.py:345` does; Jobs tests with the `pg_jobs` marker need `RUN_JOBS=1`. All against the local Docker container. A skipped PostgreSQL test is reported, never counted as passed; `test_account_lock_postgres.py` allows no skips. Scheduled tasks and ACP triggers are per-user or shared SQLite stores on both backends; their sweep runs under a PostgreSQL AuthNZ database in the imported orchestration test.
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106, 2026-11-28).** The local runs are the test evidence, and the PR body says so and lists each run with its pass and skip counts.
- **Shards.** One new test file, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`; `tests/AuthNZ_SQLite` is a directory entry in `.github/workflows/ci.yml` (`:993`). Run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` before the PR.
- **AuthNZ coverage job budget.** The required job runs `tests/AuthNZ_SQLite` at about 38 of 45 minutes before PR 4a (about 6.5 s per test). This PR adds 21 tests there (11 in Task 2 and its repo test, 1 for the exception tuple, 2 in Task 3, 3 in Task 4, 4 in Task 5; about 137 s); check the job's time on PR 4a's merge first (not measured).
- **Gates that fail and the room each has:**
  - `tests/lint/test_function_size_ratchet.py`: `clear_lock` 61, `_clear_once` 21, `redeem_unlock` 34, `validate_token` 50, `create_promotion_request` 85, `create_external_branch_session` 47 (all under 300).
  - `tests/lint/test_layering_contract.py`: `core/AuthNZ/take_back_sweep.py` imports `core.DB_Management`, `core.AuthNZ`, `core.Utils` and `core.Workflows` (the engine, Task 3, imported inside the function) only; an import of `services` raises the `core.AuthNZ -> services` count and fails. `take_back_sweep` does not import `account_lock` (which imports it); it may import `sign_in_alert`, which must never import `account_lock` back.
  - `tests/lint/test_no_raw_sql_in_endpoints.py`: the prototype routes call a service method; new SQL lives in the repos.
  - `tests/lint/test_endpoint_monkeypatch_ratchet.py`: tests patch `blocked_owners.blocked_owner_ids` or core modules, never an endpoint module attribute.
  - `tests/lint/test_noncritical_exception_tuples.py`: `_SWEEP_NONCRITICAL_EXCEPTIONS` has no `BaseException` member.
  - Test quality: `Helper_Scripts/ci/test_quality_triage.py --enforce` flags (`:287-447`) `obj.attr = _TestClass(...)` of a test-defined class, `dependency_overrides[...]` set to one, four or more patch calls in one test of an integration-marked file, and tests whose only asserts compare a list their own nested function appended to. So: `monkeypatch.setattr` with plain functions; every test asserts a stored effect; the tests defined in `test_account_lock_postgres.py` (integration-marked) patch at most three things.
  - OpenAPI: Task 5 changes `NotificationKind`; regenerate with `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --fingerprint apps/packages/api-types/openapi.fingerprint.json --paths apps/packages/api-types/paths.d.ts`, then `--check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` passes.
  - `git diff --check` is clean; no trailing whitespace in any committed file, this plan included.
  - Docs mirror: an edit under `Docs/ADR`, `Docs/Design` or `Docs/API-related` needs `bash Helper_Scripts/refresh_docs_published.sh` and its `Docs/Published` diff in the same commit.
- **No migration.** No column or index is added.
- **SQLite write lock.** None of the new writes runs inside a request transaction: the sweep runs in `clear_lock`, whose statements autocommit through the pool.
- No new dependency, setting or environment variable. Use loguru; log user ids, never tokens, addresses or schedule inputs. Test addresses use `@example.com`.
- **Each task** ends with tests that fail before its change and pass after, then a commit whose message cites `TASK-15683` and ends with the `Co-Authored-By` trailer from the executing session's attribution reminder (second `-m`).
- **Backlog:** edit only with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task edit TASK-15683 ...`; stage with `git add -A backlog/tasks`.
- **Before merge:** the Change summary is waived by the owner for this PR (2026-11-23, session-feature PRs; record it in the PR body). A clean-subagent `/superpowers:requesting-code-review` with its outcome posted on the PR; merge only when CLEAN.

## Review Focus

1. **The shared SQLite scheduler store stays usable after a sweep.** Closing it would break the user's schedules in that process until restart. Task 2 `test_sweep_leaves_the_sqlite_scheduler_store_usable`.
2. **A store that cannot be reached, or raises an unexpected type,** does not fail the take-back, and the owner and the audit event are told. Task 2 `test_a_store_that_fails_is_reported_and_the_take_back_stands`.
3. **A take-back request cancelled part way** leaves the account locked with its take-back still possible, and the next one completes the sweep. Task 2 `test_a_cancelled_take_back_stays_locked_and_the_next_one_sweeps`.
4. **The shared PostgreSQL scheduler store:** a take-back pauses only that user's schedules. Task 2 `test_take_back_pauses_only_that_users_schedules_on_shared_postgres`.
5. **Held webhook retries do not go out after the take-back, and the account's other work is untouched:** the account's workflow retry rows are gone, its meetings dispatches are failed, another user's rows and the account's queued jobs stay. Task 3 `test_take_back_drops_webhook_retries_and_keeps_queued_jobs`.
6. **A workflow run that is mid-step or waiting when the account is taken back does not go on after the unlock:** the account's active runs are cancelled, another user's are not. Task 3 `test_take_back_cancels_the_accounts_active_workflow_runs`.
7. **A workspace share to a user, a team or an organisation made in the window stops working,** and the owner's older shares stay. Task 4 `test_take_back_revokes_workspace_shares_made_in_its_window`.
8. **An intruder's automation name cannot turn the security notice into a phishing message.** Task 5 `test_notice_cuts_and_cleans_automation_names`.

## Files

Create: `core/AuthNZ/take_back_sweep.py`, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`.

Modify (app): `core/Sharing/share_token_service.py`, `core/Prototype_Workspaces/access.py`, `api/v1/endpoints/prototype_workspaces.py`, `core/AuthNZ/account_lock.py`, `core/AuthNZ/repos/telegram_runtime_repo.py`, `core/AuthNZ/repos/prototype_workspaces_repo.py`, `core/AuthNZ/repos/shared_workspace_repo.py`, `api/v1/schemas/reminders_schemas.py`.

Modify (WebUI, Task 5): `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx`, `apps/packages/ui/src/assets/locale/en/settings.json`, `apps/packages/ui/src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`.

Modify (tests): `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, `tests/AuthNZ_SQLite/conftest.py`, `tests/Sharing/test_share_token_service.py`, `tests/PrototypeWorkspaces/test_prototype_link_exchange.py`, `tests/PrototypeWorkspaces/test_prototype_endpoints.py`, `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/Workflows/test_workflows_scheduler.py`.

Modify (records, Task 6): `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `CHANGELOG.md`, `Docs/Published/...`, `apps/packages/api-types/openapi.fingerprint.json` (Task 5; `paths.d.ts` is regenerated but does not change), `backlog/tasks/`.

---

### Task 1: Links of a blocked owner are refused

Owner decision 5: one check for locked and deactivated owners.

**Files:**
- Modify: `core/Sharing/share_token_service.py:98-147` (`validate_token`, just before its `return self._hydrate_legacy_resource_identity(...)`), `core/Prototype_Workspaces/access.py:229-274` (new method after `decode_session_token`), `api/v1/endpoints/prototype_workspaces.py:451`, `:510` (await the new method instead of `decode_session_token`)
- Test: `tests/Sharing/test_share_token_service.py`, `tests/PrototypeWorkspaces/test_prototype_link_exchange.py` (the exchange route), `tests/PrototypeWorkspaces/test_prototype_endpoints.py` (the collaborator-token route; the link-exchange app mounts only the sharing router, so `/api/v1/prototype-sessions` answers 404 there)

**Interfaces:**
- Consumes: `blocked_owners.owner_blocked_async` (PR 4a).
- Produces: `validate_token` returns None when `await owner_blocked_async(candidate.get("owner_user_id"))`. `async def PrototypeAccessService.decode_active_session_token(self, value: str | None) -> dict[str, Any] | None`: `decode_session_token(value)`, then `await self._repo.get_workspace(payload["prototype_workspace_id"])`; None only when the workspace exists and its `owner_user_id` is blocked; a missing workspace returns the payload unchanged so the routes answer it as today. The routes raise `_inactive_prototype_session_error()` on None, as today. The tests patch `blocked_owners.blocked_owner_ids` with a plain function and add no `monkeypatch.setattr` on an endpoint module (the endpoint-monkeypatch ratchet).

- [ ] **Step 1: Write the failing tests.** The workspace owner is user 1 in both prototype test files.

```python
# tests/Sharing/test_share_token_service.py (model: test_validate_token_success, :31)
async def test_validate_token_refuses_a_blocked_owners_link(token_service, monkeypatch):
    raw = (await token_service.generate_token(resource_type="workspace", resource_id="ws-1", owner_user_id=7))["raw_token"]
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    assert await token_service.validate_token(raw) is None
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    assert (await token_service.validate_token(raw))["resource_id"] == "ws-1"

# tests/PrototypeWorkspaces/test_prototype_link_exchange.py (model: test_public_prototype_exchange_revoked_link_returns_404)
def test_public_prototype_exchange_of_a_blocked_owner_returns_404(client, prototype_share_token, monkeypatch):
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({1}))
    resp = client.post(f"/api/v1/sharing/public/{prototype_share_token}/prototype-session", json={"display_name": "Acme PM", "password": "demo-pass"})
    assert resp.status_code == 404
    _assert_prototype_error(resp, category="invalid_or_unavailable_link", frontend_state="link_unavailable", retryable=False)

# tests/PrototypeWorkspaces/test_prototype_endpoints.py, beside test_revoked_collaborator_session_token_returns_403 (:428)
def test_collaborator_session_token_of_a_blocked_owner_is_refused(self, client, test_services, monkeypatch):
    workspace, _ = _seed_workspace(test_services, title="Blocked owner prototype")
    access_context = _seed_external_access(test_services, prototype_workspace_id=workspace["id"])
    body = {"session_token": access_context.session_token, "request_nonce": "req_blocked_owner_1"}
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({1}))
    refused = client.post("/api/v1/prototype-sessions", json=body)
    assert refused.status_code == 403
    _assert_prototype_error(refused, category="inactive_session", frontend_state="session_inactive", retryable=False)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    assert client.post("/api/v1/prototype-sessions", json={**body, "request_nonce": "req_blocked_owner_2"}).status_code == 202
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/Sharing/test_share_token_service.py tldw_Server_API/tests/PrototypeWorkspaces/test_prototype_link_exchange.py tldw_Server_API/tests/PrototypeWorkspaces/test_prototype_endpoints.py`. Expected: the blocked link validates and the blocked token gets 202.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t1 tldw_Server_API/tests/Sharing tldw_Server_API/tests/PrototypeWorkspaces tldw_Server_API/tests/lint/test_no_raw_sql_in_endpoints.py tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(sharing): public links and prototype collaborator tokens of a locked or deactivated owner are refused (TASK-15683)`.

### Task 2: The take-back pauses the account's automations and removes recent Telegram links (TASK-15683 AC 3 after Task 6's renumbering)

Owner decision 1: every enabled or configured automation of the account is paused, whatever its age.

**Files:**
- Create: `core/AuthNZ/take_back_sweep.py`, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`
- Modify: `core/AuthNZ/account_lock.py` `_clear_once` (`:259-279`), `clear_lock` (`:293-353`), `core/AuthNZ/repos/telegram_runtime_repo.py` (method after `delete_actor_link`, `:595`), `tests/AuthNZ_SQLite/_account_lock_fixtures.py` (the fixture), `tests/AuthNZ_SQLite/conftest.py` (its import)
- Test: the new file; `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py` (Telegram repo test); add the names marked below, and the fixture, to `tests/AuthNZ/integration/test_account_lock_postgres.py`'s imports; `tests/Workflows/test_workflows_scheduler.py` (shared PostgreSQL store)

**Interfaces:**
- Produces first, in `tests/AuthNZ_SQLite/_account_lock_fixtures.py` (B-1): `@pytest.fixture(autouse=True) def take_back_stores_in_tmp(tmp_path, monkeypatch)`, which sets `USER_DB_BASE_DIR` to `tmp_path / "user_databases"` in the environment and in the app settings, as `tests/AuthNZ_SQLite/conftest.py:43-45` does; `ACP_SESSIONS_DB_PATH` to `tmp_path / "acp_sessions.db"`; `JOBS_DB_PATH` to `tmp_path / "jobs.db"` with `JOBS_DB_URL` removed; removes `WORKFLOWS_SCHEDULER_DATABASE_URL` and `WORKFLOWS_SCHEDULER_SQLITE_PATH`; and patches `DB_Manager.single_user_workflows_path` (`core/DB_Management/DB_Manager.py:169-173`, the default `create_workflows_database` uses, computed at import) to `tmp_path / "workflows.db"`. `tests/AuthNZ_SQLite/conftest.py` imports it (`# noqa: F401 - autouse fixture`), so it applies to every test of that directory; `test_account_lock_postgres.py` imports it the same way. Fixtures that set `USER_DB_BASE_DIR` themselves (`owner_db`, `two_user_client`, `isolated_test_environment`) also point under the test's `tmp_path`.
- Produces, in `take_back_sweep.py`:
  - `@dataclass(frozen=True) class PausedItem: kind: str; item_id: str; name: str` with kinds `"workflow_schedule"`, `"scheduled_task"`, `"agent_trigger"` and `"workflow_run"` (Task 3; a cancelled run, not a paused one).
  - `@dataclass class SweepReport: since: datetime | None = None; paused: list[PausedItem] = field(default_factory=list); removed: dict[str, int] = field(default_factory=dict); not_checked: set[str] = field(default_factory=set); checked: set[str] = field(default_factory=set)` with removed kinds `"telegram_link"` (this task), `"webhook_retry"` (Task 3), `"share_link"`, `"workspace_share"`, `"shared_actor"` (Task 4), kept a free-form dict so a later kind (the MFA PR's enrolments) needs no schema change, and `def audit_metadata(self) -> dict[str, Any]` returning `{"paused": {kind: [item_id, ...]}, "removed": dict(self.removed), "not_checked": sorted(self.not_checked)}`.
  - `def pause_workflow_schedules(user_id: int) -> list[PausedItem]`: `WorkflowsSchedulerDB(user_id=user_id)`, page `list_all_schedules(user_id=str(user_id), limit=200, offset=...)` until a short page, `update_schedule(s.id, {"enabled": False})` for each enabled one. In a `finally`, `db.backend.get_pool().close_all()` only when `db.backend.config.backend_type == BackendType.POSTGRESQL`; a SQLite backend is the process-wide shared instance and is never closed.
  - `def pause_scheduled_tasks(user_id: int) -> list[PausedItem]`: `ScheduledTasksDatabase.for_user(user_id)`; none when its file does not exist or `schema_present()` is False; otherwise `rows, _total = db.list_definitions(user_id, lifecycle="configured", limit=200, offset=...)` paged until a short page, and per row `update_definition(owner_id=user_id, definition_id=d.id, patch={"lifecycle": "paused", "updated_by": TAKE_BACK_ACTOR})` and `create_audit_event(owner_id=user_id, definition_id=d.id, event_type="definition.paused", actor=TAKE_BACK_ACTOR, summary="Paused by an account take-back", before={"lifecycle": "configured"}, after={"lifecycle": "paused"})`, with `TAKE_BACK_ACTOR = "account-take-back"`. Paging with `offset` stays at 0 while rows are paused (a paused row leaves the `configured` filter).
  - `def disable_agent_triggers(user_id: int) -> list[PausedItem]`: `db = ACPSessionsDB()`, `db.list_webhook_triggers(user_id)` and `db.update_webhook_trigger(t["id"], {"enabled": 0})` for each enabled one, in a `try` whose `finally` calls `db.close()` (its thread-local connection is otherwise never closed; the sweep runs it on a pool thread, so each take-back would leak one, `ACP_Sessions_DB.py:310-321`, `:2295`).
  - `async def sweep_account(user_id: int, *, since: datetime, report: SweepReport) -> None`: runs each kind on its own, in this order: workflow schedules, scheduled tasks, agent triggers (the sync ones through `asyncio.to_thread`), Telegram links (`TelegramRuntimeRepo(db_pool=await get_db_pool()).delete_actor_links_for_user_since(auth_user_id=user_id, since=since)`, added to `report.removed["telegram_link"]`), then webhook retries and active workflow runs (Task 3), then window links (Task 4). An error in `_SWEEP_NONCRITICAL_EXCEPTIONS` (see "Decisions the plan makes") is logged (`"Take-back sweep of user {}: {} not checked ({})"`, WARNING) and adds its kind to `report.not_checked`; a kind that completes removes itself from `report.not_checked` and is added to `report.checked: set[str]`, and a later failure of a kind already in `checked` is logged but not added to `not_checked` (an earlier attempt did it). Items found are appended to `report.paused`; a later attempt finds them already paused and adds nothing. The kind order and the final list are in the Task 3 and Task 4 interfaces.
- Produces, in `telegram_runtime_repo.py`: `async def delete_actor_links_for_user_since(self, *, auth_user_id: int, since: datetime) -> int`. Deletes `telegram_actor_links` rows of `auth_user_id` with `updated_at` after `since` (an upsert that re-binds a Telegram user changes `auth_user_id` and `updated_at`, not `created_at`, `:443-514`) and every `telegram_pairing_codes` row of `auth_user_id` with `consumed_at IS NULL`. PostgreSQL compares with the naive UTC value of `since` (`_normalize_datetime_for_postgres`, the column is `TIMESTAMP WITHOUT TIME ZONE`); SQLite with `datetime(updated_at) > datetime(?)` and `since.isoformat()`. A missing table (`asyncpg.UndefinedTableError`, or `sqlite3.OperationalError` whose message starts with `no such table`) counts as no rows. Returns the number of links deleted, read as `delete_actor_link` reads it (`:595-632`): the `DELETE n` status string on PostgreSQL, `cursor.rowcount` on SQLite (or `RETURNING id` and a count). The sweep never calls `ensure_tables()`, so the missing-table branch is the normal path on a fresh SQLite database.
- Produces, in `account_lock.py`: `async def clear_lock(user_id: int, *, take_back: str | None = None, sweep: SweepReport | None = None) -> datetime | None`. With both `take_back` and `sweep`, it sets `sweep.since = since` after computing it (`:312-320`), and `_clear_once(..., take_back=take_back, sweep=sweep)` calls `await sweep_account(user_id, since=since, report=sweep)` at step 5, before `_take_address_back`. Without `sweep` nothing new runs, so the existing take-back tests and the administrator and console unlocks are unchanged. Call `blocked_owners.invalidate()` after each `users.force_security_lock(...)` (`:337`, `:345`; none exists there today).

- [ ] **Step 1: Write the failing tests.**

```python
# tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py
"""TASK-15683: a take-back pauses the account's automations and removes what an intruder set up."""
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (  # noqa: F401 - fixtures
    NEW, OLD, _move_email, _row, lock_db, owner_db,
)

def _arrange(user_id, other_id, tmp_path, monkeypatch):
    """For user_id and other_id: two enabled workflow schedules (one with acp_config_json), one disabled schedule,
    one configured definition (model: _create_definition, tests/Notifications/test_automation_definition_feed.py:75),
    one enabled ACP trigger (ACPSessionsDB().create_webhook_trigger). ACP_SESSIONS_DB_PATH -> tmp_path/acp.db."""

async def _take_back(lock_db):
    await _move_email(lock_db, NEW)
    report = SweepReport()
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=report) is not None
    return report

async def test_take_back_opens_no_database_outside_the_test_directory(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    opened, real_connect = [], sqlite3.connect
    def _recording(database, *args, **kwargs):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)
    monkeypatch.setattr(sqlite3, "connect", _recording)
    report = await _take_back(lock_db)
    paths = [p.removeprefix("file:").split("?")[0] for p in opened]
    paths = [p for p in paths if p != ":memory:"]  # drop in-memory opens after normalising a file: URI
    assert paths and report.not_checked == set()
    assert all(Path(p).resolve().is_relative_to(tmp_path.resolve()) for p in paths), paths

async def test_take_back_pauses_schedules_definitions_and_triggers(lock_db, monkeypatch, tmp_path):  # also on PostgreSQL
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    report = await _take_back(lock_db)
    assert [s.enabled for s in _schedules(lock_db.user_id)] == [False, False, False]
    assert (_definition(lock_db.user_id).lifecycle, _definition(lock_db.user_id).updated_by) == ("paused", "account-take-back")
    assert ACPSessionsDB().list_webhook_triggers(lock_db.user_id)[0]["enabled"] == 0
    assert sorted(p.kind for p in report.paused) == ["agent_trigger", "scheduled_task", "workflow_schedule", "workflow_schedule"]
    assert report.not_checked == set()
    # the other user's schedules, definition and trigger are unchanged

async def test_sweep_leaves_the_sqlite_scheduler_store_usable(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    sid = _schedules(lock_db.user_id)[0].id
    await _take_back(lock_db)
    assert WorkflowsSchedulerDB(user_id=lock_db.user_id).get_schedule(sid).enabled is False  # raised DatabaseError before

async def test_plain_unlock_pauses_nothing(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    await lock_user(lock_db.user_id); await unlock_user(lock_db.user_id)
    # assert every schedule, definition and trigger is still enabled or configured

async def test_owner_resumes_a_paused_definition(lock_db, monkeypatch, tmp_path):
    # after _take_back, ScheduledTaskAutomationService.resume_definition(owner_id=..., actor="user", definition_id=...)
    # returns lifecycle "configured" (tests may import services)

async def test_a_store_that_fails_is_reported_and_the_take_back_stands(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    def _bad_path(_user_id):
        raise StoragePathValidationError("bad user path")
    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _bad_path)
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"workflow_schedule"}
    assert {p.kind for p in report.paused} == {"scheduled_task", "agent_trigger"}

async def test_an_authnz_database_error_is_reported_and_the_take_back_stands(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    async def _no_pool():
        raise AuthnzDatabaseError("pool unavailable")  # core.exceptions.DatabaseError, a UserRegistrationException
    monkeypatch.setattr(take_back_sweep, "get_db_pool", _no_pool)  # the Telegram step's pool
    report = await _take_back(lock_db)
    user = await _row(lock_db)
    assert user["security_locked_at"] is None and user["email"] == OLD
    assert report.not_checked == {"telegram_link"}
    assert {p.kind for p in report.paused} == {"workflow_schedule", "scheduled_task", "agent_trigger"}

async def test_a_cancelled_take_back_stays_locked_and_the_next_one_sweeps(lock_db, monkeypatch, tmp_path):
    _arrange(lock_db.user_id, lock_db.user_id + 1000, tmp_path, monkeypatch)
    await _move_email(lock_db, NEW)
    real = take_back_sweep.disable_agent_triggers
    def _cancelled(_user_id):
        raise asyncio.CancelledError()
    monkeypatch.setattr(take_back_sweep, "disable_agent_triggers", _cancelled)
    with pytest.raises(asyncio.CancelledError):
        await clear_lock(lock_db.user_id, take_back=OLD, sweep=SweepReport())
    user = await _row(lock_db)
    assert user["security_locked_at"] is not None and user["previous_email"] == OLD
    monkeypatch.setattr(take_back_sweep, "disable_agent_triggers", real)
    report = SweepReport()
    assert await clear_lock(lock_db.user_id, take_back=OLD, sweep=report) is not None
    assert [p.kind for p in report.paused] == ["agent_trigger"]  # the rest were paused by the first attempt

async def test_inside_the_sweep_the_account_reads_as_blocked_in_this_process(lock_db, monkeypatch, tmp_path):
    seen = []
    def _probe(user_id):
        seen.append(blocked_owners.owner_blocked(user_id))  # runs in the to_thread worker: an inline read
        return []
    assert not await owner_blocked_async(lock_db.user_id)  # the cache now holds the unlocked account
    monkeypatch.setattr(take_back_sweep, "pause_workflow_schedules", _probe)
    report = await _take_back(lock_db)
    assert seen == [True] and report.not_checked == set()  # force_security_lock invalidated the cache

async def test_take_back_removes_only_the_telegram_links_of_its_window(lock_db, monkeypatch, tmp_path):
    # through a real take-back: _move_email stamps the email change just now, so the window opens 7 days ago;
    # one Telegram link bound now and one bound 30 days ago (upsert_actor_link(now=...)) for the account
    report = await _take_back(lock_db)
    assert report.removed["telegram_link"] == 1
    # and the 30-day-old link is still listed by list_actor_links

async def test_a_take_back_that_gives_up_leaves_the_automations_paused(lock_db, monkeypatch, tmp_path):
    # the compare-and-set patched to lose every time, as
    # test_take_back_that_never_wins_its_compare_and_set_gives_up_with_the_account_locked (:569) does
    # assert clear_lock returns None, the account is locked, and the automations are paused (a known limit)

# tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py; add the name to test_account_lock_postgres.py's import list
async def test_take_back_removes_telegram_links_bound_since_its_window(lock_db) -> None:
    repo = TelegramRuntimeRepo(db_pool=lock_db.pool); await repo.ensure_tables()
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=11, auth_user_id=lock_db.user_id)
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=12, auth_user_id=lock_db.user_id,
                                 now=datetime.now(timezone.utc) - timedelta(days=30))
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=13, auth_user_id=lock_db.user_id + 1000)
    # one unconsumed pairing code for lock_db.user_id through repo.create_pairing_code(...)
    removed = await repo.delete_actor_links_for_user_since(auth_user_id=lock_db.user_id,
                                                           since=datetime.now(timezone.utc) - timedelta(days=8))
    links = await repo.list_actor_links(scope_type="org", scope_id=1)
    assert removed == 1 and sorted(l["telegram_user_id"] for l in links) == [12, 13]
    # and consume_pairing_code(...) of that code returns None

# tests/Workflows/test_workflows_scheduler.py
def test_take_back_pauses_only_that_users_schedules_on_shared_postgres(pg_temp_db, monkeypatch):
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", pg_temp_db["dsn"])
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    # one enabled schedule for "7" (sid7) and one for "8" (sid8) in the shared store
    assert [p.item_id for p in pause_workflow_schedules(7)] == [sid7]
    # reading back: sid7 disabled, sid8 enabled; close the test's own PostgreSQL pool in a finally
```

`_schedules` and `_definition` are small readers in the new file. Write the fixture and `test_take_back_opens_no_database_outside_the_test_directory` first. Without the fixture, `ACPSessionsDB()` opens `tldw_Server_API/Databases/acp_sessions.db` (its default, `core/DB_Management/ACP_Sessions_DB.py:293-299`), `JobManager()` `<project>/Databases/jobs.db` (`core/Jobs/migrations.py:1361-1371`) and `create_workflows_database()` the single user's workflows file under the repository's databases; the test fails on any such path (never run it without the fixture to see that). `owner_db` sets `USER_DB_BASE_DIR`; on PostgreSQL `isolated_test_environment` does (`tests/AuthNZ/conftest.py:1348`). Add `test_take_back_pauses_schedules_definitions_and_triggers` to `test_account_lock_postgres.py`'s import list too, so the orchestration also runs with a PostgreSQL AuthNZ database (its per-user stores are SQLite there as well).

- [ ] **Step 2: Run, expect FAIL.** `run_py t2 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`. Expected: `ModuleNotFoundError: ... core.AuthNZ.take_back_sweep` and `AttributeError: ... delete_actor_links_for_user_since`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t2 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py`, then `run_py t2pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/Workflows/test_workflows_scheduler.py`, then `run_py t2lint tldw_Server_API/tests/lint/test_layering_contract.py tldw_Server_API/tests/lint/test_noncritical_exception_tuples.py tldw_Server_API/tests/lint/test_function_size_ratchet.py`. Expected: all pass; no PostgreSQL skips.
- [ ] **Step 5: Commit** `feat(authnz): a take-back pauses the account's automations and drops its recent Telegram links (TASK-15683)`.

### Task 3: The take-back drops the webhook retries the pause held and cancels the account's active workflow runs

Owner decision 3: webhook retries are dropped and queued jobs are left alone. The 2026-11-29 ruling adds the cancel of active workflow runs: PR 4a cancels a blocked owner's run only at a start, resume or step-attempt boundary, so a run that is mid-step, waiting for a human or an approval, or queued in a process would otherwise go on after the unlock.

**Files:**
- Modify: `core/AuthNZ/take_back_sweep.py`
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`

**Interfaces:**
- Consumes: `SweepReport`, `PausedItem`, `sweep_account` (Task 2); `blocked_owners.OWNER_BLOCKED_REASON`.
- Produces: `def drop_webhook_retries(user_id: int) -> int`: the workflows database (`create_workflows_database(backend=get_content_backend_instance())`, as the DLQ worker opens it, `services/workflows_webhook_dlq_service.py:225-226`), page `list_webhook_dlq_all(limit=100, offset=...)` with the offset advancing by the rows kept, and `delete_webhook_dlq(dlq_id=...)` for each row whose run's `user_id` (a string) is the account. Then, when the user's media database file exists (`DatabasePaths.get_user_base_directory(user_id) / DatabasePaths.MEDIA_DB_NAME`, as `meetings_webhook_dlq_service.py:76` resolves it; `MeetingsDatabase.for_user(user_id)` is the same), `MeetingsDatabase.for_user(user_id)` and, for statuses `queued` and `retrying`, `list_integration_dispatches(status=..., user_id=..., limit=200, offset=...)` (200 is the clamp) and `update_integration_dispatch(dispatch_id=..., status="failed", attempts=row["attempts"], last_error="account_taken_back", user_id=user_id)`. A `processing` dispatch (claimed, its worker gone) is untouched. Returns the total. It reads every DLQ row of every user and each row's run: acceptable at today's sizes (rows exist only for failed deliveries); an index by owner would be the fix if it grows. Closing (2026-11-29): the `MeetingsDatabase` is closed with `close_connection()` in a `finally`; the `WorkflowsDatabase` is closed with `close()` in a `finally` only when `db.backend_type != BackendType.POSTGRESQL`, because on PostgreSQL `close()` calls `close_all()` on the shared content pool (`Workflows_DB.py:653-663`, `_using_backend()`), the opposite of the scheduler store's rule. The test patch of `DB_Manager.single_user_workflows_path` is applied after any `reset_content_backend` (`DB_Manager.py:287` re-derives it), or the test passes `db_path=`.
- Produces: `def cancel_active_workflow_runs(user_id: int) -> list[PausedItem]`: `db = create_workflows_database(backend=get_content_backend_instance())` (closed as above), `WorkflowsDatabase.list_runs(tenant_id="default", user_id=str(user_id), statuses=["queued", "running", "paused", "waiting_human", "waiting_approval"], limit=100, offset=...)` (`Workflows_DB.py:2060`; the sweep's tenant is `"default"`, the tenant the schedulers use, `services/workflows_scheduler.py:315`, because the users table holds no tenant claim; a run created under another tenant claim is not reached, a known limit), paged until a short page with the offset advancing by the runs kept, and for each run `WorkflowEngine(db=db).cancel(run.run_id, reason=blocked_owners.OWNER_BLOCKED_REASON)` (the engine import is inside the function; `core.AuthNZ -> core.Workflows` is not a banned pair). A run whose cancel returns `"applied"` is listed as `PausedItem("workflow_run", run.run_id, run.run_id)` (`WorkflowRun` has no name field; the notice shows run ids); `"already_applied"` is not listed. The engine takes the cancel on a run mid-step as a request, stopped at its next boundary, and wakes a waiting run (the waiting step before it may run once). The account is locked, so the engine sends no completion webhook for these runs (`engine.py`, the `owner_blocked` reason).
- `sweep_account` runs `drop_webhook_retries` as kind `"webhook_retry"` (count into `report.removed`) and `cancel_active_workflow_runs` as kind `"workflow_run"` (items into `report.paused`), each through `asyncio.to_thread`.

- [ ] **Step 1: Write the failing tests.**

```python
async def test_take_back_drops_webhook_retries_and_keeps_queued_jobs(lock_db, monkeypatch, tmp_path):
    jm = JobManager()  # JOBS_DB_PATH from take_back_stores_in_tmp
    queued = jm.create_job(domain="chatbooks", queue="default", job_type="export", payload={}, owner_user_id=str(lock_db.user_id))
    # in the workflows database the fixture points at: one run of the account with a DLQ row and one run of another
    # user with a DLQ row (arranged as tests/Workflows/test_webhook_dlq_worker.py does);
    # in the account's media database: one queued and one retrying meetings dispatch
    report = await _take_back(lock_db)
    assert report.removed["webhook_retry"] == 3
    assert jm.get_job(queued["id"])["status"] == "queued"
    # assert the account's DLQ row is gone, the other user's row is still there,
    # and both meetings dispatches are failed with last_error "account_taken_back"

async def test_take_back_cancels_the_accounts_active_workflow_runs(lock_db, monkeypatch, tmp_path):
    # in the workflows database the fixture points at: runs of the account in status "running" and "waiting_human",
    # a "succeeded" run of the account, and a "running" run of another user (tenant "default", db.create_run as
    # tests/Workflows/test_webhook_dlq_worker.py arranges its runs)
    report = await _take_back(lock_db)
    assert sorted(p.item_id for p in report.paused if p.kind == "workflow_run") == sorted([running_id, waiting_id])
    # reading back: both runs have status "cancelled" and status_reason "owner_blocked"; the succeeded run is still
    # "succeeded"; the other user's run is still "running"; report.not_checked == set()
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: the retry rows remain, the dispatches are still due and the runs are still active.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t3 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/lint/test_layering_contract.py`; all pass.
- [ ] **Step 5: Commit** `feat(authnz): a take-back drops the account's pending webhook retries and cancels its active workflow runs (TASK-15683)`.

### Task 4: The take-back revokes links, workspace shares and collaborators made in its window

Owner decision 4: revoke them; the 2026-11-29 ruling adds workspace shares to a user, a team or an organisation (`shared_workspaces`), the same class.

**Files:**
- Modify: `core/AuthNZ/take_back_sweep.py`, `core/AuthNZ/repos/prototype_workspaces_repo.py` (method after `revoke_shared_actor`, `:505-521`), `core/AuthNZ/repos/shared_workspace_repo.py` (method after `list_shares_for_workspace`, `:307-336`)
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py` (also imported by `test_account_lock_postgres.py`: all these stores are in the AuthNZ database)

**Interfaces:**
- Produces, in `prototype_workspaces_repo.py`: `async def list_active_shared_actors_for_owner(self, *, owner_user_id: int) -> list[dict[str, Any]]`: `SELECT a.id, a.display_name, a.created_at FROM prototype_shared_actors a JOIN prototype_workspaces w ON w.id = a.prototype_workspace_id WHERE w.owner_user_id = ? AND a.revoked_at IS NULL`, through `self.db_pool.fetchall(...)` with each row mapped by `self._row_to_dict` (the repo has no `fetchall` of its own, `:255`, `:442`, `:711`).
- Produces, in `shared_workspace_repo.py`: `async def list_active_shares_for_owner(self, owner_user_id: int) -> list[dict[str, Any]]`: the select list of `list_shares_for_workspace` from `shared_workspaces WHERE owner_user_id = ? AND revoked_at IS NULL ORDER BY created_at DESC`, rows mapped with `_normalize_share_row(self._row_to_dict(r))` as that method does. Revocation is the existing `revoke_share(share_id: int) -> bool` (`:384`).
- Produces, in `take_back_sweep.py`: `async def revoke_window_links(user_id: int, *, since: datetime) -> tuple[int, int, int]`: share tokens from `SharedWorkspaceRepo(db_pool).list_tokens_for_user(user_id)` with no `revoked_at` and a `created_at` inside the window go through `revoke_token(id)`; workspace shares from `list_active_shares_for_owner(user_id)` inside the window go through `revoke_share(id)`; shared actors from `list_active_shared_actors_for_owner` inside the window go through `revoke_shared_actor(id)`. Returns `(share_links, workspace_shares, shared_actors)`. A row is inside the window when `parse_iso_utc(created_at)` is greater than `since` **or is None** (a blank or unparseable value is revoked: `None > since` would raise `TypeError`, abort the whole kind and leave the intruder's row, `core/Utils/iso_datetime.py:21-35`). The time filter is in Python, so the same code runs on both backends (`parse_iso_utc` accepts the PostgreSQL `datetime` and the SQLite ISO text). `sweep_account` runs it as kinds `"share_link"`, `"workspace_share"` and `"shared_actor"`. No `share_audit_log` entry is written (a known limit: the owner's share audit does not show why a link stopped).

- [ ] **Step 1: Write the failing tests.**

```python
async def test_take_back_revokes_links_and_collaborators_made_in_its_window(lock_db):  # also on PostgreSQL
    # through ShareTokenService on lock_db.pool: one token for lock_db.user_id now, one aged 30 days
    # (lock_db.age("share_tokens", "created_at", id, timedelta(days=30))), one for another user;
    # one prototype workspace of lock_db.user_id with one shared actor now and one aged 30 days
    report = await _take_back(lock_db)
    assert report.removed["share_link"] == 1 and report.removed["shared_actor"] == 1
    # assert the new token and the new actor have revoked_at set, the aged ones and the other user's token do not

async def test_take_back_revokes_workspace_shares_made_in_its_window(lock_db):  # also on PostgreSQL
    # through SharedWorkspaceRepo(lock_db.pool).create_share(...): one share of lock_db.user_id's workspace to a user
    # now, one to a team now, one aged 30 days (lock_db.age("shared_workspaces", "created_at", id, timedelta(days=30))),
    # one made by another owner now
    report = await _take_back(lock_db)
    assert report.removed["workspace_share"] == 2
    # assert the two new shares have revoked_at set; the aged share and the other owner's share do not

async def test_a_row_with_an_unparseable_created_at_is_revoked(lock_db):
    # a share token whose created_at is set to "" (lock_db.age or a direct update through lock_db.pool)
    report = await _take_back(lock_db)
    assert report.removed["share_link"] == 1 and report.not_checked == set()
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: nothing revoked.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`, then `run_py t4pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`; all pass, no skips.
- [ ] **Step 5: Commit** `feat(authnz): a take-back revokes the share links, workspace shares and prototype collaborators made in its window (TASK-15683)`.

### Task 5: The owner is told and the removal is audited (TASK-15683 AC 4 after Task 6's renumbering)

**Files:**
- Modify: `api/v1/schemas/reminders_schemas.py:100-118` (`NotificationKind`), `core/AuthNZ/take_back_sweep.py`, `core/AuthNZ/account_lock.py` `redeem_unlock` (`:378-411`), `apps/packages/api-types/openapi.fingerprint.json` (and `paths.d.ts`, regenerated, unchanged), `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx` (the English fallback of `settings:activeSessions.takenBackBody`, `:285`), `apps/packages/ui/src/assets/locale/en/settings.json` (`takenBackBody`, `:514`)
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`, `apps/packages/ui/src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx` (`shows the take-back notice with the authenticator sentence`, `:121`)

**Interfaces:**
- Consumes: `SweepReport` (Task 2).
- Produces: `"account_taken_back"` in `NotificationKind`, with a comment naming its writer. In `take_back_sweep.py`: `ACCOUNT_TAKEN_BACK_KIND = "account_taken_back"`, `ACCOUNT_TAKEN_BACK_TITLE = "Your account was taken back"`; `def take_back_notice_message(report: SweepReport) -> str`; `async def write_take_back_notice(user_id: int, report: SweepReport, *, valid_after: datetime) -> bool`, which writes through `CollectionsDatabase.for_user(user_id=user_id)` and `create_user_notification(kind=..., title=..., message=..., severity="warning", source_domain="auth_session", link_type="settings_route", link_url="/settings/sessions", dedupe_key=f"account_taken_back:{user_id}:{int(valid_after.timestamp())}")` in `asyncio.to_thread`, as `sign_in_alert._write_in_user_db` does (`core/AuthNZ/sign_in_alert.py:141-143`); a failure in `SIGN_IN_ALERT_NONCRITICAL_EXCEPTIONS` is logged and returns False.
- Produces, in `redeem_unlock`: `report = SweepReport() if take_back is not None else None`; `valid_after = await clear_lock(user_id, take_back=take_back, sweep=report)`; return False when None; the audit metadata gains `**report.audit_metadata()` when `report` is not None; after the audit write, `await write_take_back_notice(user_id, report, valid_after=valid_after)` on a take-back only.
- Message (exact copy, parts joined by single spaces):
  1. `"Your sessions were ended, your password was replaced (set a new one with Forgot password), and API keys created since {since:%Y-%m-%d} were suspended. SSO links added since then were removed."`
  2. When any removed kind has a count and is not in `not_checked`: `"Also removed: {parts}."` with parts from `telegram_link` `"{n} Telegram link(s)"`, `share_link` `"{n} public link(s)"`, `workspace_share` `"{n} workspace share(s)"`, `shared_actor` `"{n} prototype collaborator(s)"`, `webhook_retry` `"{n} pending webhook retry(ies)"`, joined by `", "`, zero counts left out.
  3. When `paused` holds any workflow schedule, scheduled task or agent trigger: `"These automations were paused; review each before you turn it back on: workflow schedules: {names}; scheduled tasks: {names}; agent triggers: {names}."` (plus, when runs were cancelled, `" Workflow runs cancelled: {run ids}."` as its own sentence, at most 10 ids followed by `", and {k} more"`) listing only kinds with items, names joined by `", "`, each name cut to 60 characters with control characters and line breaks replaced by a space, at most 10 per kind followed by `", and {k} more"`, and the sentence `"Names are shown as they were typed."` when any name is listed; then, when agent triggers were paused, `"Change an agent trigger's secret before you turn it back on."`. When it holds none of those, `"No automations were active."` (a cancelled-runs sentence still follows).
  4. When `not_checked` is not empty: `"Could not check {kinds}; review them yourself."` with `workflow_schedule` "workflow schedules", `scheduled_task` "scheduled tasks", `agent_trigger` "agent triggers", `telegram_link` "Telegram links", `workflow_run` "workflow runs", `webhook_retry` "webhook retries", `share_link` "public links", `workspace_share` "workspace shares", `shared_actor` "prototype collaborators", joined by `", "`.

- [ ] **Step 1: Write the failing tests.** Also change `test_take_back_opens_no_database_outside_the_test_directory` (Task 2) to take the account back through `redeem_unlock` with a take-back payload, so the notice's per-user database is checked too.

```python
def test_notice_names_what_was_paused_and_what_could_not_be_checked():
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_schedule", "s1", "Nightly"),
                                 *(PausedItem("agent_trigger", f"t{i}", f"T{i}") for i in range(12))],
                         removed={"telegram_link": 0, "share_link": 2}, not_checked={"scheduled_task"})
    text = take_back_notice_message(report)
    assert "since 2026-11-20" in text and "Forgot password" in text
    assert "Also removed: 2 public link(s)." in text and "Telegram" not in text
    assert "workflow schedules: Nightly;" in text and "T9, and 2 more" in text and "scheduled tasks:" not in text
    assert "Change an agent trigger's secret" in text
    assert text.endswith("Could not check scheduled tasks; review them yourself.")

def test_notice_cuts_and_cleans_automation_names():
    long_name = "Your account is safe\nvisit https://evil.example/restore " + "x" * 100
    report = SweepReport(since=datetime(2026, 11, 20, tzinfo=timezone.utc),
                         paused=[PausedItem("workflow_schedule", "s1", long_name)])
    text = take_back_notice_message(report)
    assert "\n" not in text and "Names are shown as they were typed." in text
    assert long_name[:60].replace("\n", " ") in text and long_name[:61].replace("\n", " ") not in text

async def test_take_back_writes_one_inbox_notice_and_the_audit_lists_it(two_user_client, lockable, monkeypatch, tmp_path):
    # await _set_email(ctx.alice_id, INTRUDER, previous=OWNER), with _set_email, OWNER and INTRUDER imported from
    # tests/AuthNZ_SQLite/test_account_unlock_sqlite.py (:42, :60); one enabled workflow schedule named "Nightly" for alice;
    # lock_user(ctx.alice_id); POST /api/v1/auth/magic-link/request {"email": OWNER} mails the take-back link;
    # redeem unlock_token_from(lockable, OWNER) through POST /api/v1/auth/magic-link/verify and sign in with its tokens
    body = ctx.client.get("/api/v1/notifications", headers=bearer(tokens)).json()
    notices = [n for n in body["items"] if n["kind"] == "account_taken_back"]
    assert len(notices) == 1 and "Nightly" in notices[0]["message"]
    # and the stored auth.account.unlocked event's metadata has paused["workflow_schedule"] == [<the schedule id>]
    # (read with the real audit service, as test_cap_eviction_is_audited in test_account_lock_enforcement_sqlite.py does)

async def test_a_failed_notice_write_does_not_fail_the_take_back(lock_db, monkeypatch, tmp_path):
    # CollectionsDatabase.for_user patched to raise OSError; redeem_unlock on a take-back link returns True
    # and the account is unlocked with OLD as its email
```

`items` is `NotificationsListResponse`'s list field (`reminders_schemas.py:147-153`).

- [ ] **Step 1b: The security page points to the inbox.** In `ActiveSessionsSettings.test.tsx`, extend `shows the take-back notice with the authenticator sentence` (`:121`) with `expect(screen.getByText(/What the take-back paused or removed is listed in your notifications\./)).toBeInTheDocument()`; it fails before the change. Append the sentence `What the take-back paused or removed is listed in your notifications.` (one space after the existing last sentence) to `settings:activeSessions.takenBackBody` in `en/settings.json` and to the English fallback string at `ActiveSessionsSettings.tsx:285`, with no link (the component has none to the notifications page); English only (the other 17 locales fall back to it). A later pull request (the MFA change) also edits this notice and `take_back_notice_message` part 1; this plan changes only that one sentence and does not thread `sweep` into `_take_address_back`. Run it with `cd apps/packages/ui && bun run test src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx` (`"test": "vitest run"`), one process at a time.
- [ ] **Step 2: Run, expect FAIL.** `run_py t5 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: `ImportError: take_back_notice_message`; before the Literal change the inbox test fails with a 500.
- [ ] **Step 3: Implement** as in Interfaces, then regenerate the OpenAPI files (command in Global Constraints).
- [ ] **Step 4: Run, expect PASS.** `run_py t5 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/Notifications`, then the OpenAPI `--check` command, then the `ActiveSessionsSettings` vitest run of Step 1b. Expected: all pass.
- [ ] **Step 5: Commit** `feat(authnz): the owner's inbox and the audit event say what a take-back paused and removed (TASK-15683)`.

### Task 6: Records, criteria, verification, follow-up task, pull request (TASK-15683)

**Files:** the records in Files; `backlog/tasks/`.

- [ ] **Step 1: Criteria 1 and 2.** The tool cannot edit a criterion in place; it removes and adds (`tools/backlog-py/src/backlog_py/cli/main.py:40-45`: `--ac`, `--remove-ac`, `--append-notes`, `--check-ac`, `--final-summary`, `--dep`, which replaces the list). Both criteria 1 and 2 are reworded, because criterion 1 ("created inside the take-back window") no longer states what is built (owner decision 1 pauses everything whatever its age; links, workspace shares, collaborators, retries and active runs are added): `task edit TASK-15683 --remove-ac 2 --remove-ac 1 --ac "On a take-back, the account's workflow schedules, scheduled-task definitions and agent triggers are paused whatever their age, its active workflow runs are cancelled, and Telegram links, share links, workspace shares and prototype collaborators made inside the take-back window are removed or revoked and its pending webhook retries dropped, proven by tests on SQLite and PostgreSQL" --ac "The owner is told what was removed by an inbox notification, and the removal is audited" --dep TASK-15679 --dep TASK-15851 --append-notes "Criteria 1 and 2 reworded. 1: owner decision 1 (pause everything), owner decision 4, the 2026-11-29 rulings (workspace shares, active workflow runs). 2: the unlock mail is sent before the link is redeemed and cannot list what was paused; the security page's take-back notice points to the inbox."`. After both removals the criteria renumber: old 3 (plain unlock) becomes 1, old 4 (ADR limits) becomes 2, the two new ones are 3 (the sweep) and 4 (notice and audit). Every later step uses the new numbers.
- [ ] **Step 2: ADR 104.**
  - Header "Related task": add TASK-15683. Header "Related spec/plan": add this plan.
  - Decision (`:12`) and the take-back section (`:57`): replace "It does not remove Telegram links, agent triggers or scheduled workflows the intruder created (see Known limits)." with the sweep as built (owner decisions 1, 3 and 4 and the 2026-11-29 rulings).
  - New section "The take-back sweep (TASK-15683)" after the take-back: what is paused, cancelled, removed, dropped and revoked, and that queued jobs are left (owner decision 3); inside the guarded block before the address restore; best-effort per store, `not_checked`; the audit metadata; the `account_taken_back` notice and the security page's one sentence; the owner's answer on a plain unlock (criterion 1, owner decision 2, 2026-11-28); the link refusals for locked and deactivated owners (owner decision 5).
  - "Background work (PR 4a)", "Webhook retries" bullet: add one sentence, after a take-back the account's rows are deleted. "The WebUI" bullet (`:114`): the take-back notice points to the notifications.
  - Known limits, remove: "A take-back, like an unlock, leaves what the intruder set up to act later ..."; of the three sentences of "Public share links, chat share tokens and media tickets ...", the second (prototype private links) and the third ("Public share links, prototype links and what an intruder set up to act later are PR 4b's (TASK-15683)."), which becomes false; rewrite the first: chat share tokens and media tickets created before the lock keep serving.
  - Known limits, add: every line of "Known limits after this PR" below.
- [ ] **Step 3: Other docs.** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`: a section "Changes from the PR 4b plan (2026-11-28)": the sweep inside the take-back and why; webhook retries dropped and queued jobs left, with the reasons behind owner decision 3; window links and workspace shares revoked; active workflow runs cancelled; the notice instead of the mail. `Docs/API-related/AuthNZ-API-Guide.md`, the take-back paragraph (`:686`): one sentence on what the sweep does and that the owner finds the list in the inbox; one on refused links. `CHANGELOG.md` `[Unreleased]`, under `### Added` (it has no Security heading): "An account take-back pauses the account's automations, cancels its active workflow runs, removes Telegram links bound since its window opened, drops its pending webhook retries, revokes the share links, workspace shares and prototype collaborators made in the window, and tells the owner in the inbox; public links of a locked or deactivated owner are refused (TASK-15683)". No "Before upgrading" note. Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff (it mirrors the ADR and the guide; the Design doc has no mirror).
- [ ] **Step 4: Full verification**, one process at a time. Compare any failure with the same test on the base branch head before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py`
  - `run_py full-c tldw_Server_API/tests/Sharing tldw_Server_API/tests/PrototypeWorkspaces tldw_Server_API/tests/Notifications tldw_Server_API/tests/Workflows tldw_Server_API/tests/Agent_Client_Protocol tldw_Server_API/tests/Meetings tldw_Server_API/tests/AuthNZ_Federation`
  - `run_py full-d $(git grep -l -e ShareTokenService -e PrototypeAccessService -e decode_session_token -e clear_lock -e redeem_unlock -e TelegramRuntimeRepo -e list_tokens_for_user -e revoke_shared_actor -e NotificationKind -e magic-link/verify -- tldw_Server_API/tests | grep -v -e '^tldw_Server_API/tests/AuthNZ_SQLite/' -e '^tldw_Server_API/tests/Sharing/' -e '^tldw_Server_API/tests/PrototypeWorkspaces/' -e '^tldw_Server_API/tests/AuthNZ_Federation/' -e '^tldw_Server_API/tests/lint/' | tr '\n' ' ')`
  - Before the first run `touch "$TMPDIR/atb-start"`; after the last, `find Databases tldw_Server_API/Databases -newer "$TMPDIR/atb-start" -type f` prints nothing (those directories are mostly git-ignored, so `git status` would not show a write). Other suites in the same runs (Workflows, Agent_Client_Protocol, Meetings, Notifications) may write there for reasons unrelated to this PR: record the listing of the same run on the base commit before treating a hit as this PR's.
  - `run_py full-e tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `cd apps/packages/ui && bun run test src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`.
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`, the OpenAPI `--check`, `Helper_Scripts/ci/check_shard_coverage.py`, `git diff --check origin/dev...HEAD`.
  - Bandit on the touched app files when installed (`.venv/bin/python -m bandit -q <files>`), else record the skip.
- [ ] **Step 5: Close the task.** TASK-15683: `--check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4` (the renumbered criteria: 1 plain-unlock decision, 2 ADR limits, 3 sweep, 4 notice and audit) and the DoD items that hold, `--final-summary` (what changed, the test proving each AC, the PostgreSQL runs' pass and skip counts, the owner's answers), `--status Done`. Commit `docs(authnz): ADR 104 records the take-back sweep; close TASK-15683`.
- [ ] **Step 6: The follow-up task.** Right before the push, create the task for the two senders the sweep does not reach: per-user evaluation webhooks (`api/v1/endpoints/evaluations/evaluations_webhooks.py`, table `webhook_registrations`) and the claims-monitoring delivery settings (`core/Claims_Extraction/claims_notifications.py`, `services/claims_alerts_scheduler.py`). Choose the id above the highest on `origin/dev` and in every open pull request at that moment, with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task create --id <id> --title "..." -d "..." --label authnz --label security --dep TASK-15683`, then replace `TASK-15893` in this plan's "Not swept" line, the ADR, the Design doc and the CHANGELOG with it, and `git add -A backlog/tasks`. Before it, check the two guardian and organisation-invite candidates (`api/v1/endpoints/self_monitoring.py`, `core/DB_Management/Guardian_DB.py`, `api/v1/endpoints/org_invites.py`) were read; if either can send or grant later, put it in the same task and the "Not swept" line.
- [ ] **Step 7: PR.** Push (after #3811 has merged and the branch is rebased onto `origin/dev`); open against `dev`. Body: Behaviour changes, Known limits after this PR, the owner's answers and what was built, the decisions the owner should see, "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips, what was not run, and "Change summary: waived by the owner (2026-11-23, session-feature PRs)". Then the clean-subagent review (on Sonnet until 2026-12-05), its outcome posted on the PR. Before the final fix round, run the checks listed under "Not verified" that need a running server.

## Changes during execution

- The branch was built stacked on the background-pause branch and rebased onto `dev` once that pull request (#3811) had merged.
- Task 1 was built and reviewed by subagents. From Task 2 on the coordinating session built the tasks itself: the subagent models reached their weekly usage limit while Task 2 was being built. The task reviews of Tasks 2 to 5, the whole-branch review and the review before the push ran afterwards, before anything was pushed.
- Task 1: `test_public_prototype_exchange_of_a_blocked_owner_returns_404` also asserts that no session token is issued and that the link works again once the owner is unblocked (it asserted only a status code, which the test-quality gate counts).
- Task 2: `pause_scheduled_tasks` stops when a full page brings no definition it has not handled, so a page that stays `configured` cannot loop.
- Task 3: `DB_Manager` and the workflow engine are imported inside the functions that use them (`account_lock` imports the sweep module); the meetings loop stops when a full page fails nothing.
- Task 4: the three kinds are three steps of the sweep, each on its own (`share_link`, `workspace_share`, `shared_actor`), not one `revoke_window_links` returning a tuple, so one failing table does not stop the other two.
- Task 4, found by the PostgreSQL run: the prototype workspace tables are created only by the SQLite migrations. A sweep step whose table was never created now counts as checked, for every kind (`_table_never_created`); before, every take-back on PostgreSQL would have reported "prototype collaborators could not be checked". The collaborator test runs on SQLite only; the share-link test runs on both backends.
- Task 4: workspace shares go to a team or an organisation; the table allows no share to a single user.
- Task 5: the notice writer catches the sweep's own exception tuple (a superset of the sign-in alert's); a paused item without a name is shown by its id; the path test redeems a take-back link through `redeem_unlock`.
- The fix round after the task reviews and the whole-branch review (2026-11-30), each from a finding:
  - `psycopg.Error` is in the sweep's exception tuple: a PostgreSQL pool that hands out no connection raised it unwrapped and would have failed the take-back.
  - Each kind runs for at most 20 seconds (`SWEEP_STEP_SECONDS`); before, a stalled store held the take-back without limit.
  - A failure is always reported: `not_checked` says how each kind's last attempt went, and the `checked` set is gone. The plan had a kind that completed in an earlier attempt stay unreported when it failed later.
  - The steps that list items fill a list they are given, so what a step had paused or cancelled before it failed or ran out of time is reported.
  - A missing table counts as nothing to check only for the prototype-collaborator read, inside its repository method; any other missing table is a failure.
  - Workspace shares changed in the window are revoked too (`updated_at`), not only those created in it.
  - A cancel answered `invalid_state` is tried once more; a run still active after that makes the kind not checked. The retry scan repeats until a pass drops nothing. The scheduled-task and meetings loops end when a page brings nothing new.
  - On SQLite a Telegram link whose `updated_at` cannot be read is removed; the link delete and the pairing-code delete fail separately.
  - The notice shows each name in double quotes, says "No automations were paused by this take-back." (not "were active") and leaves that sentence out when an automation store could not be read.
  - The audit metadata carries `since`, at most 50 ids per kind and `paused_counts`.
  - A take-back that swept something and did not finish logs a warning with the counts.
  - The test fixture makes the content backend resolve to none; test helpers close their PostgreSQL scheduler pools.
  - Found by the PostgreSQL test of the retry drop: `WorkflowsDatabase.list_webhook_dlq_all` and `list_webhook_dlq_due` called a `_fetchall_backend` that did not exist, so on a PostgreSQL content database the retry list and the retry worker failed on every call. `list_webhook_dlq_all`, which the sweep reads, now reads through `_execute_backend`. The worker's read is left as it is: with it repaired the worker would run on PostgreSQL for the first time, and its path there has two more defects (follow-up `TASK-15894`).
- After the re-review of the fix round (2026-11-30; no Critical or Important finding), these of its minor points were taken up before the review that precedes the push:
  - Each worker-thread step is given a `stop` event, set when its kind is over, and checks it before each row: a worker that outlived its deadline went on pausing and cancelling after the unlock.
  - The notice shows the count of what was removed also for a kind a later attempt could not check.
  - A workspace share whose `updated_at` cannot be read is revoked, as the rule for unreadable times says.
  - Characters that look like a double quote are replaced inside a name; the notice write has the same 20 seconds as a sweep step; the warning for a take-back that wrote no notice no longer says it did not finish.
  - A test forces a cancel that is refused twice; the fixture also clears `TLDW_CONTENT_DB_BACKEND`.
- From the review of the whole local range before the push (2026-11-30; no Critical finding, two Important):
  - Share links to single chat conversations are not revoked by a take-back, and no record said so. They are kept in each conversation's settings and handled by code inside the chat endpoint module, so sweeping them is its own change (`TASK-15893`); the ADR's "Not swept" list and the notice now name them.
  - The sweep and the notice write catch `Exception`, not a tuple of expected errors: a type outside the tuple would have left the account locked at every retry. The tuple and its imports are gone.
  - A scheduled task deleted under the sweep no longer stops the rest; the meetings dispatches are failed also when the workflows store raises; an item paused again in a later attempt is listed once; more characters that look like a double quote are replaced; the CHANGELOG has the rollback note.
  - `test_take_back_pauses_only_that_users_schedules_on_shared_postgres` points the per-user base directory at its temporary directory (it created `user_databases/7/workflows/` under the real one).
- A scoped re-check of those fixes (2026-11-30; nothing Critical or Important) had eight minor points; taken up: the de-duplication of the paused list tests membership against a set (it was quadratic, on the event loop); four more characters that look like a double quote; the quote test has the plain double quote back; records that still said share links are revoked without naming the exception for conversation links.
- The branch was rebased on 2026-11-30 onto a `dev` that had gained library links (TASK-15801): a signed-in recipient attaches a workspace or Chatbook link, which writes a `shared_workspaces` row of scope `token`. The sweep's read of an owner's workspace shares now leaves those rows out: the link's revocation decides them, and revoking the row of an older, kept link would have ended access through that link for good, for every recipient (one row per link, and a revoked row is not created again). Found by a test written against the rebased code; attaching a link of a blocked owner is refused by the same check as the public exchange.
- The follow-up task of Step 6 (`TASK-15893`) carries more than the two senders that step names: the conversation share links, the organisation invites and self-monitoring rules, a notice for a take-back that does not finish, the prototype workspace tables on PostgreSQL, and the minor points the reviews left open. The retry worker on PostgreSQL is a second task (`TASK-15894`).

## Known limits after this PR

- The link refusals read the blocked-owner snapshot of the background pause: a link of an owner blocked in another process works for up to about 30 seconds more, and while the snapshot cannot be read the links are served.
- The prototype workspace tables do not exist on a PostgreSQL store, so there are no prototype collaborators to revoke there; the collaborator read treats tables that were never created as no rows.
- Workspaces and Chatbooks that a signed-in recipient attached from a share link before the lock keep serving during it, like the shares to a team or an organisation in the next line.
- Workspace shares to a team or an organisation of a locked or deactivated owner keep serving during the lock: only public share links and prototype collaborator tokens are refused.
- The take-back notice is an ordinary notification: a credential that survives the take-back can mark it read or dismiss it, a read one is pruned after 30 days, and two take-backs that finish in the same second share one notice key (the second notice is not written).
- For the kinds that are counted, what a step had removed before it failed is not counted.
- An account with several thousand rows of one kind may not be swept within that kind's 20 seconds: the rows reached are handled (what was paused or cancelled is listed, what was removed is not counted), the rest are left, the notice says the kind could not be checked, and nothing resumes it.
- What the statement in flight at a kind's deadline pauses is not listed.
- A meetings dispatch that a worker in another process delivered between the sweep's read and its write is marked failed although it was sent.
- A writer that read a scheduled task before the sweep's write and writes it back afterwards sets it back to configured, and the notice still names it as paused.
- Share links to single chat conversations made in the window are not revoked (not swept; `TASK-15893`); the notice tells the owner to check them.
- On a PostgreSQL content database nothing retries a failed completion webhook: the retry worker cannot read its due rows there (older than this change; `TASK-15894`). The sweep still deletes the account's rows.

- A take-back that gives up after three lost compare-and-sets, fails after its sweep (another account took the address meanwhile, `TakeBackUnavailableError`, or the SSO link deletion raised) or is cancelled leaves the account locked with its automations paused and writes no notice (a warning with the counts is logged). If it had not yet restored the address, a later take-back sweeps again, finds them already paused and its notice does not list them. If it had, no later take-back is possible: the next link is a plain unlock and no notice is ever written (ADR 104, Known limits).
- During the sweep the account's automations stop at once only in the process running the take-back; other processes see the lock up to 30 seconds later, and a fire that read `enabled` before the sweep's write runs once.
- Jobs of the exempt administrator domains an intruder queued through a locked administrator account run during the lock (PR 4a's owner decision) and are not cancelled here.
- A take-back request cancelled after its compare-and-set (during its final wait of up to a second, the audit write or the notice write) leaves the account unlocked and swept, and the audit event, the notice or both unwritten.
- A paused automation turned back on runs as the intruder left it: inputs, URLs, delivery addresses, and an agent trigger's secret until the owner changes it. A watchlist job keeps showing active while its schedule is disabled, until the owner edits it (`api/v1/endpoints/watchlists.py:3987-3996` copies `active` into the schedule).
- Every automation of the account is paused once, including the owner's own (owner decision 1).
- A store that fails, or does not answer within the 20 seconds each kind gets, is named in the notice and the audit event; nothing retries it. A step past its deadline is told to stop and stops before its next row; the statement it is in may still finish.
- Queued jobs of the account, including any the intruder queued before the lock, run within 30 seconds of the take-back, and one stale slot per reminder, reading digest, connector sync and ingestion source runs (owner decision 3; a recurring question is a paused definition and its queued job skips). They work inside the account and spend its quota; the owner sees and can cancel them. Jobs already running finish. Cancelling them was considered and not built: it would wedge reminders and probably digests, leave Chatbooks and VN export records showing queued, and delete staged uploads (the facts under owner decision 3).
- A workflow run the take-back cancels while it is mid-step stops at its next boundary, and a run it cancels while it waits runs the step it was waiting before once (`core/Workflows/engine.py`, the wait returns on the cancel request). Only runs of tenant `default` are listed: the users table holds no tenant claim, so a run created under another tenant claim is not reached.
- A plain unlock sweeps nothing and does not list what was created during the lock (owner decision 2).
- A deactivated user's public links and prototype collaborator tokens stop working until reactivation (owner decision 5).
- The owner's own share links and prototype collaborators created after the take-back window opened are revoked with the intruder's (owner decision 4).
- Chat share links and Audio Studio media tickets of a blocked owner keep serving. Share links and prototype collaborators created before the take-back window are kept.
- Not swept (each with what it can still send and where the owner removes it):
  - Per-user evaluation webhooks: after the take-back the owner's next evaluation posts its results (`evaluation.completed`, `evaluation.failed` and others) to a URL the intruder registered; the owner lists and unregisters them through `/api/v1/evaluations/webhooks` (`evaluations_webhooks.py`). Follow-up `TASK-15893`.
  - Claims-monitoring delivery settings: an intruder's webhook, Slack webhook or email recipient keeps receiving the owner's claims alerts while `CLAIMS_ALERTS_SCHEDULER_ENABLED` is on; the owner edits the claims notification settings. Follow-up `TASK-15893`.
  - Slack and Discord policy mappings (administrator-only), connector sources and OAuth accounts an intruder linked (they keep syncing data into the account), completion-webhook URLs inside workflow definitions (a workflow's run completion is posted to the URL its definition names; the owner edits the definition), meetings integration settings, reminders and reading digests (in-app delivery only), BYOK keys and MCP external credentials (used only when the owner's own requests or automations run). What PR 4a's pause does not reach is TASK-15852.
  - Organisation invites the account created (`org_invites.created_by`): a code made in the window stays valid until it expires or is used up, and lets someone join that organisation later; an organisation administrator deactivates it. Follow-up `TASK-15893` (read on 2026-11-29).
  - Self-monitoring rules (`Guardian_DB`, `webhook_url` and `trusted_contact_email` per rule): stored, and no per-rule sender was found in the code; the follow-up confirms it. Follow-up `TASK-15893` (read on 2026-11-29).
- Something a request already in flight does after the sweep is not swept: a request that passed its lock check before the take-back's fresh lock can still create a schedule, trigger, Telegram link or share, turn a paused one back on, or start a run, and nothing re-runs the sweep (keys and SSO links have the same limit in ADR 104).
- A failed `agent_trigger` step leaves an intruder-armed webhook endpoint live after the unlock: an enabled ACP trigger fires on an HMAC-signed outside call with no account credential (`core/Agent_Client_Protocol/triggers.py`, checks only `enabled` and the lock). The notice and the audit event name it, and nothing retries it. Failing closed for this kind only (leaving the account locked, as a failed SSO-link deletion does) is an owner choice the plan did not make.
- The sweep writes no `share_audit_log` entry for a link or share it revokes; the owner's share audit does not show why it stopped.
- The sweep may create an empty workflow-scheduler file for a user who had none (`WorkflowsSchedulerDB` builds its schema on open) and an empty `tldw_Server_API/Databases/acp_sessions.db` (`ACPSessionsDB()` builds its schema on first use).

## Not verified

What the pre-flight scan settled is written where it is used (the exception tuple, the handle closing, the fixture's scope, the `sqlite3.connect` recorder, the WebUI notice, the renumbered criteria, the cancelled-job leftovers, which no task depends on because nothing here cancels a job). What remains:

Needs a running server or database (checked live before the final fix round):
- On a PostgreSQL store served by a non-owner role where the Telegram tables were never created, deletion relies on `asyncpg.UndefinedTableError`; not run.
- Whether Starlette cancels the verify handler when the client disconnects in this middleware stack; the cancellation test covers the code path either way.
- Whether `WorkflowsSchedulerDB`'s `DatabaseConfig.from_env()` keeps the scheduler store on SQLite under the PostgreSQL AuthNZ fixture (`test_take_back_pauses_schedules_definitions_and_triggers` in `test_account_lock_postgres.py`); needs the local Docker PostgreSQL run.
- How the WebUI shows an `account_taken_back` item (`kind` is a string; the toast bridge skips only `new_sign_in`, so the notice is toasted too); needs a browser.
- The `authnz-coverage` job's time after PR 4a (needs CI history).

Settled only by the run of the test (Step 2 and 4 of each task):
- That a `CancelledError` raised in an `asyncio.to_thread` worker reaches `clear_lock`'s caller and leaves the account locked (`test_a_cancelled_take_back_stays_locked_and_the_next_one_sweeps`).
- That patching `DB_Manager.single_user_workflows_path` redirects `create_workflows_database()` for the whole test (`reset_content_backend` re-derives it); the path test catches it.
- Whether guardian and organisation-invite settings can send or grant later: read on 2026-11-29. An organisation invite grants later; a self-monitoring rule stores a webhook URL and a contact address with no per-rule sender found. Both are on the "Not swept" list and the follow-up task.

## Review history

- 2026-11-28, one independent review of the combined PR 4 plan against `112bc78457`: "ready after the fixes below", 1 blocker, 11 should-fix, 4 added owner questions, a recommendation to split. What changed in this plan, which the split created:
  - B1: the sweep closes its workflow-scheduler pool only on PostgreSQL; `test_sweep_leaves_the_sqlite_scheduler_store_usable` pins it. Confirmed at `core/DB_Management/backends/factory.py:320-328`, `:388-389`, `backends/sqlite_backend.py:132-135`, `:270-282`, `:439-450`, `services/workflows_scheduler.py:146-147`.
  - S2: `list_definitions` is unpacked as `(rows, total)` and paged; `AttributeError`, `TypeError` and `StoragePathValidationError` joined the tuple; the sweep moved inside the take-back's guarded block before the address restore (shape (i)), so a cancelled request leaves the account locked and the next take-back redoes it; tests for a failing store, a cancellation and a give-up. The `asyncio.shield` suggestion was not needed for the sweep; the audit event and notice after the final wait remain a known limit.
  - S5 and S6: owner questions 3 and 4, with Tasks 3 and 4 building the recommended answers.
  - S7: the notice tells the owner to change an agent trigger's secret; the known limit names trigger secrets.
  - S11: criterion 2 is reworded in Task 6; the reasons are under "Decisions the plan makes".
  - S4 (links of a deactivated owner): owner question 5.
  - Minors applied: the cache invalidation claim dropped (the sweep now runs while the account is locked, and `force_security_lock` invalidates); the "milliseconds before the sweep" limit removed for the same reason; the window comes from `clear_lock`; the notice says the password was replaced and omits a removed kind that was not checked; ADR 104 is edited at both places that say the take-back does not remove these; a missing workspace passes through `decode_active_session_token`; the orchestration test also runs with a PostgreSQL AuthNZ database; Q1 says only workflow schedules have a noisy `updated_at`.
  - Minor declined: none.
- 2026-11-28, re-check after revision and split ("ready after the fixes below"; B1 and the eleven earlier should-fix items resolved). New items for this plan:
  - B-1: the take-back tests would have run the sweep against the repository's databases (`ACPSessionsDB`'s default `tldw_Server_API/Databases/acp_sessions.db`, `core/DB_Management/ACP_Sessions_DB.py:293-299`; `JobManager()`'s `<project>/Databases/jobs.db`, `core/Jobs/migrations.py:1361-1371`; the workflows file `create_workflows_database` derives at import, `core/DB_Management/DB_Manager.py:169-173`). The review asked for the fixture in `tests/AuthNZ_SQLite/conftest.py` plus the PostgreSQL `lock_db`; it lives in `_account_lock_fixtures.py`, imported by that conftest and by `test_account_lock_postgres.py`, which reaches the same tests. The autouse fixture `take_back_stores_in_tmp` in `_account_lock_fixtures.py`, activated by `tests/AuthNZ_SQLite/conftest.py` and imported by `test_account_lock_postgres.py`, points every store at `tmp_path`; `test_take_back_opens_no_database_outside_the_test_directory` fails on any other path; Global Constraints forbid opening `Databases/`; verification checks that nothing under the databases directories is newer than the first run.
  - C-1: owner question 3 rewritten from the code, per domain: a cancel wedges reminders (`services/reminders_scheduler.py:322-329`, `core/Reminders/reminder_jobs.py:39-43`) and probably digests, leaves Chatbooks records pending (`core/Chatbooks/chatbook_service.py:8670-8706`) and staged uploads on disk without the hook. Nothing new is queued while locked except one slot per reminder, digest, connector, ingestion source and recurring question, and children of running jobs. VN pack exports stay queued in their own list (`api/v1/endpoints/vn_assets.py:1088-1098`). The review judged "cancel and drop" sound once its costs were stated; with the reminder wedge it did not name, this plan recommends leaving queued jobs (known limit) and dropping webhook retries. The cancel variant keeps the three code fixes: per-domain cancel paths, the upload cleanup scheduled on the event loop (`loop.call_soon_threadsafe`, since `staged_upload.py:129-141` needs a running loop) with each job in its own `try`, and keyset paging past pages of exempt jobs.
  - B-2: the cancel variant runs inside `JobManager.scoped_rls_context(is_admin=True, ...)` within the same thread call, as `services/media_ingest_jobs_worker.py:901` does (`core/Jobs/manager.py:2452-2473`, `:580-582`, `:866-869`; `core/Jobs/pg_migrations.py:1824-1826`, `:1870-1886`), and its PostgreSQL test uses `tests/Jobs/test_jobs_rls_postgres.py`'s `_dsn_or_skip` row-level security setup (`:32-60`). With the recommended answer no job is cancelled, so this applies only if the owner chooses a cancel.
  - C-2: the owner questions stated the assumption that PR 4a answered "cancel"; it did (settled 2026-11-29), and Task 3 now cancels the account's active runs.
  - Minors applied: criterion 2 is reworded by `--remove-ac 2 --ac ...` with the renumbering named (`tools/backlog-py/src/backlog_py/cli/main.py:40-41`); "nothing it pauses fires meanwhile" reworded and the cross-process lag added to the known limits; a take-back that fails after its sweep (`TakeBackUnavailableError`, an SSO deletion error) is a known limit; new tests for the cache invalidation inside the sweep and for the take-back window through a real take-back; a kind that completed in an earlier attempt is no longer named in `not_checked`; the kind order is stated in Interfaces; the cost of reading every DLQ row is stated; the exempt administrator jobs that survive a take-back are a known limit. Minors declined: none.
- 2026-11-28, owner answers (all five questions answered; none open):
  - Question 1 (what a take-back pauses): option C, every enabled or configured automation, with the warning to change an agent trigger's secret.
  - Question 2 (plain unlock): no sweep; the answer TASK-15683 criterion 3 requires, recorded in ADR 104.
  - Question 3 (queued jobs and webhook retries): leave queued jobs (a known limit) and drop the webhook retries; the cancel variant and its PostgreSQL row-level security test were removed from Task 3.
  - Question 4 (links and collaborators made in the window): "revoke them".
  - Question 5 (links of a blocked owner): refused for locked and deactivated owners alike, one check.
- 2026-11-29, one pre-flight scan of this plan against the code at `4e22dac123`: 52 rows, 1 Blocker, 19 Fix, 32 Note; the coordinator's rulings of the same day are in "Decisions the plan makes". The blocker: the collaborator-token test of Task 1 posted to `/api/v1/prototype-sessions` in a test app that mounts only the sharing router, so it could never pass; it moves to `test_prototype_endpoints.py`. Applied: the Fix rows (the base paragraph, the stale "invalidates today" claim, PR 4a's settled option, the wider exception tuple, the ACP handle close, the Telegram window of 7 days, the directory-wide fixture, the recurring-question claim, the `db_pool.fetchall` call, unparseable `created_at`, the WebUI sentence, the AC and ADR and CHANGELOG corrections, the TASK-15851 citations) and the three scope rulings (workspace shares and active workflow runs swept; evaluation webhooks and claims-monitoring settings listed as not swept). One new fact found while writing: `WorkflowsDatabase.close()` closes the shared content pool on PostgreSQL, so Task 3 closes it only on SQLite (the opposite of the scheduler store's rule).
