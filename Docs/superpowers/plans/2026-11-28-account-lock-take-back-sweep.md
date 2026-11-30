# Account Take-back Sweep (PR 4b, TASK-15683) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md` (the branch's first commit).

**Goal:** Links of a blocked owner stop working, and a take-back pauses or removes what an intruder set up to keep acting for the account, drops the webhook retries the pause held, and tells the owner what it did.

**Architecture:**
- Links: `ShareTokenService.validate_token` and a new `PrototypeAccessService.decode_active_session_token` refuse a blocked owner, using PR 4a's `blocked_owners.owner_blocked_async`.
- Sweep: inside the take-back's guarded block, before its address restore and its compare-and-set, `core/AuthNZ/take_back_sweep.py` pauses the account's automations, removes its recent Telegram links, drops its pending webhook retries, and revokes the links and collaborators made in the take-back window. Each store is best-effort; failures are collected in a report. After the take-back wins, `redeem_unlock` adds the report to the unlock audit event and writes one inbox notification (new kind `account_taken_back`).

**Why two pull requests:** the pause (PR 4a, `Docs/superpowers/plans/2026-11-28-account-lock-background-pause.md`) and this sweep touch different code and need different owner answers; this one uses 4a's helper.

**Tech Stack:** FastAPI, SQLite and PostgreSQL through `DatabasePool`, the per-user SQLite stores, pytest.

**Spec:** `backlog/tasks/task-15683 - Take-back-removes-what-an-intruder-set-up-to-act-later-Telegram-links-agent-triggers-and-scheduled-workflows.md`, `Docs/ADR/104-account-security-lock.md` (the take-back, Known limits), `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` ("Changes from the PR 3 plan (2026-11-26)").

## Behaviour changes

- `GET /api/v1/sharing/public/{token}`, `POST .../verify`, `POST .../prototype-session` and `POST .../import` answer as for an unknown link while the link's owner is locked or deactivated (owner decision 5). `POST /api/v1/prototype-sessions` and `POST /api/v1/prototype-promotions` answer 403 `inactive_session` for a collaborator token of a blocked workspace owner; a token whose workspace is gone gets the answer it gets today.
- A take-back, while the account is still locked: pauses every enabled workflow schedule (including ACP and watchlist schedules), every configured scheduled-task definition and every enabled ACP webhook trigger of the account (owner decision 1); removes the Telegram links bound to the account since the take-back window opened and its unused Telegram pairing codes; deletes its pending workflow webhook retries and sets its pending meetings dispatches `failed`, while its queued jobs are left to run (owner decision 3); revokes the share links and prototype collaborators created since the window opened (owner decision 4).
- The `auth.account.unlocked` audit event of a take-back lists what was paused, removed and cancelled, and which stores could not be checked. The owner's inbox gets one `account_taken_back` notification saying the same. A plain unlock sweeps nothing (owner decision 2).

## Owner decisions

All five questions were answered on 2026-11-28; none is open.

1. **What a take-back pauses: every enabled workflow schedule (including ACP and watchlist schedules), configured scheduled-task definition and enabled ACP trigger of the account, with the warning to change an agent trigger's secret before turning it back on.** Why: TASK-15683 said "created inside the window", but `workflow_schedules.updated_at` moves on every fire (`core/DB_Management/Workflows_Scheduler_DB.py:462-472`, `set_history` calls `update_schedule`, which sets `updated_at` at `:362`), so an intruder's edit of an existing schedule cannot be told from a run. A paused trigger keeps its HMAC secret (`api/v1/endpoints/acp_triggers.py:50`; firing checks only `enabled` and the lock, `core/Agent_Client_Protocol/triggers.py:421`, `:446-450`; `PUT /api/v1/acp/triggers/{trigger_id}` takes a new `secret`, `acp_triggers.py:65`, `:247`). Cost accepted: every automation of the owner's is paused once, long-standing ones included, and they turn each back on; the notice names at most 10 per kind. Telegram links are deleted, bounded by the window.
   - Not chosen: (A) only what was created in the window (an intruder's edits survive); (B) also what was updated in the window (for workflow schedules, every schedule that ran).
2. **A plain unlock sweeps nothing.** This is the answer TASK-15683 criterion 3 requires; ADR 104 records it. A plain unlock keeps the password and the SSO links (ADR 104, "Known limits"), so a sweep would pause the owner's own work on every lock they set. Cost accepted: nothing created during the lock is listed after a plain unlock.
   - Not chosen: sweep on every unlock (every self-lock pauses every automation).
3. **Queued jobs are left alone (a known limit) and webhook retries are dropped.** The facts behind it are below this list. Cost accepted: jobs queued before the lock, including an intruder's, run within 30 seconds of the take-back, and one stale slot per reminder, digest, connector, ingestion source and recurring question runs.
   - Not chosen: cancel everything queued, or what was queued in the window (wedges reminders and probably digests, leaves Chatbooks and VN export records showing queued, deletes staged uploads; Known limits keeps a one-line pointer).
4. **Share links and prototype collaborators created after the window opened are revoked** (the owner's words: "revoke them"), through `core/AuthNZ/repos/shared_workspace_repo.py:479` `list_tokens_for_user` and `:556` `revoke_token`, and `core/AuthNZ/repos/prototype_workspaces_repo.py:505` `revoke_shared_actor`; the notice counts them so the owner can share again. Cost accepted: the owner's own links and collaborators of that week stop.
   - Not chosen: leave them (an intruder's public link keeps serving the owner's content).
5. **Links of a blocked owner are refused for locked and deactivated owners alike, with one check (`owner_blocked_async`).** The design says nothing about links; ADR 104 listed them as a known limit. Cost accepted: a deactivated user's public links stop serving until reactivation, for example one who left.
   - Not chosen: locked only, through `account_lock.is_user_security_locked` (`core/AuthNZ/account_lock.py:142`).

The facts behind decision 3, from the code:
   - What can be queued. While the account is locked nothing new is queued by a request (every credential of the account is refused, ADR 104) or by the schedules PR 4a skips; what does get queued is one slot per reminder, reading digest, connector sync, ingestion source and recurring question (PR 4a lets those wait in the claim filter), and child jobs of jobs that were already running. Everything else was queued before the lock.
   - What leaves the server. Webhook retries do: a workflow retry posts run data to the URL it names (`services/workflows_webhook_dlq_service.py`), a meetings dispatch to a webhook or Slack URL (`services/meetings_webhook_dlq_service.py:91`). No Jobs domain found in this review sends a user's data to an address the user configured; queued jobs work inside the account (ingest, exports, LLM calls that spend the owner's quota).
   - What a cancel of a queued job leaves behind, by domain, from the code: `media_ingest`: the staged upload file stays on disk unless the cancel passes `cleanup_cancelled_upload` (`api/v1/endpoints/media/ingest_jobs.py:1190-1199`); the item shows cancelled. `chatbooks`: the export or import record in the Chatbooks list stays pending, because only `ChatbookService.cancel_export_job` and `cancel_import_job` update it before cancelling the Jobs row (`core/Chatbooks/chatbook_service.py:8670-8706`). `notifications` (reminders): the task's `last_status` stays `queued`, because only the reminder worker writes the terminal status (`core/Reminders/reminder_jobs.py:39-43`, `:110`, `:131`, `:165`), and the scheduler refuses every later slot of a task whose status is `queued` (`services/reminders_scheduler.py:322-329`), so the reminder never fires again. `reading` (digests): the same refusal of `pending`, `queued` and `running` (`services/reading_digest_scheduler.py:257-264`), so the same wedge is likely; its worker's status write was not read. `vn_assets` (pack exports): the user's cancel route updates the portability job to `cancelled` after `cancel_job` (`api/v1/endpoints/vn_assets.py:1088-1098`), so a bare Jobs cancel leaves it queued in its own list for good; other routes that update their own records after `cancel_job` behave the same. `audio_studio`: its own cancel route cancels queued jobs with no hook (`api/v1/endpoints/audio/audio_studio.py:1350`); its project record was not read. Every other domain: no queued-cancel hook exists in its code, and what it shows afterwards was not read.
   - Dropping the retries: deleting the workflow retry rows (`core/DB_Management/Workflows_DB.py:3632` `delete_webhook_dlq`) and setting the meetings dispatches `failed` with `last_error = "account_taken_back"` (`core/DB_Management/Meetings_DB.py:983`) is cheap and stops data going to URLs an intruder may have set. Cancelling jobs would have stopped only work that stays inside the account and that the owner can see and cancel.

## Decisions the owner should see

### Questions

None is open. PR 4a's owner question 1 (a blocked owner's running workflow) is still open there: the owner asked for advice on 2026-11-28 and the coordinator advised (c) cancel, which PR 4a builds unless the owner overrules. Under (c) a blocked owner's running workflow is cancelled at its next boundary, so a take-back finds no run waiting; if PR 4a ships a waiting option instead, Task 3 Step 1b cancels the account's waiting runs.

### Decisions the plan makes

- **The sweep runs inside the take-back's guarded block, before the address restore.** In `_clear_once` (`core/AuthNZ/account_lock.py:258-278`), step 5 calls the sweep before `_take_address_back`. The account is locked throughout (the take-back's fresh lock, `:336`), and PR 4a skips a blocked owner's fires, but not at once everywhere: `force_security_lock` now invalidates the cache of this process only, and on the event loop a read returns the stale set while its refresh runs; other processes lag up to 30 seconds; a fire that read `enabled` before the sweep's write runs once. Each store is best-effort and idempotent; a repeated attempt after a lost compare-and-set pauses nothing twice and keeps the earlier attempt's findings. A request cancelled part way leaves the account locked with `previous_email` still set, so `magic-link/request` mails a new take-back link and the next take-back redoes the sweep. Alternative: sweep after the win with a durable "sweep owed" marker completed by the next sign-in or a startup pass. Cost of that: a new column or table on both backends, a migration and a second runner. Cost of the choice: the sweep's time (per-user database reads and writes) is added to the take-back request; a take-back that gives up after three lost compare-and-sets (`:333-349`), or fails after the sweep in `_take_address_back` (another account took the address meanwhile, `TakeBackUnavailableError`, or the SSO link deletion raised, `:230-256`), leaves the account locked with its automations paused and no notice; a later successful take-back finds them already paused and its notice does not list them.
- **A store that cannot be reached never fails the take-back.** Each kind runs inside `except _SWEEP_NONCRITICAL_EXCEPTIONS` with `(sqlite3.Error, asyncpg.PostgresError, BackendDatabaseError, StoragePathValidationError, OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError, TimeoutError)` (`StoragePathValidationError` is `core/exceptions.py:1695`, caught for the same per-user path resolution in `core/AuthNZ/sign_in_alert.py:37-45`). A failed kind is logged with the user id and named in the audit event and the notice. `asyncio.CancelledError` is not caught.
- **The sweep never closes a shared SQLite backend.** `DatabaseBackendFactory.create_backend` returns one shared backend per SQLite file (`core/DB_Management/backends/factory.py:320-328`, `:388-389`), the running workflow scheduler holds it (`services/workflows_scheduler.py:279-285`), and `close_all` refuses every later connection (`core/DB_Management/backends/sqlite_backend.py:132-135`, `:270-282`, `:439-450`). The sweep closes its workflow-scheduler pool only when `db.backend.config.backend_type == BackendType.POSTGRESQL`, as `services/workflows_scheduler.py:146-147` does.
- **Scheduled-task definitions are paused, not disabled.** `lifecycle = "paused"` is what the owner can undo through the resume route (`services/scheduled_task_automation_service.py:876-903`); `"disabled"` refuses resume (`:1431-1432`). The sweep writes through `ScheduledTasksDatabase.update_definition` and `create_audit_event` (`core/DB_Management/Scheduled_Tasks_DB.py:2328`, `:2684`), as the scheduler's health writes do (`services/scheduled_task_automation_scheduler.py:463-484`), because `core.AuthNZ` must not import `services` (`tests/lint/layering_baseline.txt:57`).
- **The owner is told by an inbox notification and the removal is audited.** TASK-15683 criterion 2 says "unlock mail or the security page". The unlock mail is sent when the account is locked, before the link is redeemed, so it cannot list what the take-back paused; the security page's notice belongs to the WebUI pull request (PR 3b), which is not merged. The inbox notice persists and the WebUI renders an unknown kind generically (`apps/packages/ui/src/services/notifications.ts:9` types `kind` as a string). The new kind is added to `NotificationKind` (`api/v1/schemas/reminders_schemas.py:100-118`), whose closed list otherwise makes `GET /notifications` fail. Task 6 rewords criterion 2 with the Backlog tool before the task is closed.
- **The window comes from the take-back itself.** `clear_lock` computes `since` from its own read (`account_lock.py:306-319`) and writes it into the report, so the sweep, the audit event and the notice use the window the take-back used.

## Global Constraints

- **Worktree and base.** After PR 4a has merged: `git -C /Users/macbook-dev/Documents/GitHub/tldw_server fetch origin dev && git -C /Users/macbook-dev/Documents/GitHub/tldw_server worktree add .claude/worktrees/account-lock-take-back-sweep -b feat/account-lock-take-back-sweep origin/dev`. Work only there. The first commit adds this file as `Docs/superpowers/plans/2026-11-28-account-lock-take-back-sweep.md`. One PR against `dev`. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **Uses from PR 4a, by these names** (`core/AuthNZ/blocked_owners.py`): `owner_blocked_async(user_id: object) -> bool`, `owner_blocked(user_id: object) -> bool` (a Task 2 test calls it off the loop), `blocked_owner_ids() -> frozenset[int]` (tests patch it), `invalidate() -> None`. From PR 4a's engine change, `WorkflowEngine.cancel(run_id, *, reason=...)` (option c) or `WorkflowEngine.cancel(run_id)` (a waiting option), for Task 3 Step 1b. Check they exist on `origin/dev` before Task 1, and read which option PR 4a shipped from ADR 104.
- **No test in this plan opens a database under the repository's `Databases/` or `tldw_Server_API/Databases/` directories.** Without isolation the take-back tests (users 1 and 2 in a fresh users table) would disable the developer's own ACP triggers and delete their webhook retries: `JobManager()` falls back to `<project>/Databases/jobs.db` (`core/Jobs/migrations.py:1361-1371`), `ACPSessionsDB()` to `tldw_Server_API/Databases/acp_sessions.db` (`core/DB_Management/ACP_Sessions_DB.py:293-299`), and the workflows database to the path `DB_Manager` derives at import; the root `tests/conftest.py:256` only snapshots `JOBS_DB_PATH`. The autouse fixture `take_back_stores_in_tmp` (Task 2) points every store a take-back can open at `tmp_path`. It is defined in `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, made autouse for the whole directory by an import in `tests/AuthNZ_SQLite/conftest.py`, and imported by `tests/AuthNZ/integration/test_account_lock_postgres.py` (a conftest does not reach that file, which imports the SQLite tests). The take-backs that sweep are the ones `redeem_unlock` runs: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`, `test_account_unlock_sqlite.py` and `tests/AuthNZ/integration/test_account_lock_postgres.py`. `tests/AuthNZ_Federation/test_oidc_login_flow.py` calls `clear_lock(..., take_back=...)` without a report, so it opens no sweep store. `test_take_back_opens_no_database_outside_the_test_directory` fails if any store resolves outside `tmp_path`.
- **Re-verify every cited line at branch time.** Anchors were read at `112bc78457`; PR 4a moved lines in `account_lock.py` and `engine.py`. Cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`.
- **Tests run one pytest process at a time** through `run_py <id> <files...>`, which means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/atb-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/atb-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/atb-<id>` when the run ends. `tests/lint` runs always carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. Every implementer brief carries this rule.
- **PostgreSQL.** AuthNZ tests use `isolated_test_environment` (`tests/AuthNZ/conftest.py:665`, which also sets `USER_DB_BASE_DIR`, `:1348`) through `test_account_lock_postgres.py`'s `lock_db`; the shared PostgreSQL workflow-scheduler store uses `pg_temp_db` with `WORKFLOWS_SCHEDULER_DATABASE_URL`, as `tests/Workflows/test_workflows_scheduler.py:345` does; Jobs tests with the `pg_jobs` marker need `RUN_JOBS=1`. All against the local Docker container. A skipped PostgreSQL test is reported, never counted as passed; `test_account_lock_postgres.py` allows no skips. Scheduled tasks and ACP triggers are per-user or shared SQLite stores on both backends; their sweep runs under a PostgreSQL AuthNZ database in the imported orchestration test.
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106, 2026-11-28).** The local runs are the test evidence, and the PR body says so and lists each run with its pass and skip counts.
- **Shards.** One new test file, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`; `tests/AuthNZ_SQLite` is a directory entry in `.github/workflows/ci.yml` (`:993`). Run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` before the PR.
- **AuthNZ coverage job budget.** The required job runs `tests/AuthNZ_SQLite` at about 38 of 45 minutes before PR 4a (about 6.5 s per test). This PR adds about 16 tests there (about 105 s); check the job's time on PR 4a's merge first.
- **Gates that fail and the room each has:**
  - `tests/lint/test_function_size_ratchet.py`: `clear_lock` 61, `_clear_once` 21, `redeem_unlock` 34, `validate_token` 50, `create_promotion_request` 85, `create_external_branch_session` 47 (all under 300).
  - `tests/lint/test_layering_contract.py`: `core/AuthNZ/take_back_sweep.py` imports `core.DB_Management`, `core.AuthNZ` and `core.Utils` only (and `core.Workflows` if Task 3 Step 1b is built); an import of `services` raises the `core.AuthNZ -> services` count and fails.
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

## Files

Create: `core/AuthNZ/take_back_sweep.py`, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`.

Modify (app): `core/Sharing/share_token_service.py`, `core/Prototype_Workspaces/access.py`, `api/v1/endpoints/prototype_workspaces.py`, `core/AuthNZ/account_lock.py`, `core/AuthNZ/repos/telegram_runtime_repo.py`, `core/AuthNZ/repos/prototype_workspaces_repo.py`, `api/v1/schemas/reminders_schemas.py`.

Modify (tests): `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, `tests/AuthNZ_SQLite/conftest.py`, `tests/Sharing/test_share_token_service.py`, `tests/PrototypeWorkspaces/test_prototype_link_exchange.py`, `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/Workflows/test_workflows_scheduler.py`.

Modify (records, Task 6): `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `CHANGELOG.md`, `Docs/Published/...`, `apps/packages/api-types/openapi.fingerprint.json`, `apps/packages/api-types/paths.d.ts` (Task 5), `backlog/tasks/`.

---

### Task 1: Links of a blocked owner are refused

Owner decision 5: one check for locked and deactivated owners.

**Files:**
- Modify: `core/Sharing/share_token_service.py:98-147` (`validate_token`, just before its `return self._hydrate_legacy_resource_identity(...)`), `core/Prototype_Workspaces/access.py:229-274` (new method after `decode_session_token`), `api/v1/endpoints/prototype_workspaces.py:451`, `:510` (await the new method instead of `decode_session_token`)
- Test: `tests/Sharing/test_share_token_service.py`, `tests/PrototypeWorkspaces/test_prototype_link_exchange.py`

**Interfaces:**
- Consumes: `blocked_owners.owner_blocked_async` (PR 4a).
- Produces: `validate_token` returns None when `await owner_blocked_async(candidate.get("owner_user_id"))`. `async def PrototypeAccessService.decode_active_session_token(self, value: str | None) -> dict[str, Any] | None`: `decode_session_token(value)`, then `await self._repo.get_workspace(payload["prototype_workspace_id"])`; None only when the workspace exists and its `owner_user_id` is blocked; a missing workspace returns the payload unchanged so the routes answer it as today. The routes raise `_inactive_prototype_session_error()` on None, as today.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/Sharing/test_share_token_service.py (model: test_validate_token_success, :31)
async def test_validate_token_refuses_a_blocked_owners_link(token_service, monkeypatch):
    raw = (await token_service.generate_token(resource_type="workspace", resource_id="ws-1", owner_user_id=7))["raw_token"]
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    assert await token_service.validate_token(raw) is None
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    assert (await token_service.validate_token(raw))["resource_id"] == "ws-1"

# tests/PrototypeWorkspaces/test_prototype_link_exchange.py (model: test_public_prototype_exchange_creates_shared_actor, :401)
def test_public_prototype_exchange_of_a_blocked_owner_returns_404(client, prototype_share_token, monkeypatch):
    # blocked {the workspace owner's id}; the exchange answers 404 with the "link_unavailable" error contract

def test_collaborator_session_token_of_a_blocked_owner_is_refused(client, prototype_share_token, monkeypatch):
    # exchange while unblocked -> session_token; then blocked {owner}
    response = client.post("/api/v1/prototype-sessions", json={"session_token": token, ...})
    assert response.status_code == 403 and <the error category> == "inactive_session"
    # and the same token is accepted again once unblocked (202)
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/Sharing/test_share_token_service.py tldw_Server_API/tests/PrototypeWorkspaces/test_prototype_link_exchange.py`. Expected: the blocked link validates and the blocked token gets 202.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t1 tldw_Server_API/tests/Sharing tldw_Server_API/tests/PrototypeWorkspaces tldw_Server_API/tests/lint/test_no_raw_sql_in_endpoints.py tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(sharing): public links and prototype collaborator tokens of a locked or deactivated owner are refused (TASK-15683)`.

### Task 2: The take-back pauses the account's automations and removes recent Telegram links (TASK-15683 AC 1)

Owner decision 1: every enabled or configured automation of the account is paused, whatever its age.

**Files:**
- Create: `core/AuthNZ/take_back_sweep.py`, `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`
- Modify: `core/AuthNZ/account_lock.py:258-278` (`_clear_once`), `:292-352` (`clear_lock`), `core/AuthNZ/repos/telegram_runtime_repo.py` (method after `delete_actor_link`, `:595`), `tests/AuthNZ_SQLite/_account_lock_fixtures.py` (the fixture), `tests/AuthNZ_SQLite/conftest.py` (its import)
- Test: the new file; `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py` (Telegram repo test); add the names marked below, and the fixture, to `tests/AuthNZ/integration/test_account_lock_postgres.py`'s imports; `tests/Workflows/test_workflows_scheduler.py` (shared PostgreSQL store)

**Interfaces:**
- Produces first, in `tests/AuthNZ_SQLite/_account_lock_fixtures.py` (B-1): `@pytest.fixture(autouse=True) def take_back_stores_in_tmp(tmp_path, monkeypatch)`, which sets `USER_DB_BASE_DIR` to `tmp_path / "user_databases"` in the environment and in the app settings, as `tests/AuthNZ_SQLite/conftest.py:43-45` does; `ACP_SESSIONS_DB_PATH` to `tmp_path / "acp_sessions.db"`; `JOBS_DB_PATH` to `tmp_path / "jobs.db"` with `JOBS_DB_URL` removed; removes `WORKFLOWS_SCHEDULER_DATABASE_URL` and `WORKFLOWS_SCHEDULER_SQLITE_PATH`; and patches `DB_Manager.single_user_workflows_path` (`core/DB_Management/DB_Manager.py:169-173`, the default `create_workflows_database` uses, computed at import) to `tmp_path / "workflows.db"`. `tests/AuthNZ_SQLite/conftest.py` imports it (`# noqa: F401 - autouse fixture`), so it applies to every test of that directory; `test_account_lock_postgres.py` imports it the same way. Fixtures that set `USER_DB_BASE_DIR` themselves (`owner_db`, `two_user_client`, `isolated_test_environment`) also point under the test's `tmp_path`.
- Produces, in `take_back_sweep.py`:
  - `@dataclass(frozen=True) class PausedItem: kind: str; item_id: str; name: str` with kinds `"workflow_schedule"`, `"scheduled_task"`, `"agent_trigger"` (and `"workflow_run"`, Task 3 Step 1b only).
  - `@dataclass class SweepReport: since: datetime | None = None; paused: list[PausedItem] = field(default_factory=list); removed: dict[str, int] = field(default_factory=dict); not_checked: set[str] = field(default_factory=set); checked: set[str] = field(default_factory=set)` with removed kinds `"telegram_link"` (this task), `"webhook_retry"` (Task 3), `"share_link"`, `"shared_actor"` (Task 4), and `def audit_metadata(self) -> dict[str, Any]` returning `{"paused": {kind: [item_id, ...]}, "removed": dict(self.removed), "not_checked": sorted(self.not_checked)}`.
  - `def pause_workflow_schedules(user_id: int) -> list[PausedItem]`: `WorkflowsSchedulerDB(user_id=user_id)`, page `list_all_schedules(user_id=str(user_id), limit=200, offset=...)` until a short page, `update_schedule(s.id, {"enabled": False})` for each enabled one. In a `finally`, `db.backend.get_pool().close_all()` only when `db.backend.config.backend_type == BackendType.POSTGRESQL`; a SQLite backend is the process-wide shared instance and is never closed.
  - `def pause_scheduled_tasks(user_id: int) -> list[PausedItem]`: `ScheduledTasksDatabase.for_user(user_id)`; none when its file does not exist or `schema_present()` is False; otherwise `rows, _total = db.list_definitions(user_id, lifecycle="configured", limit=200, offset=...)` paged until a short page, and per row `update_definition(owner_id=user_id, definition_id=d.id, patch={"lifecycle": "paused", "updated_by": TAKE_BACK_ACTOR})` and `create_audit_event(owner_id=user_id, definition_id=d.id, event_type="definition.paused", actor=TAKE_BACK_ACTOR, summary="Paused by an account take-back", before={"lifecycle": "configured"}, after={"lifecycle": "paused"})`, with `TAKE_BACK_ACTOR = "account-take-back"`. Paging with `offset` stays at 0 while rows are paused (a paused row leaves the `configured` filter).
  - `def disable_agent_triggers(user_id: int) -> list[PausedItem]`: `ACPSessionsDB().list_webhook_triggers(user_id)` and `update_webhook_trigger(t["id"], {"enabled": 0})` for each enabled one.
  - `async def sweep_account(user_id: int, *, since: datetime, report: SweepReport) -> None`: runs each kind on its own, in this order: workflow schedules, scheduled tasks, agent triggers (the sync ones through `asyncio.to_thread`), Telegram links (`TelegramRuntimeRepo(db_pool=await get_db_pool()).delete_actor_links_for_user_since(auth_user_id=user_id, since=since)`, added to `report.removed["telegram_link"]`), then webhook retries (Task 3) and window links (Task 4). An error in `_SWEEP_NONCRITICAL_EXCEPTIONS` (see "Decisions the plan makes") is logged (`"Take-back sweep of user {}: {} not checked ({})"`, WARNING) and adds its kind to `report.not_checked`; a kind that completes removes itself from `report.not_checked` and is added to `report.checked: set[str]`, and a later failure of a kind already in `checked` is logged but not added to `not_checked` (an earlier attempt did it). Items found are appended to `report.paused`; a later attempt finds them already paused and adds nothing.
- Produces, in `telegram_runtime_repo.py`: `async def delete_actor_links_for_user_since(self, *, auth_user_id: int, since: datetime) -> int`. Deletes `telegram_actor_links` rows of `auth_user_id` with `updated_at` after `since` (an upsert that re-binds a Telegram user changes `auth_user_id` and `updated_at`, not `created_at`, `:443-514`) and every `telegram_pairing_codes` row of `auth_user_id` with `consumed_at IS NULL`. PostgreSQL compares with the naive UTC value of `since` (`_normalize_datetime_for_postgres`, the column is `TIMESTAMP WITHOUT TIME ZONE`); SQLite with `datetime(updated_at) > datetime(?)` and `since.isoformat()`. A missing table (`asyncpg.UndefinedTableError`, or `sqlite3.OperationalError` whose message starts with `no such table`) counts as no rows. Returns the number of links deleted.
- Produces, in `account_lock.py`: `async def clear_lock(user_id: int, *, take_back: str | None = None, sweep: SweepReport | None = None) -> datetime | None`. With both `take_back` and `sweep`, it sets `sweep.since = since` after computing it (`:311-319`), and `_clear_once(..., take_back=take_back, sweep=sweep)` calls `await sweep_account(user_id, since=since, report=sweep)` at step 5, before `_take_address_back`. Without `sweep` nothing new runs, so the existing take-back tests and the administrator and console unlocks are unchanged. Call `blocked_owners.invalidate()` after each `users.force_security_lock(...)` (`:336`, `:344`).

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
    paths = [p.removeprefix("file:").split("?")[0] for p in opened if p != ":memory:"]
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
    # through a real take-back: lock_db's email changed 1 day ago (_move_email), so the window opens 8 days ago;
    # one Telegram link bound now and one bound 30 days ago (upsert_actor_link(now=...)) for the account
    report = await _take_back(lock_db)
    assert report.removed["telegram_link"] == 1
    # and the 30-day-old link is still listed by list_actor_links

async def test_a_take_back_that_gives_up_leaves_the_automations_paused(lock_db, monkeypatch, tmp_path):
    # the compare-and-set patched to lose every time, as
    # test_take_back_that_never_wins_its_compare_and_set_gives_up_with_the_account_locked (:563) does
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

### Task 3: The take-back drops the webhook retries the pause held

Owner decision 3: webhook retries are dropped and queued jobs are left alone.

**Files:**
- Modify: `core/AuthNZ/take_back_sweep.py`
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`

**Interfaces:**
- Consumes: `SweepReport`, `sweep_account` (Task 2).
- Produces: `def drop_webhook_retries(user_id: int) -> int`: the workflows database (`create_workflows_database(backend=get_content_backend_instance())`, as the DLQ worker opens it, `services/workflows_webhook_dlq_service.py:223-224`), page `list_webhook_dlq_all(limit=100, offset=...)` with the offset advancing by the rows kept, and `delete_webhook_dlq(dlq_id=...)` for each row whose run's `user_id` is the account. Then, when the user's media database file exists (`DatabasePaths.get_user_base_directory(user_id) / DatabasePaths.MEDIA_DB_NAME`), `MeetingsDatabase(db_path=..., client_id="account-take-back", user_id=user_id)` and, for statuses `queued` and `retrying`, `update_integration_dispatch(dispatch_id=..., status="failed", attempts=row["attempts"], last_error="account_taken_back", user_id=user_id)`. Returns the total. It reads every DLQ row of every user and each row's run: acceptable at today's sizes (rows exist only for failed deliveries); an index by owner would be the fix if it grows.
- `sweep_account` runs it, through `asyncio.to_thread`, as kind `"webhook_retry"`, adding its count to `report.removed`.
- Produces, only when PR 4a shipped a waiting option for its owner question 1, still open there with (c) cancel advised (Step 1b): `def cancel_waiting_runs(user_id: int, *, tenant_ids: tuple[str, ...]) -> list[PausedItem]`: for each tenant id (`"default"` and the account's own tenant claim when it has one), `WorkflowsDatabase.list_runs(tenant_id=t, user_id=str(user_id), statuses=["queued", "running", "paused"], limit=100, offset=...)` (`core/DB_Management/Workflows_DB.py:2060-2075`) paged until a short page, and `WorkflowEngine(db=db).cancel(run.run_id, reason="account_taken_back")` for each (if PR 4a did not add the `reason` keyword, add it here as PR 4a's Task 5 describes it), each listed as kind `"workflow_run"` ("workflow runs" in the notice). A waiting run's wait returns on the cancel request (`core/Workflows/engine.py:531-532`), so the step it waited before still runs once before the run stops. With option (c) there is nothing to cancel: PR 4a cancels the run at its next boundary while the account is locked; skip Step 1b and say so in the PR body.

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
```

- [ ] **Step 1b (only with a waiting option in PR 4a):** add `test_take_back_cancels_the_accounts_waiting_runs`: a run of the account in `running` status and one of another user; after `_take_back`, the account's run is `cancelled` and in `report.paused` as `"workflow_run"`, the other user's run is unchanged.
- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: the retry rows remain and the dispatches are still due.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t3 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/lint/test_layering_contract.py`; all pass.
- [ ] **Step 5: Commit** `feat(authnz): a take-back drops the account's pending webhook retries (TASK-15683)`.

### Task 4: The take-back revokes links and collaborators made in its window

Owner decision 4: revoke them.

**Files:**
- Modify: `core/AuthNZ/take_back_sweep.py`, `core/AuthNZ/repos/prototype_workspaces_repo.py` (method after `revoke_shared_actor`, `:505-521`)
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py` (also imported by `test_account_lock_postgres.py`: both stores are in the AuthNZ database)

**Interfaces:**
- Produces, in `prototype_workspaces_repo.py`: `async def list_active_shared_actors_for_owner(self, *, owner_user_id: int) -> list[dict[str, Any]]`: `SELECT a.id, a.display_name, a.created_at FROM prototype_shared_actors a JOIN prototype_workspaces w ON w.id = a.prototype_workspace_id WHERE w.owner_user_id = ? AND a.revoked_at IS NULL`, through `self.fetchall`.
- Produces, in `take_back_sweep.py`: `async def revoke_window_links(user_id: int, *, since: datetime) -> tuple[int, int]`: share tokens from `SharedWorkspaceRepo(db_pool).list_tokens_for_user(user_id)` with no `revoked_at` and `parse_iso_utc(created_at) > since` go through `revoke_token(id)`; shared actors from `list_active_shared_actors_for_owner` with `parse_iso_utc(created_at) > since` go through `revoke_shared_actor(id)`. Returns `(share_links, shared_actors)`. The time filter is in Python, so the same code runs on both backends (`parse_iso_utc` accepts the PostgreSQL `datetime` and the SQLite ISO text, `core/Utils/iso_datetime.py:21-35`). `sweep_account` runs it as kinds `"share_link"` and `"shared_actor"`.

- [ ] **Step 1: Write the failing tests.**

```python
async def test_take_back_revokes_links_and_collaborators_made_in_its_window(lock_db):  # also on PostgreSQL
    # through ShareTokenService on lock_db.pool: one token for lock_db.user_id now, one aged 30 days
    # (lock_db.age("share_tokens", "created_at", id, timedelta(days=30))), one for another user;
    # one prototype workspace of lock_db.user_id with one shared actor now and one aged 30 days
    report = await _take_back(lock_db)
    assert report.removed["share_link"] == 1 and report.removed["shared_actor"] == 1
    # assert the new token and the new actor have revoked_at set, the aged ones and the other user's token do not
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: nothing revoked.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`, then `run_py t4pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`; all pass, no skips.
- [ ] **Step 5: Commit** `feat(authnz): a take-back revokes the share links and prototype collaborators made in its window (TASK-15683)`.

### Task 5: The owner is told and the removal is audited (TASK-15683 AC 2, AC 4 after Task 6's renumbering)

**Files:**
- Modify: `api/v1/schemas/reminders_schemas.py:100-118` (`NotificationKind`), `core/AuthNZ/take_back_sweep.py`, `core/AuthNZ/account_lock.py:377-410` (`redeem_unlock`), `apps/packages/api-types/openapi.fingerprint.json`, `apps/packages/api-types/paths.d.ts`
- Test: `tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`

**Interfaces:**
- Consumes: `SweepReport` (Task 2).
- Produces: `"account_taken_back"` in `NotificationKind`, with a comment naming its writer. In `take_back_sweep.py`: `ACCOUNT_TAKEN_BACK_KIND = "account_taken_back"`, `ACCOUNT_TAKEN_BACK_TITLE = "Your account was taken back"`; `def take_back_notice_message(report: SweepReport) -> str`; `async def write_take_back_notice(user_id: int, report: SweepReport, *, valid_after: datetime) -> bool`, which writes through `CollectionsDatabase.for_user(user_id=user_id)` and `create_user_notification(kind=..., title=..., message=..., severity="warning", source_domain="auth_session", link_type="settings_route", link_url="/settings/sessions", dedupe_key=f"account_taken_back:{user_id}:{int(valid_after.timestamp())}")` in `asyncio.to_thread`, as `sign_in_alert._write_in_user_db` does (`core/AuthNZ/sign_in_alert.py:141-143`); a failure in `SIGN_IN_ALERT_NONCRITICAL_EXCEPTIONS` is logged and returns False.
- Produces, in `redeem_unlock`: `report = SweepReport() if take_back is not None else None`; `valid_after = await clear_lock(user_id, take_back=take_back, sweep=report)`; return False when None; the audit metadata gains `**report.audit_metadata()` when `report` is not None; after the audit write, `await write_take_back_notice(user_id, report, valid_after=valid_after)` on a take-back only.
- Message (exact copy, parts joined by single spaces):
  1. `"Your sessions were ended, your password was replaced (set a new one with Forgot password), and API keys created since {since:%Y-%m-%d} were suspended. SSO links added since then were removed."`
  2. When any removed kind has a count and is not in `not_checked`: `"Also removed: {parts}."` with parts from `telegram_link` `"{n} Telegram link(s)"`, `share_link` `"{n} public link(s)"`, `shared_actor` `"{n} prototype collaborator(s)"`, `webhook_retry` `"{n} pending webhook retry(ies)"`, joined by `", "`, zero counts left out.
  3. When `paused` is not empty: `"These automations were paused; review each before you turn it back on: workflow schedules: {names}; scheduled tasks: {names}; agent triggers: {names}."` (and `workflow runs: {names}` with Task 3 Step 1b, those cancelled, not paused) listing only kinds with items, names joined by `", "`, at most 10 per kind followed by `", and {k} more"`; then, when agent triggers were paused, `"Change an agent trigger's secret before you turn it back on."`. Otherwise `"No automations were active."`.
  4. When `not_checked` is not empty: `"Could not check {kinds}; review them yourself."` with `workflow_schedule` "workflow schedules", `scheduled_task` "scheduled tasks", `agent_trigger` "agent triggers", `telegram_link` "Telegram links", `workflow_run` "workflow runs", `webhook_retry` "webhook retries", `share_link` "public links", `shared_actor` "prototype collaborators", joined by `", "`.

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

- [ ] **Step 2: Run, expect FAIL.** `run_py t5 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py`. Expected: `ImportError: take_back_notice_message`; before the Literal change the inbox test fails with a 500.
- [ ] **Step 3: Implement** as in Interfaces, then regenerate the OpenAPI files (command in Global Constraints).
- [ ] **Step 4: Run, expect PASS.** `run_py t5 tldw_Server_API/tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/Notifications`, then the OpenAPI `--check` command. Expected: all pass.
- [ ] **Step 5: Commit** `feat(authnz): the owner's inbox and the audit event say what a take-back paused and removed (TASK-15683)`.

### Task 6: Records, criterion 2, verification, pull request (TASK-15683 AC 2-4)

**Files:** the records in Files; `backlog/tasks/`.

- [ ] **Step 1: Criterion 2.** The tool cannot edit a criterion in place; it removes and adds (`tools/backlog-py/src/backlog_py/cli/main.py:40-41`): `task edit TASK-15683 --remove-ac 2 --ac "The owner is told what was removed by an inbox notification, and the removal is audited" --append-notes "Criterion 2 reworded: the unlock mail is sent before the link is redeemed and cannot list what was paused; the security page's notice belongs to PR 3b."`. The criteria renumber: old 3 (plain unlock) becomes 2, old 4 (ADR limits) becomes 3, the new one is 4. Every later step uses the new numbers.
- [ ] **Step 2: ADR 104.**
  - Header "Related task": add TASK-15683.
  - Decision (`:12`) and the take-back section (`:57`): replace "It does not remove Telegram links, agent triggers or scheduled workflows the intruder created (see Known limits)." with the sweep as built (owner decisions 1, 3 and 4).
  - New section "The take-back sweep (TASK-15683)" after the take-back: what is paused, removed, dropped and revoked, and that queued jobs are left (owner decision 3); inside the guarded block before the address restore; best-effort per store, `not_checked`; the audit metadata; the `account_taken_back` notice; the owner's answer on a plain unlock (criterion 3, owner decision 2, 2026-11-28); the link refusals for locked and deactivated owners (owner decision 5).
  - Known limits, remove: "A take-back, like an unlock, leaves what the intruder set up to act later ..."; the second sentence of "Public share links, chat share tokens and media tickets ..." (prototype private links). Rewrite the first sentence: chat share tokens and media tickets created before the lock keep serving.
  - Known limits, add: every line of "Known limits after this PR" below.
- [ ] **Step 3: Other docs.** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`: a section "Changes from the PR 4b plan (2026-11-28)": the sweep inside the take-back and why; webhook retries dropped and queued jobs left, with the reasons behind owner decision 3; window links revoked; the notice instead of the mail. `Docs/API-related/AuthNZ-API-Guide.md`, the take-back paragraph: one sentence on what the sweep does and that the owner finds the list in the inbox; one on refused links. `CHANGELOG.md` `[Unreleased]` under Security: "An account take-back pauses the account's automations, removes Telegram links bound since its window opened, drops its pending webhook retries, revokes the share links and prototype collaborators made in the window, and tells the owner in the inbox; public links of a locked or deactivated owner are refused (TASK-15683)". No "Before upgrading" note. Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff.
- [ ] **Step 4: Full verification**, one process at a time. Compare any failure with the same test on the base branch head before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py`
  - `run_py full-c tldw_Server_API/tests/Sharing tldw_Server_API/tests/PrototypeWorkspaces tldw_Server_API/tests/Notifications tldw_Server_API/tests/Workflows tldw_Server_API/tests/Agent_Client_Protocol tldw_Server_API/tests/Meetings tldw_Server_API/tests/AuthNZ_Federation`
  - `run_py full-d $(git grep -l -e ShareTokenService -e PrototypeAccessService -e decode_session_token -e clear_lock -e redeem_unlock -e TelegramRuntimeRepo -e list_tokens_for_user -e revoke_shared_actor -e NotificationKind -e magic-link/verify -- tldw_Server_API/tests | grep -v -e '^tldw_Server_API/tests/AuthNZ_SQLite/' -e '^tldw_Server_API/tests/Sharing/' -e '^tldw_Server_API/tests/PrototypeWorkspaces/' -e '^tldw_Server_API/tests/AuthNZ_Federation/' -e '^tldw_Server_API/tests/lint/' | tr '\n' ' ')`
  - Before the first run `touch "$TMPDIR/atb-start"`; after the last, `find Databases tldw_Server_API/Databases -newer "$TMPDIR/atb-start" -type f` prints nothing (those directories are mostly git-ignored, so `git status` would not show a write).
  - `run_py full-e tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`, the OpenAPI `--check`, `Helper_Scripts/ci/check_shard_coverage.py`, `git diff --check origin/dev...HEAD`.
  - Bandit on the touched app files when installed (`.venv/bin/python -m bandit -q <files>`), else record the skip.
- [ ] **Step 5: Close the task.** TASK-15683: `--check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4` (the renumbered criteria: 1 sweep, 2 plain-unlock decision, 3 ADR limits, 4 notice and audit) and the DoD items that hold, `--final-summary` (what changed, the test proving each AC, the PostgreSQL runs' pass and skip counts, the owner's answers), `--status Done`. Commit `docs(authnz): ADR 104 records the take-back sweep; close TASK-15683`.
- [ ] **Step 6: PR.** Push; open against `dev`. Body: Behaviour changes, Known limits after this PR, the owner's answers and what was built, the decisions the owner should see, "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips, what was not run, and "Change summary: waived by the owner (2026-11-23, session-feature PRs)". Then the clean-subagent review, its outcome posted on the PR.

## Known limits after this PR

- A take-back that gives up after three lost compare-and-sets, or fails after its sweep (another account took the address meanwhile, `TakeBackUnavailableError`, or the SSO link deletion raised), leaves the account locked with its automations paused and writes no notice; a later successful take-back finds them already paused and its notice does not list them.
- During the sweep the account's automations stop at once only in the process running the take-back; other processes see the lock up to 30 seconds later, and a fire that read `enabled` before the sweep's write runs once.
- Jobs of the exempt administrator domains an intruder queued through a locked administrator account run during the lock (PR 4a's owner decision) and are not cancelled here.
- A take-back request cancelled after its compare-and-set, during its final wait of up to a second (`account_lock.py:281-289`), leaves the account unlocked and swept but writes no audit event and no notice.
- A paused automation turned back on runs as the intruder left it: inputs, URLs, delivery addresses, and an agent trigger's secret until the owner changes it. A watchlist job keeps showing active while its schedule is disabled, until the owner edits it (`api/v1/endpoints/watchlists.py:3987-3996` copies `active` into the schedule).
- Every automation of the account is paused once, including the owner's own (owner decision 1).
- A store that fails is named in the notice and the audit event; nothing retries it.
- Queued jobs of the account, including any the intruder queued before the lock, run within 30 seconds of the take-back, and one stale slot per reminder, reading digest, connector sync, ingestion source and recurring question runs (owner decision 3). They work inside the account and spend its quota; the owner sees and can cancel them. Jobs already running finish. Cancelling them was considered and not built: it would wedge reminders and probably digests, leave Chatbooks and VN export records showing queued, and delete staged uploads (the facts under owner decision 3).
- With a waiting option in PR 4a (its question 1 is still open, (c) cancel advised), a run the take-back cancels (Task 3 Step 1b) still runs the step it was waiting before, once.
- A plain unlock sweeps nothing and does not list what was created during the lock (owner decision 2).
- A deactivated user's public links and prototype collaborator tokens stop working until reactivation (owner decision 5).
- The owner's own share links and prototype collaborators created after the take-back window opened are revoked with the intruder's (owner decision 4).
- Chat share links and Audio Studio media tickets of a blocked owner keep serving. Share links and prototype collaborators created before the take-back window are kept.
- Not swept: Slack and Discord policy mappings (administrator-only), connector sources and OAuth accounts an intruder linked (they keep syncing data into the account), completion-webhook URLs inside workflow definitions, meetings integration settings, reminders, reading digests, BYOK keys and MCP external credentials (used only when the owner's own requests or automations run).
- The sweep may create an empty workflow-scheduler file for a user who had none (`WorkflowsSchedulerDB` builds its schema on open).

## Not verified

- On a PostgreSQL store served by a non-owner role where the Telegram tables were never created, deletion relies on `asyncpg.UndefinedTableError`; not run.
- Whether Starlette cancels the verify handler when the client disconnects in this middleware stack; the cancellation test covers the code path either way.
- What a cancelled queued job would leave behind in the domains not named under owner decision 3, and whether the reading digest worker is the only writer of its schedule's terminal status, as the reminder worker is. Recorded because decision 3 rests partly on them; nothing in this plan cancels a job.
- That patching `DB_Manager.single_user_workflows_path` redirects every later `create_workflows_database()` call in the process (the module computes it at import, `core/DB_Management/DB_Manager.py:169-173`, and `_sync_db_manager_path_defaults` may re-derive it); the path test catches it if not.
- That the `sqlite3.connect` recorder sees every SQLite open of the sweep (aiosqlite and the backend factory call `sqlite3.connect` through the module; a module that bound `connect` by name at import would escape it).
- The tenant ids an account's workflow runs use, for Task 3 Step 1b (`"default"` and the account's tenant claim are assumed).
- How the WebUI shows an `account_taken_back` item: `kind` is typed as a string and no branch on it was found; not run in a browser. The toast bridge skips only `new_sign_in`, so the notice is toasted too.
- The arrangement of the staged-upload, shared-actor and prototype-exchange tests follows existing tests that were located but not read line by line.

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
  - C-2: the owner questions state the assumption that PR 4a answered "cancel"; Task 3 Step 1b cancels waiting runs, with `reason="account_taken_back"`, if PR 4a shipped a waiting option.
  - Minors applied: criterion 2 is reworded by `--remove-ac 2 --ac ...` with the renumbering named (`tools/backlog-py/src/backlog_py/cli/main.py:40-41`); "nothing it pauses fires meanwhile" reworded and the cross-process lag added to the known limits; a take-back that fails after its sweep (`TakeBackUnavailableError`, an SSO deletion error) is a known limit; new tests for the cache invalidation inside the sweep and for the take-back window through a real take-back; a kind that completed in an earlier attempt is no longer named in `not_checked`; the kind order is stated in Interfaces; the cost of reading every DLQ row is stated; the exempt administrator jobs that survive a take-back are a known limit. Minors declined: none.
- 2026-11-28, owner answers (all five questions answered; none open):
  - Question 1 (what a take-back pauses): option C, every enabled or configured automation, with the warning to change an agent trigger's secret.
  - Question 2 (plain unlock): no sweep; the answer TASK-15683 criterion 3 requires, recorded in ADR 104.
  - Question 3 (queued jobs and webhook retries): leave queued jobs (a known limit) and drop the webhook retries; the cancel variant and its PostgreSQL row-level security test were removed from Task 3.
  - Question 4 (links and collaborators made in the window): "revoke them".
  - Question 5 (links of a blocked owner): refused for locked and deactivated owners alike, one check.
  - PR 4a's question 1 stays open there (owner asked for advice; (c) cancel advised); Task 3 Step 1b stays conditional on what PR 4a ships.
