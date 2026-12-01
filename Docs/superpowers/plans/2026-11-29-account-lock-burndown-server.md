# Account Lock Burn-down, PR A: Server and Security (TASK-15680, TASK-15852, TASK-15853) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-29-account-lock-burndown-server.md` (the branch's first commit).

**Goal:** MFA protects enrolment, emailed sign-in and unlock links (a take-back turns it off; the console can turn it off), the background pause reaches the work it missed and leaves records the owner can see, blocked-owner reads never run on the caller's thread, and an int Jobs owner is stored and counted as text.

**Architecture:**
- Jobs: `CreateJobCommand.__post_init__` stores the owner as text; every create and admit path builds one before the SQL and the fair-share count read it.
- Pause: `blocked_owners` reads only in its refresh thread, waits only for the rest of the deadline, and reads once more after a wait that left the state stale. Three producers check the blocked set: the WebSub push after its signature check, the claims-alert loops, WebSub renewal. A skipped audio briefing mirrors a failed projection; a skipped automation records a `skipped` run.
- MFA: `/auth/mfa/verify` guards the user's row, checks the password and writes MFA on one transaction (as the email change does); `/auth/magic-link/verify` runs a code step before the link is spent, on a service built on the current pool; a take-back clears MFA; `reset_admin_password --disable-mfa` clears it from the console; the WebUI link page asks for the code.

**Tech Stack:** FastAPI, pydantic v2, SQLite and PostgreSQL (asyncpg, psycopg), pytest; TypeScript, React, Next.js, vitest and Testing Library (the link page and the shared UI's auth service).

**Spec:** `backlog/tasks/task-15680 - MFA-enrolment-needs-the-password-magic-link-sign-in-and-unlock-need-an-MFA-step.md`, `task-15852 - Pause-the-background-work-the-account-lock-does-not-reach-yet.md`, `task-15853 - An-int-owner-user-id-breaks-Jobs-quota-and-fair-share-checks-on-PostgreSQL.md`, and `Docs/ADR/104-account-security-lock.md`. Binding: `/Users/macbook-dev/.cache/t13950-ledgers/2026-11-29-lock-burndown/plan/decisions.md`, the review `review-1.md` and the rulings `review-1-rulings.md` beside it. Research with file and line: `../research/`. Line numbers are hints only.

**Order with the other plan.** This is PR A of two. PR B (`2026-11-29-account-lock-burndown-clients.md`: the zone designator, admin-ui, the WebUI minors, two test-infrastructure tasks) relies on nothing here. Both edit `apps/tldw-frontend/routes/auth-magic-link.tsx` and `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx` in different places; the order of work is PR A then PR B, and whichever merges second resolves the overlap.

## Decisions that do not hold

- **TASK-15853, "a SQLite test that the stored value is text".** It cannot fail before the change: `jobs.owner_user_id` is `TEXT` (`core/Jobs/migrations.py`), and SQLite's column affinity already stores `7` as `'7'`. Built as a guard (Task 1); the failing-first proofs are a unit test of `CreateJobCommand` and the PostgreSQL quota and per-user-limit tests.

Values the decisions left open and this plan fixes: `Retry-After: 3600` on the WebSub 503; the wrong-code error code `mfa_invalid`; the 403 status of the `/mfa/verify` password refusal (the email change's); the automation skip reason in `failure_reason.message` (as the consumer's own skips carry theirs); a take-back fails closed when it cannot clear MFA (as for SSO links); the normalization in `CreateJobCommand.__post_init__` (`_build_create_job_command` is not on every path: `admit_resource_job`, `retry_failed_job_admission`, `core/Claims_Extraction/claims_jobs.py`, `core/Notes_Graph/semantic_jobs.py`, `core/Sharing/shared_workspace_clone_operations.py` and `core/Jobs/operations/resource.py` build `CreateJobCommand` themselves).

## The owner's answer (2026-11-29)

**A take-back on an account with two-factor authentication on: the link works without asking for a code, and it turns two-factor authentication off.** The owner said yes to the recommendation on 2026-11-29. The authenticator may have been added by the intruder, and asking for its code would let the intruder keep the owner out for good. Not chosen: turning off only an authenticator set up in the 7 days before (a database change on both backends). Task 5 builds this as written; nothing waits on the owner.

## Decisions recorded here

- **A lost authenticator (coordinator ruling, 2026-11-29).** The owner unlocks with a backup code, or an administrator unlocks the account and turns MFA off (`POST /admin/users/{user_id}/security-unlock`, then `POST /admin/users/{user_id}/mfa/disable`), or an administrator with shell access runs the console reset with `--disable-mfa`. No way past the code on the link.
- **Password sign-in keeps treating a failed MFA lookup as MFA off** (`auth.py` `login`), while emailed links fail closed. Not aligned here; ADR 104 records it and it becomes a criterion of the WebUI password sign-in task this PR files.

## Behaviour changes

- `POST /api/v1/auth/mfa/verify` needs `current_password`: 403 `current_password_required` or `current_password_invalid`; a locked account gets 423. The row guard, the password check and the MFA write run on one transaction, so a take-back that starts meanwhile waits and then clears what was written. `/auth/mfa/setup` is unchanged.
- `POST /api/v1/auth/magic-link/verify` takes `mfa_token`. For an account with MFA on and a link that is not a take-back: 401 `mfa_required` without a code, 401 `mfa_invalid` with a wrong one, the link unused; 503 when MFA cannot be read. A take-back link turns MFA off.
- `python -m tldw_Server_API.app.core.AuthNZ.reset_admin_password --username U --new-password P --disable-mfa` also turns MFA off, with an audit event.
- The lock mail says that an account with two-factor authentication must use the link, not the token field, and that a take-back link turns two-factor authentication off.
- A blocked owner's WebSub push gets 503 with `Retry-After: 3600` after its signature check; claims-alert evaluation and emails and WebSub renewal skip blocked owners; `GET /watchlists/runs/{run_id}/audio` answers `failed` with `fallback_reason` `owner_blocked` after a skipped audio briefing whose attempt was still open; a skipped automation leaves one `skipped` run per stretch of skips.
- Blocked-owner reads never run on the caller's thread; an off-loop caller waits only for the rest of the 5-second deadline; a hung read is replaced once per 30 seconds.
- An int `owner_user_id` is stored and counted as text: Jobs quotas and the per-user limit hold on PostgreSQL.
- WebUI: the link page asks for the code; the take-back notice says two-factor authentication was removed.

## Global Constraints

- **Base and order.** Work on the one checkout in this order: the background-pause PR (TASK-15851), the take-back sweep (TASK-15683), this PR, then PR B. Branch `feat/account-lock-burndown-server` from `origin/dev` after TASK-15851 and TASK-15683 have merged; record the base commit in the PR body. `WT=/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/account-lock-webui`. The first commit adds this file. One PR against `dev`. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **The checkout is shared** (another session's runs and edits can move it). Every implementer brief carries this procedure:
  1. Before each task, `git status --short` is empty and `git rev-parse --abbrev-ref HEAD` is `feat/account-lock-burndown-server`; if not, stop and report.
  2. To compare a failure with the base: commit the work in progress (`wip: <task>`), record `git rev-parse HEAD`, `git checkout --detach <base>`, run the one test, `git checkout feat/account-lock-burndown-server`, confirm HEAD is the recorded commit and `git status --short` is empty, then fold the wip commit into the task's commit (`git reset --soft HEAD~1` before committing).
  3. Never do step 2, a cold run or a long suite while another session is running tests in this tree; ask the coordinator first.
- **Re-verify every cited line at branch time**; cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`, unless they start with `apps/`.
- **Python tests run one pytest process at a time** through `run_py <id> <files...>`: `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/alb-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/alb-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it (report `NOT RUN (disk guard)`). Remove `$TMPDIR/alb-<id>` afterwards. `tests/lint` runs carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. The shell refuses compound commands that contain git: run a `git grep` alone first and paste its file list into `run_py`. A command the shell calls too complex goes into a zsh script under `$TMPDIR` written with the Write tool.
- **Frontend tests run one vitest process at a time:** `ui_test <files...>` = `(cd "$WT/apps/packages/ui" && bunx vitest run <files...> --maxWorkers=2)`; `web_test <files...>` = `(cd "$WT/apps/tldw-frontend" && bunx vitest run <files...> --maxWorkers=2)`.
- **Frontend gates** (Task 7 and Task 8): `(cd "$WT/apps/packages/ui" && bun run typecheck)`, `(cd "$WT/apps/tldw-frontend" && bun run typecheck --incremental false)`, `(cd "$WT/apps/tldw-frontend" && bunx tsc --project tsconfig.strict.json)`, `(cd "$WT/apps/tldw-frontend" && bun run lint)`, `bun run lint:ui` there (never add suppressions), `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`, `(cd "$WT/apps/extension" && bun run check:i18n:dupes)`. Record the base result of every gate at setup (error counts and failing files: the design-system check and some web test files already fail on `dev`); a gate passes when it adds nothing to its base. New shared-UI strings go into `apps/packages/ui/src/assets/locale/en/settings.json` with the English fallback in every `t()` call; web route files use plain English and import `TldwAuth` and `TldwApiClient` only dynamically.
- **New English text** is the text this plan gives, in plain short sentences. No `…` character; existing strings write three dots ("Signing in...").
- **PostgreSQL.** AuthNZ tests use `isolated_test_environment` (`tests/AuthNZ/conftest.py`); `test_account_lock_postgres.py`'s `lock_db` re-runs the SQLite module's `lock_db` tests it imports. Jobs tests use `jobs_pg_dsn` (`tests/Jobs/conftest.py`) and `pg_jobs`, skipped unless `RUN_JOBS=1`. Every PostgreSQL run sets `TLDW_TEST_POSTGRES_REQUIRED=1`. A skipped PostgreSQL test is reported, never counted as passed.
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106).** The local runs are the evidence; the PR body lists each with its pass and skip counts.
- **Shards.** No new test file. Run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` at setup (record `new_uncovered`) and before the PR; it must not grow.
- **AuthNZ coverage job.** This PR adds 21 tests to `tests/AuthNZ_SQLite` (5 in Task 2, 14 in Task 5, 2 in Task 6; about 2.5 minutes at 6.5 s each); PR B makes that directory faster.
- **Gates and the room each has:**
  - `tests/lint/test_function_size_ratchet.py` (300 lines or the baseline ceiling): none of the functions grown here is in `function_size_baseline.json`; `verify_magic_link` (about 217 lines) grows by about 3, `verify_mfa_setup` by about 10.
  - `tests/lint/test_endpoint_monkeypatch_ratchet.py`: **no new test patches a name on an endpoint module** (`api/v1/endpoints/auth.py`, `collections_websub.py`, `watchlists.py`). Patch the collaborator in its core or service module, or use real data. Changing an existing test's assertions or stub, or adding a parametrize case, adds no patch site.
  - `tests/lint/test_no_raw_sql_in_endpoints.py`: the new SQL goes in `services/auth_service.py`, `core/AuthNZ/password_service.py` and `core/AuthNZ/repos/mfa_repo.py`.
  - `tests/lint/test_layering_contract.py`: new edges `core.Watchlists`, `services` and `core.AuthNZ` to `core.AuthNZ` are same-layer (`core/Watchlists/pipeline.py` already imports `core.AuthNZ`).
  - `test_scope_predicate_ratchet.py`, `test_service_singleton_ratchet.py`, `test_env_read_ratchet.py` (no new environment read in app code; 3600 is a module constant), `test_noncritical_exception_tuples.py`: run them; no change is expected.
  - Ruff on a task's Python files before its first edit and after: no new finding. Each `except Exception` carries `# noqa: BLE001 - <reason>`.
  - Test quality: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce`. Patch with `monkeypatch.setattr` and plain functions; never `obj.attr = _TestClass(...)`; every test asserts a stored effect or a return value besides any call list; at most three patches per test in a file marked `integration`.
  - OpenAPI: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts`. Task 5 changes two request schemas and regenerates the fingerprint with `--fingerprint apps/packages/api-types/openapi.fingerprint.json`; `paths.d.ts` stays unchanged.
  - `git diff --check` is clean, this plan included.
  - Docs mirror: an edit under `Docs/ADR`, `Docs/API-related` or `Docs/User_Guides` needs `bash Helper_Scripts/refresh_docs_published.sh` and its `Docs/Published` diff in the same commit; `Docs/Design` is not mirrored.
- **No migration**, no new dependency, no new setting or environment variable in app code. Loguru; log user ids, never tokens, codes, passwords or addresses.
- **Each task** ends with tests that fail before its change and pass after (guards are marked), then a commit citing its TASK id and ending with the executing session's `Co-Authored-By` trailer (second `-m`).
- **Backlog:** only `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task ...`. This PR files `TASK-15900` and `TASK-15901` (PR B files a follow-up task of its own); the coordinator picks explicit free ids at execution and substitutes them everywhere. Stage with `git add -A backlog/tasks`.
- **Before merge:** the ADR-004 Change summary is waived for this PR (owner, 2026-11-29: the waiver extends to both account-lock burn-down PRs); record it in the PR body as a full "## Change summary" section saying so. A clean-subagent `/superpowers:requesting-code-review` on the local range before the PR is opened, its outcome posted on the PR; merge only when clean.

## Review Focus

1. **A code typed or pasted with spaces** (`123 456`, ` 123456 `) on the link page: sent without spaces and accepted. Task 7 `strips spaces from the code before sending it`.
2. **A used link of an account with MFA on:** answered as a used link (400), never asked for a code, never used to test codes. Task 5 `test_spent_link_of_an_mfa_account_is_refused_before_the_code_step` (a guard: it passes before Task 5 and fails if the code step ever comes before the spent check).
3. **A take-back while the intruder is turning MFA on:** the take-back waits and then clears what the enrolment wrote; an enrolment after a committed take-back is refused on the new password. Task 5 `test_take_back_waits_for_an_in_flight_mfa_enrolment_and_then_clears_it_pg` and `test_mfa_enrolment_after_a_committed_take_back_is_refused_on_the_new_hash`.
4. **A skipped audio task delivered after a real success:** the finished projection stays. Task 4 `test_a_skip_never_overwrites_a_finished_audio_projection`.
5. **An account locked twice with a real run between:** each stretch of skipped fires leaves its own `skipped` run. Task 4 `test_a_skip_after_a_real_run_records_a_new_skipped_run`.

---

### Task 1: Jobs store an int owner as text (TASK-15853)

Model: standard (sonnet).

**Files:**
- Modify: `tldw_Server_API/app/core/Utils/jobs_operation_contracts.py` (`CreateJobCommand.__post_init__`)
- Test: `tldw_Server_API/tests/Jobs/test_jobs_operation_contracts.py`, `tldw_Server_API/tests/Jobs/test_fair_share_exempt.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `CreateJobCommand.owner_user_id` is always `str | None`: `None` stays `None`, any other value becomes `str(value)`. `_prepare_job_admission` passes `command.owner_user_id` to `_count_active_jobs_for_user`; the PostgreSQL admission (`core/Jobs/operations/postgres/admission.py`), the submits-per-minute count (`core/DB_Management/jobs_failed_requeue.py`) and the idempotency lookups read `command.owner_user_id`. So the text value reaches each of them and, through the count, `scoped_rls_context`, whose `(owner_user_id or "").strip()` raised `AttributeError` on an int in an admin context (swallowed by `_JOB_NONCRITICAL_EXCEPTIONS`). The four producers (`services/reminders_scheduler.py`, `services/scheduled_task_automation_scheduler.py`, `services/reading_digest_scheduler.py`, `services/scheduled_task_automation_service.py`) are not changed.

- [ ] **Step 1: Write the failing tests.** `test_fair_share_exempt.py` gains `import sqlite3`; its `jobs` fixture runs each test on SQLite and, with `RUN_JOBS=1`, PostgreSQL. The tests call `create_job(owner_user_id=7)` as the four producers do.

```python
# test_jobs_operation_contracts.py
def test_create_job_command_stores_an_int_owner_as_text() -> None:
    assert CreateJobCommand("test", "default", "noop", {}, 7).owner_user_id == "7"
    assert CreateJobCommand("test", "default", "noop", {}, "7").owner_user_id == "7"
    assert CreateJobCommand("test", "default", "noop", {}, None).owner_user_id is None

# test_fair_share_exempt.py
@pytest.mark.parametrize(("quota", "refusal"), [
    ("JOBS_QUOTA_SUBMITS_PER_MIN_AUDIO", "submits per minute"), ("JOBS_QUOTA_MAX_QUEUED_AUDIO", "max queued")])
def test_an_int_owner_is_admitted_and_counted_by_the_submit_quotas(jobs, monkeypatch, quota, refusal):
    monkeypatch.setenv(quota, "1")
    first = jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)
    assert (first["status"], first["owner_user_id"]) == ("queued", "7")
    with pytest.raises(ValueError, match=refusal):  # the int and the string are one owner
        jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7")

@pytest.mark.parametrize("admin", [False, True], ids=["plain", "admin-rls-context"])
def test_the_per_user_limit_counts_an_int_owners_active_jobs(jobs, monkeypatch, admin):
    monkeypatch.setenv("JOBS_MAX_PER_USER", "1")
    with JobManager.scoped_rls_context(is_admin=admin, domain_allowlist=None, owner_user_id=None):
        jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)
        with pytest.raises(ValueError, match="maximum concurrent job limit"):
            jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)

def test_an_int_owner_is_stored_as_text_on_sqlite(tmp_path, monkeypatch):  # guard: TEXT affinity already does this
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    JobManager(db_path=tmp_path / "jobs.db").create_job(
        domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        assert conn.execute("SELECT typeof(owner_user_id), owner_user_id FROM jobs").fetchone() == ("text", "7")
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/Jobs/test_jobs_operation_contracts.py tldw_Server_API/tests/Jobs/test_fair_share_exempt.py`: only the contract test fails (`7 != "7"`). `TLDW_TEST_POSTGRES_REQUIRED=1 RUN_JOBS=1 run_py t1pg tldw_Server_API/tests/Jobs/test_fair_share_exempt.py`: the quota cases fail with `operator does not exist: text = smallint`; both limit cases admit the second job.
- [ ] **Step 3: Implement** in `CreateJobCommand.__post_init__`: `object.__setattr__(self, "owner_user_id", None if self.owner_user_id is None else str(self.owner_user_id))`, beside the existing `expired_lease_policy` write. The annotation stays `str | None`.
- [ ] **Step 4: Run, expect PASS.** The two commands of Step 2; `run_py t1b tldw_Server_API/tests/Jobs/test_jobs_admission_operations_sqlite.py tldw_Server_API/tests/Jobs/test_jobs_quotas_sqlite.py tldw_Server_API/tests/Notifications/test_automation_definition_feed.py`; `TLDW_TEST_POSTGRES_REQUIRED=1 RUN_JOBS=1 run_py t1bpg tldw_Server_API/tests/Jobs/test_jobs_quotas_postgres.py tldw_Server_API/tests/Jobs/test_jobs_admission_operations_postgres.py`; ruff. All pass; no PostgreSQL skip.
- [ ] **Step 5: Commit** `fix(jobs): an int owner is stored and counted as text, so quotas and the per-user limit hold on PostgreSQL (TASK-15853)`.

### Task 2: Every blocked-owner read runs in the refresh thread (TASK-15852 criterion 4)

Model: most capable (opus).

**Pre-flight.** `core/AuthNZ/blocked_owners.py` and its tests are being changed by the background-pause fix round while this plan is written. Re-read the module and `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py` on the branch before Step 1, and apply the rule below to what is there; where a name below no longer exists, use its successor and say so in the task report.

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/blocked_owners.py` (`_snapshot`, a new `_start_refresh`, the module docstring)
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`; add `test_off_the_loop_reads_run_in_the_refresh_thread_and_see_a_lock_set_just_before` to the import list of `tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`

**Interfaces:**
- Consumes: `_State` (`lock` is a plain, non-reentrant `threading.Lock`; `cond` a `Condition` on it), `_refresh`, `_Token = (started_at, key, reset_count)`, `READ_DEADLINE_SECONDS = 5.0`, `BLOCKED_OWNER_CACHE_SECONDS = 30.0`, `REFRESH_THREAD_NAME`, `_monotonic`.
- Produces: the public API unchanged. `def _start_refresh(token: _Token, invalidations: int, database_url: str, auth_mode: str) -> bool`, called **without** the lock held: starts `_refresh` in a daemon thread named `REFRESH_THREAD_NAME`; on `RuntimeError` from `Thread.start` it takes the lock, clears the running mark if it is still `token`, notifies, releases, logs the existing warning `"Blocked owners not refreshed ({}); the refresh thread did not start"` and returns False.
- The rule in `_snapshot` (decisions plus review S2):
  - `_refresh` never runs on the caller's thread.
  - A running refresh is replaced only when it started at least `BLOCKED_OWNER_CACHE_SECONDS` ago, on the loop and off it.
  - On an event-loop thread the call never waits (unchanged; `blocked_owner_keys()` still answers None for at most 5 seconds before the first read, then `()` with one warning).
  - Off the loop, when a refresh is due, in this shape:
    1. Under the lock: start a new token (none running, or the running one past its 30 s) or take the running token; let `target` be that token.
    2. Release the lock.
    3. For a new token, call `_start_refresh`; on False answer the snapshot as it is (no read).
    4. If `target` started less than `READ_DEADLINE_SECONDS` ago, re-acquire the lock and `cond.wait_for(lambda: _state.refreshing is not target, READ_DEADLINE_SECONDS - (now - target[0]))`; a refresh running for `READ_DEADLINE_SECONDS` or longer is hung and nobody waits for it.
    5. After the wait, once only: when the state is still due and no refresh is running and deadline time remains, repeat steps 1 to 4 with the remaining time. This makes a lock set by `invalidate()` while a read was in flight visible to the waiting caller.
    6. Answer the snapshot as it then is.
  - Token rules, warnings, fail-open, `invalidate()`, `reset()` and `_after_fork_in_child` unchanged.
- `cond.wait_for` takes real seconds; the time arithmetic uses `_monotonic` (patched in tests).

- [ ] **Step 1: Write the failing tests and adapt four.**

```python
async def test_off_the_loop_reads_run_in_the_refresh_thread_and_see_a_lock_set_just_before(lock_db, monkeypatch):
    names, has_read, release = [], threading.Event(), threading.Event()
    real = users_repo.read_blocked_user_ids_sync
    def _recording_and_held_once(*args, **kwargs):
        names.append(threading.current_thread().name)
        ids = real(*args, **kwargs)
        if len(names) == 1:  # the first read is held after reading, as in
            has_read.set()   # test_an_invalidation_during_a_refresh_makes_the_next_call_read_again
            release.wait(10)
        return ids
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _recording_and_held_once)
    blocked_owners.reset()  # on PostgreSQL the app's lifespan may have read already
    try:
        assert blocked_owner_keys() is None  # the first read starts and is held after reading
        assert has_read.wait(5)
        assert await set_lock(lock_db.user_id) is not None  # invalidates while the read is in flight
        threading.Timer(0.3, release.set).start()  # lets the caller below reach its wait first
        assert await owner_blocked_async(lock_db.user_id)
    finally:
        release.set()
        _join_refreshes()
    assert len(names) == 2 and set(names) == {blocked_owners.REFRESH_THREAD_NAME}

async def test_callers_off_the_loop_return_at_once_while_a_refresh_hangs(lock_db, monkeypatch):
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        started = time.perf_counter()
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
        assert time.perf_counter() - started < 1.0  # before the change the hung read ran inline, about 10 s
        assert len(_refresh_threads()) == 1
    finally:
        release.set()
        _join_refreshes()

async def test_an_off_loop_caller_waits_only_for_the_rest_of_the_deadline(lock_db, monkeypatch):
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS - 0.1  # 0.1 s of the deadline left
        started = time.perf_counter()
        await asyncio.to_thread(blocked_owner_ids)
        assert time.perf_counter() - started < 1.0  # before the change it waited 5 s
    finally:
        release.set()
        _join_refreshes()

async def test_a_hung_refresh_is_replaced_at_most_once_per_cache_period(lock_db, monkeypatch):
    release, now = threading.Event(), _fake_clock(monkeypatch)
    start = now[0]
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        blocked_owner_keys()
        for offset, threads in ((5.1, 1), (29.9, 1), (30.0, 2), (59.9, 2), (60.0, 3)):
            now[0] = start + offset
            blocked_owner_keys()
            assert len(_refresh_threads()) == threads, offset
    finally:
        release.set()
        _join_refreshes()

async def test_off_the_loop_a_refresh_thread_that_cannot_start_reads_nothing(lock_db, monkeypatch):
    await lock_user(lock_db.user_id)
    reads, original_start = [], threading.Thread.start
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", lambda *a, **k: reads.append(1) or frozenset({1}))
    def _start(thread):  # only the refresh thread fails; the executor's own threads still start
        if thread.name == blocked_owners.REFRESH_THREAD_NAME:
            raise RuntimeError("can't start new thread")
        return original_start(thread)
    found, sink = _warnings()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(threading.Thread, "start", _start)
            assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    finally:
        logger.remove(sink)
    assert reads == [] and any("did not start" in w for w in found)
```

  Adapt: `test_a_refresh_after_a_hung_one_applies` advances the clock by `blocked_owners.BLOCKED_OWNER_CACHE_SECONDS` before it expects the second refresh; `test_a_late_first_read_applies_when_it_finishes` asserts `len(_refresh_threads()) == 1` after the `()` answer (no second refresh before 30 s); `test_lookup_failure_keeps_the_last_set_and_logs` and `test_first_lookup_failure_pauses_nothing_and_logs` call `_join_refreshes()` inside their `try` before `logger.remove(sink)` (the refresh thread logs after it wakes the caller).
- [ ] **Step 2: Run, expect FAIL.** `run_py t2 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py`: the five new tests fail (the read ran on the executor's thread, or the waiting caller answered from the pre-lock set when it arrived first; about 10 s; 5 s; a second thread at offset 5.1; the read ran inline), and so does the adapted `test_a_late_first_read_applies_when_it_finishes`. The other three adapted tests pass before the change too.
- [ ] **Step 3: Implement** the rule in Interfaces; rewrite the module docstring's off-loop sentence to match.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2; `TLDW_TEST_POSTGRES_REQUIRED=1 run_py t2pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`; `run_py t2b tldw_Server_API/tests/Jobs/test_jobs_acquire_operations_sqlite.py tldw_Server_API/tests/Workflows/test_workflows_scheduler.py tldw_Server_API/tests/Claims/test_claims_review_metrics_jobs_scheduler.py`; `run_py t2lint tldw_Server_API/tests/lint/test_service_singleton_ratchet.py tldw_Server_API/tests/lint/test_noncritical_exception_tuples.py tldw_Server_API/tests/lint/test_function_size_ratchet.py --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`; ruff. Run Step 2's file three times: no failure (the timing tests must not be flaky).
- [ ] **Step 5: Commit** `fix(authnz): every blocked-owner read runs in the refresh thread, waits only for the rest of its deadline, and a hung read is replaced once per 30 seconds (TASK-15852)`.

### Task 3: WebSub push, claims-alert emails and WebSub renewal skip a blocked owner (TASK-15852 criteria 1 and 2)

Model: standard (sonnet).

**Files:**
- Modify: `tldw_Server_API/app/api/v1/endpoints/collections_websub.py` (`websub_push_callback`: after the signature check, before `parse_push_items`), `tldw_Server_API/app/services/claims_alerts_scheduler.py` (`run_claims_alerts_once`: one read before the backend branch, the check at the top of both user loops), `tldw_Server_API/app/core/Watchlists/websub.py` (`renew_expiring_subscriptions`: one read before the user loop, the check before `WatchlistsDatabase.for_user`), `Docs/ADR/104-account-security-lock.md` and its `Docs/Published` copy
- Test: `tldw_Server_API/tests/Collections/test_websub.py`, `tldw_Server_API/tests/Claims/test_claims_alerts_scheduler.py`

**Interfaces:**
- Consumes: `blocked_owners.owner_blocked_async`, `blocked_owner_ids`, `is_blocked`, `OWNER_BLOCKED_REASON`.
- Produces: `HTTPException(status_code=503, detail="temporarily_unavailable", headers={"Retry-After": "3600"})` (module constant `_BLOCKED_OWNER_RETRY_AFTER_SECONDS = 3600`) for a blocked path `user_id`, after `verify_hub_signature` passed, so an anonymous caller still gets 404, 410 or 403 first; nothing is parsed, stored or timestamped. The two loops read `ids = await asyncio.to_thread(blocked_owners.blocked_owner_ids)` once per run and `continue` for `is_blocked(ids, user_id)` with a DEBUG line naming the user id and `owner_blocked`; the claims loops skip the evaluation too (it creates alert events).

- [ ] **Step 1: Write the failing tests.** No test patches a `collections_websub` name: the push tests use a real subscription. In each push test, after `websub_app`: `monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))`, and the settings value set and restored by the test itself (`previous = settings.get("USER_DB_BASE_DIR")`, `settings.USER_DB_BASE_DIR = str(tmp_path)`, restored in `finally` before the fixture's finalizer runs; a `monkeypatch.setitem` would be undone after the fixture's finalizer and write `Databases/test_websub_api` back for later tests). Then `WatchlistsDatabase.for_user(user_id)`: `create_source`, `create_websub_subscription(..., callback_token=..., secret=...)`, `update_websub_subscription(sub.id, {"state": "verified"})`; sign `ATOM_PUSH_XML` as `test_push_notification_valid_signature` does.

```python
def test_push_of_a_blocked_owner_is_answered_503_and_not_processed(websub_app, monkeypatch, tmp_path):
    # user 705, token "push-blocked-token", secret "push-blocked-secret"
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({705}))
    with TestClient(websub_app) as client:
        r = client.post("/api/v1/websub/callback/705/push-blocked-token", content=body,
                        headers={"X-Hub-Signature": f"sha256={digest}"})
    assert (r.status_code, r.headers["Retry-After"], r.json()["detail"]) == (503, "3600", "temporarily_unavailable")
    assert db.get_websub_subscription(sub.id).last_push_at is None

def test_push_with_a_bad_signature_is_refused_before_the_owner_check(websub_app, monkeypatch, tmp_path):
    calls = []  # user 706; guard: pins the order
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: calls.append(1) or frozenset({706}))
    # post with "X-Hub-Signature: sha256=wrong"
    assert (r.status_code, r.json()["detail"], calls) == (403, "invalid_signature", [])

async def test_renewal_skips_a_blocked_owner_until_the_unlock(tmp_path, monkeypatch):
    # USER_DB_BASE_DIR -> tmp_path (env and settings, restored as above); WEBSUB_CALLBACK_BASE_URL ->
    # "https://test.example.com/api/v1"; user 7: a verified subscription, expires_at an hour ago
    sent = []
    async def _subscribe(**kwargs):
        sent.append(kwargs["topic_url"])
        return {"ok": True}
    monkeypatch.setattr(websub, "send_subscribe_request", _subscribe)
    monkeypatch.setattr(websub, "_iter_user_ids_with_websub", lambda: [7])
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))
    assert await websub.renew_expiring_subscriptions() == 0
    assert sent == [] and db.get_websub_subscription(sub.id).state == "verified"
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset())
    assert await websub.renew_expiring_subscriptions() == 1
    assert db.get_websub_subscription(sub.id).state == "pending"

# test_claims_alerts_scheduler.py; _evaluator and called as in test_claims_alerts_scheduler_scans_sqlite_users
async def test_claims_alerts_skip_a_blocked_owner_on_sqlite(tmp_path, monkeypatch):
    sent = []
    async def _send(*, target_user_id, db):
        sent.append(target_user_id)
    monkeypatch.setattr(claims_alerts_scheduler, "send_claims_alert_email_digest_for_scheduler", _send)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({1}))
    processed = await run_claims_alerts_once(evaluator=_evaluator, window_sec=60, baseline_sec=120)
    assert (processed, called, sent) == (1, ["2"], ["2"])

async def test_claims_alerts_skip_a_blocked_owner_on_postgres(monkeypatch):
    @contextlib.contextmanager
    def _db(**_kwargs):
        yield SimpleNamespace(list_claims_monitoring_user_ids=lambda: [1, 2])
    monkeypatch.setattr(claims_alerts_scheduler, "content_db_settings", SimpleNamespace(backend_type=BackendType.POSTGRESQL))
    monkeypatch.setattr(claims_alerts_scheduler, "managed_media_database", _db)
    # _send, blocked {1}, _evaluator and called as above
    assert (processed, called, sent) == (1, ["2"], ["2"])
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/Collections/test_websub.py tldw_Server_API/tests/Claims/test_claims_alerts_scheduler.py`: the push answers 200, renewal returns 1, the claims loops process both users. The bad-signature test passes (guard).
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: ADR 104, the producers left alone.** In "Background work (PR 4a)", after "Webhook retries", add:
  - "**WebSub, claims alerts (TASK-15852).** A WebSub hub's push for a blocked owner is answered 503 with `Retry-After: 3600` once its callback token and signature are checked, so the hub can deliver it again and an anonymous caller learns nothing; nothing is stored. Claims-alert evaluation and its email digest skip a blocked owner (`run_claims_alerts_once`, one read of the blocked set per run, on both backends); claims made during the lock that are older than the evaluation window (`CLAIMS_ALERTS_WINDOW_SEC`, an hour by default) when the account is unlocked are never evaluated. WebSub renewal (`renew_expiring_subscriptions`) renews nothing for a blocked owner; the first renewal loop after the unlock renews those subscriptions, also once they expired, by sending the subscribe request again."
  - "**Not paused, and why.** The embeddings stream workers, evaluation runs, research runs, sandbox runs and persona tasks. Each starts only from a signed-in request or a Jobs worker, and both are refused or paused for a blocked owner, so only work already under way when the account is locked continues, as a job that is already running does. The embeddings stream also has no delayed redelivery: a worker that skipped a message would acknowledge it and lose the owner's work."
  - Known limits, replacing the line that starts "Not paused (TASK-15852)": "Work already under way when the account is locked continues: the embeddings stream workers (a separate process, `python -m tldw_Server_API.app.core.Embeddings.services.redis_worker`), evaluation runs, research runs, sandbox runs and persona tasks. A WebSub hub that stops retrying a 503 drops the pushes it made while the account was blocked; a deactivated owner's hub gets 503 for as long as the account stays deactivated."
  - Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff.
- [ ] **Step 5: Run, expect PASS.** The command of Step 2; `run_py t3lint tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py tldw_Server_API/tests/lint/test_layering_contract.py tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`; ruff.
- [ ] **Step 6: Commit** `feat(watchlists): WebSub pushes and renewals and claims-alert emails wait for a blocked owner; ADR 104 says why the rest is left (TASK-15852)`.

### Task 4: The skip records an owner can see (TASK-15852 criteria 3 and 5)

Model: standard (sonnet).

**Files:**
- Modify: `tldw_Server_API/app/core/Watchlists/briefing_delivery.py` (`record_audio_workflow_skipped`, new `_mirror_audio_skip`; import `mirror_audio_projection` and `_PROJECTION_NONCRITICAL_EXCEPTIONS` beside `build_audio_projection`), `tldw_Server_API/app/services/scheduled_task_automation_scheduler.py` (`_fire`: the blocked check moves after the early-slot check; new `_AutomationScheduler._record_owner_blocked_skip`)
- Test: `tldw_Server_API/tests/Workflows/test_scheduled_workflow_execution.py`, `tldw_Server_API/tests/Watchlists/test_audio_output_delivery.py`, `tldw_Server_API/tests/Notifications/test_automation_definition_feed.py`

**Interfaces:**
- Consumes: `OWNER_BLOCKED_REASON` (`"owner_blocked"`).
- Produces: `def _mirror_audio_skip(watchlists_db: Any, *, user_id: int, run_id: int, reason: str) -> None`, called by `record_audio_workflow_skipped` only when `_persist_audio_terminal_failure` returned True (the attempt was still `intent`, `queued` or `sending`), with `run_id = int(metadata["watchlist_run_id"])`. It reads the run, builds `projection = {**audio, "run_id": run_id, "status": "failed", "fallback_reason": reason, "audio_request_id": stats.get("audio_request_id") or audio.get("audio_request_id")}` (`audio` is the run's `stats["audio"]` dict or `{}`), and calls `mirror_audio_projection(watchlists_db, CollectionsDatabase.for_user(user_id), run, projection, user_id=user_id)` (`core/Watchlists/audio_artifact_projection.py`), which merges into the run's stats, writes them only when they changed, and updates the canonical output's metadata. `_PROJECTION_NONCRITICAL_EXCEPTIONS` and `sqlite3.Error` raised while reading the run or opening the Collections database are logged as a warning (`"Watchlists audio: could not show the skip of run {} ({})"`, the run id and the exception type) and swallowed, so the Scheduler task still completes as skipped and the dependent delivery task runs (`core/Scheduler/handlers/workflows.py` catches only `BriefingArtifactsNotReadyError` and `KeyError`). `get_run_audio` answers this projection through its mirrored path (a skip creates no Workflow run) and through `_audio_no_task_projection_from_stats` when the run has no task id.
- Produces: `def _record_owner_blocked_skip(self, db: ScheduledTasksDatabase, definition: DefinitionRow, user_id: int, scheduled_for: str) -> None`. In `_fire`, the blocked check moves from right after `_agent_execution_ready` to right after the early-slot check, so an unusable schedule, an unparsable slot or an implausible future slot records nothing; its branch calls this with the normalized slot, then returns. It reads `runs, _ = db.list_runs(user_id, definition_id=definition.id, limit=1)` (newest first); when `runs` and `runs[0].status == "skipped"` and `(runs[0].failure_reason or {}).get("message") == OWNER_BLOCKED_REASON` it writes nothing; otherwise `db.create_run(owner_id=user_id, definition_id=definition.id, definition_version=definition.version, trigger_reason="scheduled", status="skipped", outcome="none", scope_snapshot={}, finding_policy_snapshot={}, rag_request_snapshot={}, run_summary={"scheduled_for": scheduled_for}, failure_reason={"message": OWNER_BLOCKED_REASON}, ended_at=<now, aware ISO>)`. `schedule_slot` stays None, so the Jobs consumer's per-slot dedupe never meets the row. Errors in `_NONCRITICAL_EXCEPTIONS` are logged as a warning; the fire is still skipped. `skipped` is a valid `ScheduledTaskRunStatus`, so `GET /definitions/{id}/runs` returns it (`ScheduledTaskRecurringQuestionService.list_runs` checks the definition first, then lists). A one-shot automation is still not re-armed; the row is its trace.

- [ ] **Step 1: Write the failing tests.**
  - `test_scheduled_workflow_execution.py`: rename `test_skipped_audio_briefing_workflow_closes_its_attempt` to `test_skipped_audio_briefing_closes_its_attempt_and_shows_on_the_run`; after its asserts add `stats = json.loads(db.get_run(int(run.id)).stats_json)` and `assert (stats["audio"]["status"], stats["audio"]["fallback_reason"], stats["audio_briefing_status"]) == ("failed", "owner_blocked", "failed")`. New, same setup: `test_a_skip_never_overwrites_a_finished_audio_projection` (move the attempt to `successful` with `db.transition_briefing_attempt(attempt_id, expected_states={"queued"}, state="successful")` and set `db.update_run(int(run.id), stats_json=json.dumps({"audio": {"status": "completed", "download_url": "/audio/1"}}))` first; after the skip `stats["audio"]` is unchanged); `test_a_skip_whose_projection_cannot_be_written_still_skips` (`monkeypatch.setattr(CollectionsDatabase, "for_user", <raises sqlite3.OperationalError>)`; the handler returns `{"status": "skipped", "reason": "owner_blocked"}` and the attempt is `failed`).
  - `test_audio_output_delivery.py`: parametrize the existing `TestGetRunAudioEndpoint.test_missing_workflows_db_returns_queued_scheduler_task` (no new patch site) as `@pytest.mark.parametrize(("stats", "task_status", "expected"), [...], ids=["queued-task", "skipped-owner-blocked"])`: the current case (`{"audio_briefing_task_id": "task_queued"}`, `"queued"`, `{"status": "queued", "queue_name": "workflows"}`) and `({"audio_briefing_task_id": "task_skipped", "audio_request_id": "wla_skip", "audio": {"status": "failed", "fallback_reason": "owner_blocked", "audio_request_id": "wla_skip"}}, "completed", {"status": "failed", "fallback_reason": "owner_blocked"})`; assert `{k: result[k] for k in expected} == expected` plus the existing `audio_uri` and `download_url` None asserts. Guard: it pins the keys the skip writes to the endpoint.
  - `test_automation_definition_feed.py` (users 994 to 996; past minute slots `slot(n) = _normalize_slot_to_utc_iso(now.replace(second=0, microsecond=0) - timedelta(minutes=n))`):

```python
async def test_consecutive_skips_of_a_blocked_owner_leave_one_skipped_run(automation_scheduler_env, monkeypatch):
    definition = _create_definition(994, schedule={"kind": "cron", "cron": "* * * * *"})
    scheduler = _bare_scheduler(994)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({994}))
    for n in (2, 1):
        await scheduler._run_definition_schedule(definition.id, 994, slot(n))
    db = ScheduledTasksDatabase.for_user(user_id=994)
    runs, total = db.list_runs(994, definition_id=definition.id)
    assert total == 1 and (runs[0].status, runs[0].failure_reason, runs[0].trigger_reason) == (
        "skipped", {"message": "owner_blocked"}, "scheduled")
    listed = ScheduledTaskRecurringQuestionService(repository=db, job_manager=scheduler._jobs).list_runs(
        owner_id=994, definition_id=definition.id)
    assert [item.status for item in listed.items] == ["skipped"]
    assert scheduler._jobs.list_jobs(domain=AUTOMATION_DOMAIN) == []

async def test_a_one_time_automation_due_while_blocked_leaves_a_skipped_run(automation_scheduler_env, monkeypatch):
    # user 995, {"kind": "one_time", "run_at": "2026-08-21T09:00:00+00:00"}, fired at that slot
    assert total == 1 and runs[0].status == "skipped"

async def test_a_skip_after_a_real_run_records_a_new_skipped_run(automation_scheduler_env, monkeypatch):
    # user 996: one blocked fire; db.create_run(... status="completed", outcome="none" ...) as a real run;
    # a second blocked fire
    assert [r.status for r in runs] == ["skipped", "completed", "skipped"]

async def test_a_future_slot_of_a_blocked_owner_records_nothing(automation_scheduler_env, monkeypatch):
    # user 997, blocked; a slot two hours ahead (the early-slot check of test_future_slot_skips_early_fire)
    assert db.list_runs(997, definition_id=definition.id)[1] == 0
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/Workflows/test_scheduled_workflow_execution.py tldw_Server_API/tests/Watchlists/test_audio_output_delivery.py tldw_Server_API/tests/Notifications/test_automation_definition_feed.py`: no `audio` in the stats; no run rows. Guards pass: the parametrized endpoint case, the finished-projection test, the write-failure test and the future-slot test.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2 plus `tldw_Server_API/tests/Watchlists/test_audio_artifact_projection.py tldw_Server_API/tests/Watchlists/test_watchlists_scheduler_handler.py`; `run_py t4lint tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py tldw_Server_API/tests/lint/test_function_size_ratchet.py --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`; ruff; triage.
- [ ] **Step 5: Commit** `feat(scheduler): a blocked owner's skipped audio briefing shows as failed and a skipped automation leaves a run (TASK-15852)`.

### Task 5: MFA on enrolment, on emailed links and on the take-back (TASK-15680, server)

Model: most capable (opus). Starts after the owner has answered the open question or the coordinator confirms the recommendation.

**Pre-flight.** Re-read `_take_address_back`, `_clear_once` and `clear_lock` in `core/AuthNZ/account_lock.py` after TASK-15683 has merged; the MFA clear goes before the address restore wherever that step now is. Then run the PostgreSQL files of Step 4 once on the base (`t5base`) and record which tests fail and why: the stale MFA singleton and the leaky stub of review B2 should show there.

**Files:**
- Modify: `tldw_Server_API/app/api/v1/endpoints/auth.py` (`MFAVerifyRequest`, `verify_mfa_setup`, `mfa_login`, `verify_magic_link`, two new helpers; imports `SecretStr`, `take_back_address`, `import tldw_Server_API.app.core.AuthNZ.password_service as _password_service`), `tldw_Server_API/app/api/v1/schemas/auth_schemas.py` (`MagicLinkVerifyRequest`), `tldw_Server_API/app/core/AuthNZ/password_service.py`, `tldw_Server_API/app/core/AuthNZ/mfa_service.py` (`enable_mfa`), `tldw_Server_API/app/core/AuthNZ/repos/mfa_repo.py` (`set_mfa_config`), `tldw_Server_API/app/services/auth_service.py`, `tldw_Server_API/app/core/AuthNZ/account_lock.py` (`_take_address_back`), `tldw_Server_API/app/core/AuthNZ/email_service.py` (the `account_locked` template), `apps/packages/api-types/openapi.fingerprint.json`
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/_account_lock_fixtures.py` (helper), `test_mfa_login_sqlite.py`, `test_magic_link_redemption.py`, `test_account_unlock_sqlite.py`, `test_account_lock_schema_sqlite.py`; `tests/AuthNZ/integration/test_account_lock_postgres.py` (imports and one race test); `tests/AuthNZ/unit/test_auth_endpoints_extended.py`; `tests/AuthNZ/integration/test_auth_integration_flow_extended.py`; `tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py`; `tests/AuthNZ/unit/test_email_service.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces (Task 7 relies on the codes):
  - `MFAVerifyRequest.current_password: SecretStr | None = Field(default=None, description="The account's current password; required to turn MFA on")`.
  - `MagicLinkVerifyRequest.mfa_token: Optional[str] = Field(default=None, max_length=64, description="An authenticator (TOTP) code or a backup code; required when the account has MFA on")`.
  - `async def current_password_refusal(db_conn: Any, user_id: int, current_password: str | None, *, is_postgres: bool) -> str | None` in `password_service.py`: on the caller's connection, `fetch_password_hash(db_conn, user_id, is_postgres=is_postgres)`; `"current_password_required"` for a missing or blank password, `"current_password_invalid"` for a missing hash or `verify_password(current_password, hash)[0]` false (the function returns `(valid, needs_rehash)`), None when it matches. The same shape as `authorize_own_email_change`.
  - `AuthnzMfaRepo.set_mfa_config(*, user_id, encrypted_secret, backup_codes_json, updated_at, conn: Any | None = None)`: with `conn`, the same versioned update runs on that connection and no transaction is opened; without it, unchanged. `MFAService.enable_mfa(self, user_id, secret, backup_codes, *, conn: Any | None = None) -> bool`: with `conn`, it writes through `AuthnzMfaRepo(await get_db_pool()).set_mfa_config(..., conn=conn)` (a repository on the current pool, so its backend matches `conn` even when the service singleton holds an older pool).
  - `verify_mfa_setup`, after the `authnz.mfa.verify` reservation (its 429) and before anything else: `pool = await get_db_pool()`, `is_pg = await is_postgres_backend()`, then on `async with pool.transaction() as conn:`, in order: `assert_identity_write_allowed(conn, user_id, is_postgres=is_pg)` (a locked account raises the 423 `AccountSecurityLockedError`; on PostgreSQL the row stays locked until commit, on SQLite the transaction holds the write lock); `code = await _password_service.current_password_refusal(conn, user_id, <password or None>, is_postgres=is_pg)`, a code raising `HTTPException(403, detail={"code": code, "message": <text>})` with `current_password_required` "Enter your current password to turn on two-factor authentication." and `current_password_invalid` "Current password is incorrect. If you sign in with SSO or an email link, use Forgot password to set one first." (the email change's text); then `verify_totp` (400 as today); then `enable_mfa(..., conn=conn)` (500 as today on False). Mail and the ephemeral-value delete stay after the transaction. A take-back that starts meanwhile waits for this commit and then clears what it wrote; one that committed first is seen as the lock or as the new password hash.
  - `async def _mfa_code_valid(mfa_service: Any, user_id: int, code: str) -> bool` in `auth.py`: a TOTP code (`get_user_totp_secret`, `verify_totp`) or else an unused backup code (`verify_backup_code`, which spends it). `mfa_login` calls it in place of its own two checks; its order and answers stay.
  - `async def magic_link_spent(db: Any, *, jti: str) -> bool` in `services/auth_service.py`, next to `consume_magic_link`: `_fetchrow(db, "SELECT 1 FROM token_blacklist WHERE jti = $1", jti) is not None`.
  - `async def _magic_link_mfa_step(request: Request, db: Any, *, user: Mapping[str, Any], jti: str, mfa_token: str | None) -> None` in `auth.py`, called in `verify_magic_link` after the redemption claims (`jti`, `exp`) are validated and before `consume_magic_link`, only when `user` is set and `take_back_address(user, payload) is None`. It builds its service on the current pool, `import_module("tldw_Server_API.app.core.AuthNZ.mfa_service").MFAService(db_pool=await get_db_pool())` (no I/O in `__init__`), never the process singleton. In order: `get_user_mfa_status(user_id, strict=True)`; MFA off returns; a spent link (`magic_link_spent`) 400 `"Invalid magic link token"`; no code (after `.strip()`) 401 `{"code": "mfa_required", "message": "Enter the code from your authenticator app or a backup code."}`; the `authnz.mfa.login` reservation for `user:<id>`, refused with 429 `"Too many MFA attempts. Please try again later."` and `Retry-After` (as `mfa_login`); `_mfa_code_valid` false 401 `{"code": "mfa_invalid", "message": "Invalid MFA token"}`. Any exception from the status read or from `_mfa_code_valid` (the secret read and its decryption, the backup-code read) answers 503 `"Magic link sign-in is temporarily unavailable"` (the route's existing text), through one `except Exception:  # noqa: BLE001 - a failed MFA read must never grant credentials`. Every refusal leaves the link unspent; a backup code accepted here is spent even if the claim then loses to a concurrent redemption.
  - `_take_address_back`: after the SSO links are deleted and before `_restore_address`, `await AuthnzMfaRepo(users.db_pool).clear_mfa_config(user_id=user_id, updated_at=datetime.now(timezone.utc))`. An error propagates with the account locked and `previous_email` kept, as an SSO-link error does. A plain unlock does not touch MFA.
  - The `account_locked` mail, html and text: after the token box, "If the account uses two-factor authentication, open the link instead: the token field cannot ask for the code."; the take-back note becomes "Using this link makes this address the account's email again, removes the current password and turns off two-factor authentication."
  - Test helper in `_account_lock_fixtures.py`: `async def enable_mfa_for(user_id: int, monkeypatch) -> str` (the TOTP secret), as `test_mfa_login_sqlite.py::_mfa_user` does: `monkeypatch.setattr(mfa_module, "_mfa_service", None)`, `monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")`, `get_mfa_service()`, `initialize()`, `enable_mfa(user_id, secret, ["backup-code-1"])`.

- [ ] **Step 1: Write the failing tests.**
  - `test_mfa_login_sqlite.py`: `_mfa_user` gains `enabled: bool = True`. Four tests on a user with MFA off, signed in with the password, `POST /api/v1/auth/mfa/setup`, then `POST /api/v1/auth/mfa/verify` with `{"token": pyotp.TOTP(secret).now(), ...}`: `test_turning_mfa_on_without_the_password_is_refused` (403, `detail["code"] == "current_password_required"`, MFA still off); `test_turning_mfa_on_with_a_wrong_password_is_refused` (403 `current_password_invalid`, still off); `test_turning_mfa_on_with_the_password_works` (200, on); `test_turning_mfa_on_succeeds_when_the_mail_fails` (replaces the unit test of that name below: `monkeypatch.setattr(email_service_module, "get_email_service", lambda: <a service whose send_mfa_enabled_email raises RuntimeError>)`; 200 and on).
  - `test_magic_link_redemption.py`: `sign_in` gains `new_link()` and `submit(headers=None, token=None, mfa_token=None)`; `_spent(sign_in, token)` reads `token_blacklist` for the token's `jti` (`jose.jwt.get_unverified_claims`).

```python
async def test_link_to_an_mfa_account_asks_for_the_code_and_stays_unspent(sign_in, monkeypatch):
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)
    refused = await sign_in.submit()
    assert refused.status_code == 401 and refused.json()["detail"]["code"] == "mfa_required"
    assert not await _spent(sign_in, sign_in.token)
    assert (await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())).status_code == 200

async def test_wrong_code_is_refused_unspent_and_a_backup_code_works_once(sign_in, monkeypatch):
    await enable_mfa_for(sign_in.user_id, monkeypatch)
    wrong = await sign_in.submit(mfa_token="000000")
    assert wrong.status_code == 401 and wrong.json()["detail"]["code"] == "mfa_invalid"
    assert not await _spent(sign_in, sign_in.token)
    assert (await sign_in.submit(mfa_token="backup-code-1")).status_code == 200
    again = await sign_in.submit(token=sign_in.new_link(), mfa_token="backup-code-1")
    assert again.status_code == 401 and again.json()["detail"]["code"] == "mfa_invalid"

async def test_spent_link_of_an_mfa_account_is_refused_before_the_code_step(sign_in, monkeypatch):  # guard
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)
    assert (await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())).status_code == 200
    reused = await sign_in.submit()
    assert reused.status_code == 400 and reused.json() == {"detail": "Invalid magic link token"}

async def test_a_failed_mfa_lookup_on_a_link_fails_closed(sign_in, monkeypatch):
    async def _down(self, user_id, *, strict=False):
        raise DatabaseError("Failed to get MFA status")
    monkeypatch.setattr(mfa_module.MFAService, "get_user_mfa_status", _down)
    refused = await sign_in.submit()
    assert refused.status_code == 503 and not await _spent(sign_in, sign_in.token)
```

  - `test_account_unlock_sqlite.py` (MFA enabled after `_lock(ctx)`, which signs in with the password): `test_plain_unlock_of_an_mfa_account_needs_the_code` (`_redeem` without code: 401 `mfa_required`, `security_locked_at` set, `_blacklisted(jti)` False; with `pyotp.TOTP(secret).now()`: 200, unlocked); `test_take_back_of_an_mfa_account_needs_no_code_and_turns_mfa_off` (`_set_email(alice, INTRUDER, previous=OWNER)`, `_lock`, enable MFA, `_redeem(ctx, lockable, OWNER)` with no code: 200, MFA off).
  - `test_account_lock_schema_sqlite.py` (`lock_db`; add the four names to the PostgreSQL import list): `test_take_back_clears_mfa` (`AuthnzMfaRepo(lock_db.pool).set_mfa_config(user_id=..., encrypted_secret="synthetic", backup_codes_json="[]", updated_at=now)`, `_move_email(lock_db, NEW)`, `set_lock`, `clear_lock(uid, take_back=OLD)`; `get_mfa_status_row(uid)["two_factor_enabled"]` falsy); `test_plain_unlock_keeps_mfa` (guard); `test_take_back_fails_closed_when_mfa_cannot_be_cleared` (`monkeypatch.setattr(AuthnzMfaRepo, "clear_mfa_config", <raises RuntimeError>)`; `pytest.raises(RuntimeError)`; still locked, `(email, previous_email) == (NEW, OLD)`); `test_mfa_enrolment_after_a_committed_take_back_is_refused_on_the_new_hash` (`_move_email(lock_db, NEW)`, `set_lock`, `clear_lock(uid, take_back=OLD)`, then on `lock_db.pool.transaction()`: `assert_identity_write_allowed(conn, uid, is_postgres=lock_db.backend == "postgres")` and `current_password_refusal(conn, uid, OWNER_PASSWORD, is_postgres=...) == "current_password_invalid"`).
  - `test_account_lock_postgres.py`: `test_take_back_waits_for_an_in_flight_mfa_enrolment_and_then_clears_it_pg`, modeled on `test_take_back_waits_for_an_in_flight_identity_write_and_then_overrides_it_pg` (run with `client.portal.call`): `_move_email(db, NEW)`; inside `db.pool.transaction() as request`: `assert_identity_write_allowed(request, uid, is_postgres=True)`, start `clear_lock(uid, take_back=OLD)` as a task, sleep 0.5 s, `waited = not take_back.done()`, `AuthnzMfaRepo(db.pool).set_mfa_config(user_id=uid, encrypted_secret="intruder", backup_codes_json="[]", updated_at=now, conn=request)`; after commit, await the take-back. Assert `waited` and that `two_factor_enabled` is falsy.
  - `test_email_service.py`: `test_account_locked_template_tells_two_factor_accounts_to_use_the_link` (html and text contain the new sentence; with `restores_address: True` they contain "turns off two-factor authentication").
  - Existing tests that change: `test_auth_endpoints_extended.py::test_verify_mfa_setup_succeeds_when_email_send_fails` moves to `test_mfa_login_sqlite.py` as above (the endpoint now needs a database; the move adds no endpoint patch site and removes two); `test_verify_mfa_setup_rate_limited_returns_429` keeps no password and still expects 429 (guard: the reservation comes first). `test_auth_integration_flow_extended.py::test_mfa_setup_verify_disable_integration`: the verify body adds `"current_password": test_user["password"]`, and its `_StubMFA.enable_mfa` accepts `conn=None`. `test_auth_enhanced_mfa.py::test_mfa_setup_and_verify_roundtrip_pg`: the stub `mfa_service` and `email_service` modules go in with `monkeypatch.setitem(sys.modules, ...)` (TASK-15687 criterion 1), the test creates user 1 with a known password on the test's pool (`create_authnz_test_user`) and passes `current_password`, and `_StubMFA.enable_mfa` accepts `conn=None`.
- [ ] **Step 2: Run, expect FAIL.** `run_py t5 tldw_Server_API/tests/AuthNZ_SQLite/test_mfa_login_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_magic_link_redemption.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_auth_endpoints_extended.py tldw_Server_API/tests/AuthNZ/unit/test_email_service.py`: MFA turns on with no password; links sign in with no code; the take-back leaves MFA on; `current_password_refusal` and `conn=` do not exist. Guards pass.
- [ ] **Step 3: Implement** as in Interfaces. Regenerate the fingerprint: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --fingerprint apps/packages/api-types/openapi.fingerprint.json`; then the `--check` of Global Constraints passes and `paths.d.ts` is unchanged.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2; `TLDW_TEST_POSTGRES_REQUIRED=1 run_py t5pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_magic_link_flow_integration.py tldw_Server_API/tests/AuthNZ/integration/test_auth_integration_flow_extended.py tldw_Server_API/tests/AuthNZ/integration/test_mfa_service.py tldw_Server_API/tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py` (in this order, one process: the password sign-ins of the first two files initialize the MFA singleton before `test_magic_link_verify_creates_user_and_org[existing_user=True]` redeems a link); `run_py t5b tldw_Server_API/tests/AuthNZ_Unit tldw_Server_API/tests/Admin/test_admin_sessions_mfa_endpoint.py`; `run_py t5lint tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py tldw_Server_API/tests/lint/test_no_raw_sql_in_endpoints.py tldw_Server_API/tests/lint/test_function_size_ratchet.py tldw_Server_API/tests/lint/test_layering_contract.py --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`; ruff; triage. All pass; no PostgreSQL skip; every failure of `t5base` is gone or explained.
- [ ] **Step 5: Commit** `feat(authnz): turning MFA on needs the password on a guarded transaction, emailed links need the code, and a take-back turns MFA off (TASK-15680)`.

### Task 6: The console reset can turn MFA off (TASK-15680)

Model: standard (sonnet).

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/reset_admin_password.py` (module docstring, `reset_user_password`, `main`)
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py`

**Interfaces:**
- Consumes: `AuthnzMfaRepo.clear_mfa_config(*, user_id, updated_at)`, `write_account_audit(event_type, *, user_id, metadata)`.
- Produces: `async def reset_user_password(username: str, new_password: str, *, disable_mfa: bool = False) -> bool`; `main()` adds `parser.add_argument("--disable-mfa", action="store_true", help="Also turn off two-factor authentication (a lost authenticator).")` and passes it through. With the flag, after the lock is cleared: `AuthnzMfaRepo(await get_db_pool()).clear_mfa_config(user_id=user_id, updated_at=datetime.now(timezone.utc))`, then `write_account_audit(AuditEventType.CONFIG_CHANGED, user_id=user_id, metadata={"via": "cli", "action": "mfa_disabled"})`, then print "[reset-password] Two-factor authentication was turned off." When that clear fails after the password changed, print "[reset-password] The password of user '<username>' was changed, but two-factor authentication could not be turned off. Check server logs for details." and return False; the lock-failure message stays for a lock failure. Without the flag, the tool behaves as today. The module docstring keeps its usage line (`tests/AuthNZ/unit/test_admin_cli_module_docstrings.py` pins it) and adds a second line: "Add --disable-mfa to also turn off two-factor authentication."

- [ ] **Step 1: Write the failing tests.** `@pytest.mark.real_audit async def test_reset_admin_password_cli_can_turn_mfa_off(real_audit_service, admin_client, capsys)`: bob gets MFA (`AuthnzMfaRepo(await get_db_pool()).set_mfa_config(...)`); `reset_user_password("bob", "Tr1cky-Harbor-Quartz!", disable_mfa=True)` is True; `two_factor_enabled` falsy; one `CONFIG_CHANGED` event with metadata `{"via": "cli", "action": "mfa_disabled"}`; the printed line. `test_reset_admin_password_cli_keeps_mfa_without_the_flag` (guard: MFA stays on).
- [ ] **Step 2: Run, expect FAIL.** `run_py t6 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_admin_cli_module_docstrings.py` (unknown keyword `disable_mfa`).
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2; ruff.
- [ ] **Step 5: Commit** `feat(authnz): the console reset can turn MFA off for a lost authenticator (TASK-15680)`.

### Task 7: The WebUI asks for the code (TASK-15680, clients)

Model: standard (sonnet).

**Pre-flight.** Re-read `activeSessions.takenBackBody` after TASK-15683 has merged; replace only its authenticator sentence.

**Files:**
- Modify: `apps/packages/ui/src/services/tldw/TldwAuth.ts` (`verifyMagicLink`), `apps/tldw-frontend/routes/auth-magic-link.tsx`, `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx` and `apps/packages/ui/src/assets/locale/en/settings.json` (`activeSessions.takenBackBody`)
- Test: `apps/packages/ui/src/services/tldw/__tests__/TldwAuth.session-identity.test.ts`, `apps/tldw-frontend/__tests__/pages/auth-magic-link.test.tsx`, `apps/packages/ui/src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`

**Interfaces:**
- Consumes: the 401 codes `mfa_required` and `mfa_invalid` and the 429 of the code step (Task 5); `errorCode` from `@/services/tldw/session-identity` (reads `details.detail.code`). A 401 from this `noAuth` request starts no token refresh (`request-core.ts` refreshes only when `!shouldSkipAuth`).
- Produces: `verifyMagicLink(token: string, expected?: AuthConnectionAttempt, mfaToken?: string): Promise<TokenResponse>`; the body is `{ token, mfa_token: mfaToken }` for a non-empty `mfaToken`, else `{ token }`. Other callers (`Settings/tldw.tsx`, `Onboarding/validation.ts`) are unchanged (TASK-15900).
- The page: after a 401 with code `mfa_required` it shows, in place of the refusal, the line "This account uses two-factor authentication. Enter the code from your authenticator app, or one of your backup codes, then press Sign in." and a field labelled "Authenticator code or backup code" (`autoComplete="one-time-code"`, focused when it appears); the Sign in button stays. Sign in with the field empty shows "Enter the code from your authenticator app, or a backup code." and sends nothing; otherwise it redeems again with `verifyMagicLink(token, await linkConnection(), code.replace(/\s+/g, ""))`. `mfa_invalid` shows "That code did not work. Enter a new code from your authenticator app, or a backup code." and keeps the field; 429 shows "Too many codes were tried. Wait a minute, then press Sign in again." with the button kept. Every other answer keeps today's refusal copy. The take-back line becomes "This link makes ${email} the account's email address again, replaces the password with one nobody knows, removes two-factor authentication, unlocks the account and signs you in. If this is not your address, close this page."
- `activeSessions.takenBackBody` (locale and fallback): its last sentence, "If you use an authenticator app, nothing changes for you; if a sign-in ever asks for an authenticator code you never set up, someone may have added one before the lock, and an administrator can remove it.", becomes "Two-factor authentication was removed from this account, because it may not have been yours." Nothing about setting it up again (no UI can).

- [ ] **Step 1: Write the failing tests.** `TldwAuth.session-identity.test.ts`: `it("sends the code with the link only when one is given")` (`auth.verifyMagicLink("t", undefined, "123456")`: body `{ token: "t", mfa_token: "123456" }`; `auth.verifyMagicLink("t")`: `{ token: "t" }`). `auth-magic-link.test.tsx` (`refusal(status, detail)` exists): `it("asks for the code after mfa_required and redeems again with it")` (first call rejects `refusal(401, { code: "mfa_required", message: "m" })`; the field has focus; "123456" then Sign in; last call `(TOKEN, undefined, "123456")`; `routerMock.replace` last called with "/"); `it("strips spaces from the code before sending it")` (" 123 456 " sends "123456"); `it("keeps the field and says so when the code is wrong")`; `it("sends nothing for an empty code")`; `it("says to wait after too many codes")`; `it("still says the account cannot sign in for another 401")` (guard: `refusal(401, "Invalid or inactive user")`); the take-back case of `says what an unlock or take-back link will do` also expects `/removes two-factor authentication/`. `ActiveSessionsSettings.test.tsx`: rename `shows the take-back notice with the authenticator sentence` to `shows the take-back notice saying two-factor authentication was removed` (`/Two-factor authentication was removed from this account/` shown, `/an authenticator code you never set up/` not).
- [ ] **Step 2: Run, expect FAIL.** `ui_test src/services/tldw/__tests__/TldwAuth.session-identity.test.ts src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`; `web_test __tests__/pages/auth-magic-link.test.tsx`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The commands of Step 2 plus `ui_test src/services/tldw/__tests__/TldwAuth.target.test.ts src/services/__tests__/tldw-auth.splash-event.test.ts src/i18n/__tests__` and `web_test __tests__/pages/auth-links-never-connected.test.tsx`; the frontend gates (no addition to their base).
- [ ] **Step 5: Commit** `feat(webui): the link page asks for the MFA code, and the take-back notice says two-factor authentication was removed (TASK-15680)`.

### Task 8: Records, Backlog, full verification and the pull request

Model: standard (sonnet), run by the coordinator.

**Files:** `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `CHANGELOG.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `Docs/User_Guides/WebUI/Start_Account_Settings.md`, `Docs/Published/...`, `backlog/tasks/`.

- [ ] **Step 1: Backlog.**
  - `task create "The WebUI password sign-in and link-token field have no MFA step" --id TASK-15900 -l authnz,webui -d "TldwAuth.login hands a 202 MFA challenge to publishLogin as a sign-in with no token, so an account with MFA on cannot sign in with a password in the WebUI (routes/login.tsx, Settings/tldw.tsx, Onboarding/validation.ts). The Settings Magic link token field and onboarding call verifyMagicLink without a code, and the lock mail's token box leads there. Password sign-in treats a failed MFA status lookup as MFA off (auth.py login), while emailed links answer 503. Found while building TASK-15680." --ac "Password sign-in in the WebUI asks for the code after a 202 challenge and completes it through /auth/mfa/login" --ac "The Settings Magic link token field asks for the code after 401 mfa_required" --ac "Password sign-in treats a failed MFA status lookup as emailed links do (503), not as MFA off"`
  - `task create "SSO sign-in has no MFA step" --id TASK-15901 -l authnz,security -d "The SSO callback issues tokens with no MFA step for an account with MFA on, while password and emailed-link sign-in ask for the code (TASK-15680)." --ac "An SSO sign-in to an account with MFA on asks for the code before tokens are issued, or ADR 104 records why it does not"`
  - Amend with `--remove-ac` and `--ac` (the list renumbers; check the result): TASK-15853 #1 becomes "CreateJobCommand stores the owner as text, so every create and admit path, every producer included, passes text to the SQL"; TASK-15680 #2 becomes "Magic-link sign-in and a plain unlock require the MFA code when the account has MFA on; a take-back link turns MFA off instead (owner question 1)".
  - TASK-15687: `task edit TASK-15687 --check-ac 1 --append-notes "Criterion 1 fixed by the burn-down server PR (monkeypatch.setitem for both stub modules in tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py)."`
- [ ] **Step 2: ADR 104.**
  - Header: "Related task" adds TASK-15853, TASK-15900, TASK-15901; "Decision owner" adds the owner's answer to the take-back question with its date, or "the take-back and MFA built on the coordinator's recommendation; not answered", and "a lost authenticator: coordinator ruling, 2026-11-29".
  - Decision: add "An account with MFA on gives its code or a backup code to sign in or unlock by emailed link; a take-back link turns MFA off instead." The "This record covers" sentence adds "and the burn-down server PR (MFA on emailed links, the rest of the background pause)".
  - "The rule and where it is called", identity-write guard bullet: the list of writes adds "turning MFA on (`/auth/mfa/verify`)".
  - "The take-back": what it does adds "turns MFA off"; the paragraph after it becomes "After a take-back the password is void and MFA is off. The owner signs in by emailed link and sets a new password through forgot-password (the reset link goes to the restored address)."
  - "No MFA step on unlock (owner decision, Q6)" becomes "MFA on emailed links (TASK-15680)": enrolment needs the password at `/auth/mfa/verify` (403 `current_password_required` or `current_password_invalid`), after the `authnz.mfa.verify` reservation, on one transaction with the row guard and the MFA write; setup unchanged; an account whose password nobody knows sets one through forgot-password first. `magic-link/verify` takes `mfa_token`: the step runs before the link is spent, for a link not yet spent, when MFA is on and the link is not a take-back; 401 `mfa_required` or `mfa_invalid` with the link unspent; a TOTP or backup code through the check `/mfa/login` uses, behind `authnz.mfa.login` (10 per minute per user, shared with `/mfa/login`); 503 when MFA cannot be read. The take-back turns MFA off before it restores the address and fails with the account locked when it cannot; a plain unlock keeps MFA. A lost authenticator: a backup code, an administrator (`POST /admin/users/{user_id}/security-unlock`, then `POST /admin/users/{user_id}/mfa/disable`), or the console reset with `--disable-mfa`. Why: the old Q6 reasoning, now answered by the password rule.
  - Background work (PR 4a): the event-loop rule's off-loop sentences become "Off the loop, a due read is started in the same daemon thread, or the running one is found, and the call waits for what is left of its 5 seconds and answers from what it left; when the wait ends with the snapshot still stale and no read running, it starts one more read once. A read running for 5 seconds or longer counts as hung: nobody waits for it, and it is replaced only 30 seconds (`BLOCKED_OWNER_CACHE_SECONDS`) after it started."; scheduled fires add "a skipped automation records one `skipped` run (`failure_reason` `{"message": "owner_blocked"}`) for each stretch of skips of a definition, after the slot checks"; the audio-briefing bullet adds "and, when its attempt was still open, the run's audio projection is set to `failed` with `fallback_reason` `owner_blocked`, which `GET /api/v1/watchlists/runs/{run_id}/audio` answers; a finished projection is left alone".
  - Alternatives: the row "MFA step on unlock" becomes three rows: "Take-back requires the MFA code | The authenticator may be the intruder's; requiring it would make the lock irreversible." "Take-back turns off only an authenticator set up in the 7-day window | Needs an enrolment-time column and a migration on both backends, and older enrolments have no date." "An unlock link that skips the MFA step when the authenticator is lost | Whoever holds the mailbox would pass the second factor."
  - Known limits: replace the off-loop line ("Off the event loop a due read runs on the calling thread ...") with "A caller off the event loop waits at most 5 seconds in all for a due read; while a read hangs, callers answer from the last snapshot and a new read starts only 30 seconds after the hung one."; delete the run-audio line and the MFA line ("An intruder can enrol MFA before the lock ..."); add "A plain unlock of an account with MFA on needs its code or a backup code; an owner with neither needs an administrator, or the console reset with `--disable-mfa`.", "The WebUI's password sign-in and its Settings link-token field have no MFA code step (TASK-15900); the lock mail's token box leads to that field, so an account with MFA on must open the link. SSO sign-in has no MFA step (TASK-15901). The hosted frontend's own link page shows a generic refusal for an account with MFA on until it adapts.", "Password sign-in treats a failed MFA status lookup as MFA off, while emailed links answer 503 (TASK-15900).", "A TOTP code has no replay guard (window plus and minus one step), so a code seen once works on a link and on `/mfa/login` for about 90 seconds. There is no failed-attempt counter: 10 guesses a minute per user, shared with `/mfa/login`, go on as long as someone keeps trying (an expected hit in about 23 days).", "A backup code accepted by the code step is spent even when the link's claim then loses to a concurrent redemption."
  - Consequences: the follow-ups sentence lists what is still open after this PR.
- [ ] **Step 3: Other docs.** The design doc: a section "Changes from the burn-down server plan (2026-11-29)" before "Left to the builder", one bullet each: MFA (password at enrolment on the guarded transaction, the code step in the same request on a service built on the current pool, the take-back clears MFA, `--disable-mfa`, a lost authenticator), the producers and why the rest is left, the two skip records, the refresh-thread rule, the int owner normalized in `CreateJobCommand`. `CHANGELOG.md` `[Unreleased]`, no new subsection: Added "**MFA on emailed links.** An account with two-factor authentication gives its authenticator code or a backup code at `POST /api/v1/auth/magic-link/verify` (`mfa_token`; 401 `mfa_required` or `mfa_invalid` leaves the link unused), and the WebUI's link page asks for it; a take-back link turns MFA off; `reset_admin_password --disable-mfa` turns it off from the console (ADR-104, TASK-15680)."; Changed "Turning MFA on (`POST /api/v1/auth/mfa/verify`) needs `current_password`; API clients that enrol MFA must send it (TASK-15680).", "The background pause also holds WebSub pushes (503) and renewals and claims-alert emails for a locked or deactivated owner, reports a skipped audio briefing as failed and a skipped automation as a skipped run, and never reads blocked owners on the caller's thread (TASK-15852)."; Fixed "An int `owner_user_id` no longer breaks Jobs quotas and the per-user limit on PostgreSQL (TASK-15853)." The API guide: "#### Two-factor authentication (MFA)" after "#### Account lock", as ADR 104 states it, naming `--disable-mfa`; four rows in "Error Codes" (`mfa_required`, `mfa_invalid`, `current_password_required`, `current_password_invalid`). The user guide's `/auth/magic-link` row: "Sign in or unlock with an emailed link (an account with two-factor authentication also enters its authenticator or backup code); set a new password from a reset link." Then `bash Helper_Scripts/refresh_docs_published.sh`; `git status --short Docs/Published` shows the ADR, the API guide and the user guide.
- [ ] **Step 4: Full verification**, one process at a time, under the shared-checkout procedure; compare any failure with the base before calling it unrelated; keep each log as `$TMPDIR/alb-<id>.log` until the PR body is written.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `TLDW_TEST_POSTGRES_REQUIRED=1 run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_sessions_api_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_magic_link_flow_integration.py tldw_Server_API/tests/AuthNZ/integration/test_auth_integration_flow_extended.py tldw_Server_API/tests/AuthNZ/integration/test_mfa_service.py tldw_Server_API/tests/AuthNZ/integration/test_authnz_mfa_repo_postgres.py tldw_Server_API/tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py`
  - `run_py full-c tldw_Server_API/tests/AuthNZ/unit tldw_Server_API/tests/AuthNZ_Unit tldw_Server_API/tests/Admin`
  - `run_py full-d tldw_Server_API/tests/Jobs` and `TLDW_TEST_POSTGRES_REQUIRED=1 RUN_JOBS=1 run_py full-d2 tldw_Server_API/tests/Jobs` (report the second run's skips)
  - `run_py full-e tldw_Server_API/tests/Watchlists tldw_Server_API/tests/Collections tldw_Server_API/tests/Claims tldw_Server_API/tests/Notifications tldw_Server_API/tests/Workflows tldw_Server_API/tests/Utils tldw_Server_API/tests/Services`
  - `run_py full-f <files>`, the files from `git grep -l -e blocked_owners -e CreateJobCommand -e magic-link/verify -e mfa/verify -e mfa_service -e websub -e record_audio_workflow -e scheduled_task_automation_scheduler -e reset_admin_password -- tldw_Server_API/tests` minus the directories above and `tests/lint`
  - `run_py full-g tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `ui_test src/services src/components/Option/Settings src/i18n`; `web_test __tests__/pages __tests__/hooks`; the frontend gates (nothing added to their base).
  - Triage `--enforce`; the OpenAPI `--check`; the shard check (`new_uncovered` no higher than at setup); `git diff --check origin/dev...HEAD`; ruff on every Python file the PR touches; bandit on the touched app files if installed, else record the skip.
- [ ] **Step 5: Close the tasks.** TASK-15680, TASK-15852, TASK-15853: `task edit <id> --check-ac ...` for every criterion that holds, the DoD items that hold, `--final-summary` (what changed, the test proving each criterion, the PostgreSQL pass and skip counts, the owner's answer; for TASK-15853 that the tests call `create_job(owner_user_id=7)` directly, as the four producers do), `--status Done`. Commit `docs(authnz): ADR 104 and the guides record MFA on emailed links and the rest of the pause; close TASK-15680, TASK-15852, TASK-15853`.
- [ ] **Step 6: Review before the PR.** A clean-subagent `/superpowers:requesting-code-review` on `origin/dev...HEAD`; fix what it finds (each fix its own commit with a TASK id) and rerun the affected Step 4 runs.
- [ ] **Step 7: PR.** Push; open against `dev`. Body: Behaviour changes; the owner's answer and what was built; "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips; Task 5's `t5base` findings; what was not run (the live checks in Not verified); the shard check; bandit; "The hosted frontend keeps its own link page: until it adapts, an account with MFA on sees a generic refusal there; that repository is not edited."; the new Backlog tasks; that PR B follows; the Change summary from the owner. Post the review outcome on the PR.

## Changes during execution (2026-11-30)

A pre-flight scan checked this plan against the code two days after it was written (1 blocker, 14 to fix, 10 notes). What changed, and what the build found:

- **Landing.** "Never arm or mention auto-merge" (Global Constraints) no longer holds: since 2026-11-30 (ADR-111) an agent session lands a pull request to `dev` only by arming it for the merge queue.
- **Built by the coordinating session**, task by task with tests first, because the subagent models were over their weekly limit; each task was reviewed by a reviewer with no part in building it. Task 5's code was written before its tests were run; the failing run was made afterwards against the previous commit's application code (13 failed for the expected reasons, the guards passed).
- **Task 2.** Beyond the plan's letter: the second round also joins a read another caller started, so several waiters all see a lock set while the read ran; a failed start of the refresh thread keeps its 30-second back-off; a first read hung past its deadline logs the one "not applied yet" warning without a wait; the settings key and generation are read again in the second round.
- **Task 3.** The WebSub push check uses the subscription's owner, not the user id in the callback path: a push to another user's path with a valid token would otherwise still be written into the blocked account.
- **Task 4.** `_mirror_audio_skip` wraps its whole body, the mirror call included.
- **Task 5.** The two routes take the pool as a route dependency (`Depends(get_db_pool)`): two more `get_db_pool()` calls in `auth.py` would have passed the endpoint getter ratchet's ceiling. The backup-code read is not in the 503 list (the check swallows its error and answers `mfa_invalid`). The lock mail's sentence about the token field is shown only on a link that is not a take-back. The inbox notice and the Active sessions notice say "if two-factor authentication was on, it was turned off": both are shown for accounts that never had it. A take-back link redeemed in the instant its window closes is recorded as a known limit in ADR 104, not fixed.
- **Task 6.** A third test covers the message for MFA that could not be turned off.
- **Task 7.** The page says "turns off two-factor authentication". The 429 line is shown only when a code was sent. One test more: the code field goes away when the link itself is refused.
- **Task 8.** A third follow-up task (`TASK-15902`) carries the minors the reviews left open, including those of TASK-15851 recorded on TASK-15852.
- **The review before the push.** A take-back turns MFA off in the transaction that restores the address, not in a step of its own before it (Tasks 5 and 8 above say "before it restores the address"): a take-back refused at the restore would otherwise have left the account locked, with the newer address, without its second factor. The enrolment mail's backup codes are recorded as a known limit and put to the owner, not changed.
- **The full run before the push.** One test of the take-back sweep pull request had its take-back run before the password step read MFA. The take-back now turns MFA off, so that step asks for no code and is refused when its session is written (401). The test is now two: a take-back after MFA was read (the challenge is refused), and one before (no session).

## What this pull request does not do

- Pause the embeddings stream workers, evaluation runs, research runs, sandbox runs or persona tasks (ADR 104 records why).
- Add an MFA step to the WebUI password sign-in, the Settings link-token field or onboarding (TASK-15900), or to SSO sign-in (TASK-15901); align password sign-in's fail-open MFA lookup (TASK-15900).
- Offer an emailed-link alternative to the password for turning MFA on, or change `/auth/mfa/setup`.
- Give a plain unlock link a way past the MFA step.
- Record when MFA was enrolled (no column, no migration).
- Reset the MFA singleton in `reset_db_pool`.
- Edit the hosted frontend repository.
- The zone designator, the admin-ui unlock, the WebUI minors and the two test-infrastructure tasks: PR B.

## Not verified

1. **The code step's rate limit.** The step reserves `authnz.mfa.login` (10 per minute per user, `Config_Files/resource_governor_policies.yaml`) as `/mfa/login` does, but no test can show the eleventh wrong code refused without patching an endpoint name. Settle on a running server with the policies loaded: eleven wrong codes on one account inside a minute; the eleventh answers 429 with `Retry-After`.
2. **The stale-service hazards of review B2** (a process MFA singleton on a dropped database; a leaky stub module). The code step no longer uses the singleton and the stub is fixed; Task 5's `t5base` run before the change and `t5pg` after settle whether anything else still leaks.
3. **RLS on the test role.** Task 1's PostgreSQL "plain" per-user-limit case counts with `is_admin=False, owner_user_id=None` (`_count_active_jobs_for_user`), and the policies fail closed when unset (`JobManager._pg_cursor`). The existing PostgreSQL quota tests suggest the test role is not filtered; Task 1's `t1pg` run settles it (a filtered count would admit the second job after the change too).
4. Whether enabling MFA inside `two_user_client` needs `TOTP_ENCRYPTION_KEY` set before the app's settings load (Task 5's `enable_mfa_for`). Settled by the first run of Task 5's unlock tests.
5. Whether the app's exception handlers keep the `Retry-After` header on the WebSub 503. Settled by Task 3's push test, which asserts it.
6. Whether a WebSub hub retries a 503 and honours `Retry-After` (hub-dependent). Not settled here; ADR 104 states the loss.
7. Whether the persona WebSocket watchdog closes a locked account's socket. The ADR sentence relies on the existing limit ("Streams and WebSockets already open when the lock is set keep running until they next authenticate"); settle on a running server.

## Self-review

Run once over the written plan; what it changed is listed under each check.

- **Spec coverage.** TASK-15853: Task 1. TASK-15852: criterion 4 Task 2, criteria 1 and 2 Task 3, criteria 3 and 5 Task 4; "jobs already executing" is an existing ADR 104 limit. TASK-15680: Tasks 5, 6 and 7 (review S1 is Task 6). The records, the Backlog edits the rulings ask for (two new tasks, two amended criteria, the TASK-15687 note): Task 8; Task 3 writes its own ADR sentences. No gap found.
- **Step scan.** Every step names its file, its signature or its test with assertions; the pre-flights of Tasks 2, 5 and 7 say what to re-read and what to do with a changed name. No step left open.
- **Type consistency.** `current_password_refusal(db_conn, user_id, current_password, *, is_postgres)` is the same in Task 5's Interfaces, its committed-take-back test and the ADR text; `set_mfa_config(..., conn=None)` and `enable_mfa(..., conn=None)` match the stubs Step 1 changes; `mfa_required` and `mfa_invalid` match between Tasks 5 and 7; `reset_user_password(..., disable_mfa=False)` matches Task 6's test; `_record_owner_blocked_skip(..., scheduled_for)` matches its call after the slot checks. No mismatch found.
- **Review Focus.** Five lines, each with its test in the owning task (Tasks 7, 5, 5, 4, 4). Checked and not listed because a decision test already covers them: many off-loop callers during a hung read (Task 2), a bad signature for a blocked owner (Task 3).
- **Gates.** Changed: the AuthNZ test count said 20 with 4 in Task 2; Task 2 adds 5 tests, so it is 21 (5, 14, 2). The moved mail-failure test removes two endpoint patch sites and adds none.
- **Proportion.** Test code only where the arrangement decides something (the int-owner proofs, the refresh timing and the in-flight lock, the MFA link answers); everything else as names with assertions; no function body.
