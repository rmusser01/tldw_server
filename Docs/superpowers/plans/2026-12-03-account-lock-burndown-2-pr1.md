# Account lock burn-down 2, PR 1: blacklist purge, password and email-change limits, enrolment mail Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close TASK-15642 and TASK-15641 and criterion 2 of TASK-15901: purge expired `token_blacklist` rows on a schedule, limit wrong current passwords and self-service email changes per user, and send the MFA enrolment mail without the backup codes. A defect found on the way is fixed first: on SQLite the failed-attempt counter does not count past 1 (outside the last minutes before UTC midnight).

**Architecture:** The purge is one more interval job in `AuthNZScheduler`. The two limits reuse the existing attempt counter and lockout storage through `AuthnzRateLimitsRepo`, with their own attempt types and the identifier `user:<id>`. The check and the count both run on the request's own connection, after the identity-write guard; a wrong password is answered without rolling the request transaction back, so the count is kept. The mail change is a template and signature change.

**Tech Stack:** FastAPI, aiosqlite / asyncpg through `DatabasePool`, APScheduler, Jinja2, pytest.

**Spec:** `backlog/tasks/task-15641 - …`, `backlog/tasks/task-15642 - …`, `backlog/tasks/task-15901 - …` (criterion 2 only), and the owner's answers of 2026-12-03: the mail is "a notice without them"; "email changes should be locked to 2 per 24 hour window". The plan was reviewed twice before execution; the reviews and the rulings on them are in the session ledger, not in the repository. Base: `origin/dev` at execution time.

**As executed:** Tasks 2 and 3 are one commit (they share `email_change.py`, `users.py` and the test file). `test_start_registers_the_purge` uses the real `AsyncIOScheduler`, not a fake. The PostgreSQL limit tests are the SQLite module's, imported and run through a PostgreSQL `two_user_client`. The published mirror of the Postgres migration guide, stale on `dev`, is refreshed in a commit of its own. A seventh commit carries the fixes of the task review. `_cleanup_expired_blacklist_tokens` keeps an `except` with one log line, like the session cleanup beside it (Task 1 below says it adds none). The PostgreSQL MFA test turns MFA on through the API, not the service, and the existing unit tests were fixed with a helper function. The re-check before the push found that no test signs in on SQLite with wrong passwords; that test goes into the next pull request of the burn-down.

## Global Constraints

- Limits are stored in the database and work on SQLite and PostgreSQL. No Resource Governor, no in-process counters.
- Attempt types: `current_password` and `email_change`. Identifier: `user:<user id>`. This PR writes no row of attempt type `login` and does not touch the `users` lock columns: the new limits do not lock the account or affect sign-in. Task 0 repairs the shared counter on SQLite, so the existing sign-in lockout (`MAX_LOGIN_ATTEMPTS` 5, `LOCKOUT_DURATION_MINUTES` 15) starts counting there as it already does on PostgreSQL; the PR body and ADR 104 say so.
- Wrong current password: 5 per 15 minutes per user, shared by every route of Task 2; then HTTP 429 with `Retry-After` (seconds) until 15 minutes after the fifth, also for a correct password.
- Email changes: 2 successful self-service changes per user per window of 24 hours (the owner's number); then HTTP 429 with `Retry-After` until 24 hours after the second.
- The numbers are module constants. No new setting, no new dependency, no schema change.
- SQL stays inside `core/AuthNZ/repos/`. Every limit read and write inside a request takes the request's connection (`conn=`): SQLite request transactions are `BEGIN IMMEDIATE` (`database.py:1392`), so a second connection cannot write, and `LockoutTracker.initialize()` opens its own transaction, so the tracker singleton is not used here.
- Every route that checks the password must answer a wrong one with a returned response, not a raise: a raise rolls the count back. Each route has a test whose sixth attempt is refused.
- A refusal the client already gets today keeps its status, body and code. One exception: `/auth/mfa/disable` answers a wrong password with an unhandled 500 today (argon2's mismatch error is not in `_AUTH_NONCRITICAL_EXCEPTIONS`); it becomes the 401 "Invalid credentials" the code meant.
- `identity_write_limits.py` and `email_change.py` must not contain the storage's two table names, also not in comments or docstrings, and must not call the repo's reset method: `tests/AuthNZ/unit/test_guardrail_sql_audit.py` fails a file under `core/AuthNZ/` that contains them. No `hasattr(conn, ...)` probe (`test_backend_detection_guardrail.py`). No new no-argument `get_*()` call in an endpoint handler body (`tests/lint/test_service_singleton_ratchet.py`).
- New tests assert a body or a header, never only a status code (`status_only` ratchet). Existing tests are fixed without a new stub class and without patching an endpoint module (`stub_injection` and endpoint-monkeypatch ratchets); patch `identity_write_limits.seconds_until_allowed` / `count` on the core module instead.
- Tests under `tests/AuthNZ_SQLite` cost required-CI time; this PR adds 16 there (3 of them repo-level, without an app).
- Docs that have a `Docs/Published` mirror are refreshed with `Helper_Scripts/refresh_docs_published.sh` in the same commit.

## Review Focus

- A wrong password must be counted although the request fails: the sixth attempt is refused on every route, v2 and `/auth/mfa/disable` included (Task 2 tests 1 to 4).
- The limit must not reach sign-in or the lock: after it trips, `POST /auth/login` with the right password answers 200 and the account is not locked (Task 2 test 5).
- One user's limit must not touch another's (Task 2 test 6).
- The wait must end (Task 2 test 7, Task 3 test 3), and the counter must count at any time of day (Task 0).
- An unchanged address or a refused change must not use up the email-change allowance (Task 3 test 2).

---

### Task 0: The SQLite failed-attempt counter counts inside its window

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/rate_limits_repo.py:627` and `:632`
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_authnz_rate_limits_repo_sqlite.py`

**Defect:** both lines compare `datetime(window_start, '+N minutes')` (text with a space) with a bound `now.isoformat()` (text with a `T`). The space sorts first, so the window counts as ended unless its end falls on the next UTC date, and the count restarts at 1 on every attempt. Reproduced outside the repository: six attempts from 12:00 UTC give `[1, 1, 1, 1, 1, 1]`.

- [ ] **Step 1: Failing tests**, each passing its own `now` to `record_failed_attempt_and_lockout` (threshold 5, 15 minutes):
  1. `test_failed_attempts_count_inside_the_window_sqlite`: six calls one second apart from 12:00 UTC return `attempt_count` 1 to 6; `is_locked` is False for the first four and True from the fifth.
  2. `test_failed_attempt_window_restarts_after_it_ends_sqlite`: a call 16 minutes after the first returns 1.
  3. `test_failed_attempt_window_survives_utc_midnight_sqlite`: calls at 23:58 and 00:01 UTC return 1 and 2.
- [ ] **Step 2:** Run; expect tests 1 and 3 to fail with counts of 1 (test 2 passes before the fix too).
- [ ] **Step 3:** Compare against `datetime(?)` on both lines (the form line 265 of the same file already uses).
- [ ] **Step 4:** Run the file; expect pass.
- [ ] **Step 5:** Commit `fix(authnz): the SQLite failed-attempt counter counts inside its window (TASK-15641)`.

### Task 1: Purge expired token_blacklist rows on the scheduler (TASK-15642)

**Files:**
- Modify: `tldw_Server_API/app/services/authnz_scheduler.py` (registration list in `start()` at 95-100, next to `_register_session_cleanup` at 151 and `_cleanup_expired_sessions` at 361)
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_token_blacklist_purge_sqlite.py` (new), `tldw_Server_API/tests/AuthNZ/integration/test_token_blacklist_purge_postgres.py` (new)

**Interfaces:**
- Produces: `AuthNZScheduler._register_token_blacklist_cleanup() -> None` (job id `token_blacklist_cleanup`, `IntervalTrigger(hours=self.settings.SESSION_CLEANUP_INTERVAL_HOURS)`, `replace_existing=True, max_instances=1`), `AuthNZScheduler._cleanup_expired_blacklist_tokens() -> None` (awaits `get_token_blacklist().cleanup_expired()`, which already logs the count and its own errors; the method adds no second log line).

- [ ] **Step 1: Failing tests:**
  - `test_purge_deletes_only_rows_past_their_expiry` (SQLite): the real singleton pool, nothing patched: `DATABASE_URL` in the environment, `reset_settings()`, `get_db_pool()`, `ensure_authnz_tables`, and `token_blacklist._token_blacklist = None` first. Insert two rows with `AuthnzTokenBlacklistRepo.insert_blacklisted_token` (keyword-only `jti, user_id=None, token_type, expires_at, reason, revoked_by, ip_address`), `expires_at` one hour before and after `datetime.now(timezone.utc)`. `await AuthNZScheduler()._cleanup_expired_blacklist_tokens()`; the remaining jtis are exactly the future one.
  - `test_start_registers_the_purge` (SQLite): replace `scheduler_module.AsyncIOScheduler` with a fake that records `add_job` calls (shape of `_FakeScheduler` in `tests/AuthNZ/unit/test_session_manager_scheduler_dedup.py:8-17`), `await scheduler.start()`, assert a job with id `token_blacklist_cleanup` was added and its trigger's interval is `SESSION_CLEANUP_INTERVAL_HOURS` hours. The fake's `__init__` accepts `event_loop=` (`start()` passes it at 82-83), and the test uses the same temporary `DATABASE_URL` as the delete test (`start()` reads retention overrides from the pool at 87-93).
  - PostgreSQL: the first test on the `isolated_test_environment` fixture.
- [ ] **Step 2:** Run; expect `AttributeError: _cleanup_expired_blacklist_tokens` and a missing job id.
- [ ] **Step 3:** Add the two methods and one line in `start()`.
- [ ] **Step 4:** Run the new tests and `tests/Services/test_shutdown_authnz_scheduler.py`, `tests/AuthNZ/unit/test_session_manager_scheduler_dedup.py`; expect pass.
- [ ] **Step 5:** Commit `feat(authnz): purge expired token_blacklist rows on the scheduler (TASK-15642)`.

### Task 2: Per-user limit on wrong current passwords (TASK-15641 criteria 1 and 2)

**Files:**
- Create: `tldw_Server_API/app/core/AuthNZ/identity_write_limits.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/rate_limits_repo.py:700` (`get_active_lockout`), `tldw_Server_API/app/core/AuthNZ/email_change.py`, `tldw_Server_API/app/api/v1/endpoints/users.py` (`_profile_error_response` 144, `_legacy_profile_command_response` 159, PUT `/users/me` 677, `change_password` 761-787), `tldw_Server_API/app/core/UserProfiles/command_service.py:49`, `tldw_Server_API/app/core/UserProfiles/response_mappers.py:14`, `tldw_Server_API/app/api/v2/endpoints/user_profiles.py:73-82`, `tldw_Server_API/app/services/admin_profiles_service.py:144-166`, `tldw_Server_API/app/api/v1/endpoints/auth.py` (`verify_mfa_setup` 3627-3658, `disable_mfa` 3692-3741), `tldw_Server_API/app/core/AuthNZ/mfa_service.py:361` (`MFAService.disable_mfa`)
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py` (new, `two_user_client`), `tldw_Server_API/tests/AuthNZ_SQLite/test_mfa_login_sqlite.py`, `tldw_Server_API/tests/AuthNZ/integration/test_identity_write_limits_postgres.py` (new)

**Interfaces:**
- Produces, in `identity_write_limits.py`:
  - `WRONG_PASSWORD = "current_password"`, `EMAIL_CHANGE = "email_change"`, `_LIMITS = {WRONG_PASSWORD: (5, 15), EMAIL_CHANGE: (2, 24 * 60)}` (count, minutes).
  - `async def seconds_until_allowed(db_conn: Any, user_id: int, kind: str) -> int | None`: seconds (at least 1) until the limit of `kind` lifts for the user, or None. One SELECT on `db_conn`.
  - `async def count(db_conn: Any, user_id: int, kind: str) -> None`: one more use of `kind`, written on `db_conn` with `record_failed_attempt_and_lockout(..., conn=db_conn)`.
  - Both return at once in single-user mode (`settings.is_single_user_mode()`, as `email_change.py:51` does). Both build `AuthnzRateLimitsRepo(await get_db_pool())` inside the module (precedent `mfa_service.py:345`); the repo takes the SQL dialect from that pool.
- `AuthnzRateLimitsRepo.get_active_lockout(*, identifier, attempt_type="login", now, conn: Any | None = None)`: with `conn`, one SELECT on it; no own connection, no delete, no commit.
- `EmailChangeRefused(code, detail, *, status_code: int = 403, retry_after: int | None = None)`; `LegacyProfileCommandResult.retry_after: int | None = None`; both `_profile_error_response` copies (`users.py:144`, `admin_profiles_service.py`) take `retry_after: int | None = None` and set the `Retry-After` header.
- `MFAService.disable_mfa(self, user_id: int, *, conn: Any | None = None) -> bool`, built like `enable_mfa` (`mfa_service.py:345`): with `conn` the repo's `clear_mfa_config(..., conn=conn)` writes on it (the repo method takes it already, `mfa_repo.py:144-150`). The admin caller (`admin_sessions_mfa_service.py:233`) is unchanged.
- Every call site imports the module and calls `identity_write_limits.count(...)` / `identity_write_limits.seconds_until_allowed(...)` (as `users.py:98-105` does for `_email_change`), never `from … import count`: the fixes of existing tests patch the functions on the module. This applies to `users.py`, `auth.py`, `email_change.py` and `update_service.py`.

**Where the check and the count go.** "Limited" answers use the text "Too many wrong passwords. Try again later." and code `current_password_rate_limited`.
- `authorize_own_email_change` (`email_change.py`): the check sits immediately before `verify_password` at line 69, after the three earlier exits (unchanged address, no password hash, no password sent). Limited → `EmailChangeRefused("current_password_rate_limited", <text>, status_code=429, retry_after=<s>)`. Wrong → `count`, then the existing `current_password_invalid` refusal. It is reached from four routes:
  1. PUT `/api/v1/users/me` (`users.py:668-683`): returns; pass `exc.status_code` and `exc.retry_after`.
  2. PATCH `/api/v1/users/me/profile` (`command_service.py:42-55`, `users.py:558-565`): returns; pass both through `LegacyProfileCommandResult` and `_legacy_profile_command_response`.
  3. PATCH `/api/v2/users/me/profile` (`v2/endpoints/user_profiles.py:73-82`): raises today. For `result.error_code == "current_password_invalid"` it returns `JSONResponse(status_code=result.status_code, content={"detail": {<the same three keys>}})`, the body the `HTTPException` produces today. Every other non-200 result keeps the raise (`command_service.py:174-208` can return after a partial write), now with `headers={"Retry-After": …}` when the result has `retry_after`.
  4. PATCH `/api/v1/admin/users/{id}/profile` on the administrator's own account (`admin_profiles_service.py:822-831`): returns through its own response copy; pass `retry_after`. No test of its own: it shares `_own_email_change_refusal`.
- `change_password` (`users.py`): the check sits after the 404 at 780-781. Limited → `HTTPException(429, <text>, headers={"Retry-After": …})`. Wrong → `count` on `db`, then `return JSONResponse(status_code=401, content={"detail": "Current password is incorrect"})` in place of the raise (no custom `HTTPException` handler exists, so the answer is the same).
- `verify_mfa_setup` (`auth.py`): inside the transaction, after the guard, and only when a non-blank password was sent (a request without one gets `current_password_required` as today, also while limited). Limited → `HTTPException(429, detail={"code": "current_password_rate_limited", "message": <text>}, headers=…)`. `current_password_invalid` → `count` on `conn`; lines 3635-3658 move under `if refusal is None:`; the existing 403 is raised after the block and before `delete_ephemeral_value`.
- `disable_mfa` (`auth.py`): `assert_identity_write_allowed(db, user_id, is_postgres=…)` right after the user id is known; the check sits after the no-hash 401 at 3719-3721. Limited → `HTTPException(429, <text>, headers=…)`. The password is verified with `password_service.verify_password(password, password_hash)[0]` in place of the `hasher.verify` block at 3723-3729 (which lets a mismatch escape as a 500). Wrong → `count` on `db`, then `return JSONResponse(status_code=401, content={"detail": "Invalid credentials"})`. Right → `mfa_service.disable_mfa(int(user_id), conn=db)`: without `conn` the write opens a second transaction, which SQLite refuses while the request holds the write lock (the route cannot succeed on SQLite today) and which, with the new guard, would wait on the request's own row lock on PostgreSQL.

- [ ] **Step 1: Failing tests** (wrong password = any other string; "limited" = 429 with an integer `Retry-After` between 1 and 900 and the code or text above):
  1. `test_sixth_wrong_password_on_change_password_is_refused`: five wrong → 401 `{"detail": "Current password is incorrect"}`; the sixth, and then the correct password, → limited.
  2. `test_wrong_passwords_count_across_the_profile_routes_and_change_password`: one wrong on PUT `/users/me`, two on PATCH v1, one on PATCH v2 (403, `detail.error_code == "current_password_invalid"`), one on change-password; then PATCH v2 → 429 with `detail.error_code == "current_password_rate_limited"` and `Retry-After`, and PUT `/users/me` → 429 with `error_code` and `Retry-After`.
  3. `test_mfa_verify_counts_wrong_passwords` (in `test_mfa_login_sqlite.py`, with its `_mfa_user(..., enabled=False)` and `_start_enrolment`): five wrong → 403 `current_password_invalid`; the sixth → limited; a request without a password → 403 `current_password_required`.
  4. `test_mfa_disable_counts_wrong_passwords` (same file): five wrong → 401 `{"detail": "Invalid credentials"}`; the sixth → limited.
  4b. `test_mfa_disable_with_the_password_works` (same file, real MFA service): MFA turned on through the service; POST the right password → 200 `{"message": "MFA has been disabled"}` and `_mfa_is_on` is False.
  5. `test_the_limit_does_not_lock_the_account_or_sign_in`: six wrong on change-password; `POST /auth/login` with the right password → 200 with an access token, and `account_lock.is_user_security_locked(alice)` is False.
  6. `test_the_limit_is_per_user`: alice limited; bob's wrong password → 401 with the usual body, his right one → "Password changed successfully".
  7. `test_the_limit_lifts_after_the_wait`: alice limited; set the stored lockout end and window start of `user:<alice>` one hour back, written as Python `isoformat()` strings; a wrong password → 401 with the usual body, the right one → "Password changed successfully".
  - PostgreSQL file: tests 1, 2 and 4b (4b is the one that fails there if `conn=db` is forgotten).
- [ ] **Step 2:** Run; expect the sixth attempts to answer 401/403 instead of 429, and tests 4 and 4b to fail with a server error.
- [ ] **Step 3:** Repo `conn=`, the module, then the call sites as described.
- [ ] **Step 4:** Run the new tests and the existing ones of these routes: `tests/AuthNZ_SQLite/test_email_change_sqlite.py`, `test_mfa_login_sqlite.py`, `test_account_lock_enforcement_sqlite.py`, `test_account_lock_schema_sqlite.py`, `tests/AuthNZ/unit/test_user_endpoints.py`, `tests/AuthNZ/unit/test_auth_endpoints_extended.py`, `tests/AuthNZ/property/test_user_endpoints_property.py`, `tests/AuthNZ/integration/test_user_endpoints_integration.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/AuthNZ/integration/test_auth_integration_flow_extended.py` (its MFA service stub at 161 gets the `conn=None` keyword), `tests/UserProfile/`, `tests/AuthNZ_Postgres/`. Four existing tests meet the new statements on a fake connection and are fixed as Global Constraints say: `test_user_endpoints.py::TestUserEndpoints::test_change_password`, `::test_change_password_wrong_current`, `test_user_endpoints.py::test_change_password_repo_lookup_log_is_sanitized` (it pins the statement list), `test_user_endpoints_property.py::TestUserEndpointsProperty::test_change_password_various_formats`.
- [ ] **Step 5:** Commit `feat(authnz): per-user limit on wrong current passwords (TASK-15641)`.

### Task 3: Per-user cap on self-service email changes (TASK-15641 criterion 3)

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/email_change.py` (`authorize_own_email_change`), `tldw_Server_API/app/api/v1/endpoints/users.py:697` (PUT `/users/me`, after `update_user_email`), `tldw_Server_API/app/core/UserProfiles/update_service.py:889` (`_update_own_email`)
- Test: `tldw_Server_API/tests/AuthNZ_SQLite/test_identity_write_limits_sqlite.py`, `tldw_Server_API/tests/AuthNZ/integration/test_identity_write_limits_postgres.py`

**Interfaces:**
- Consumes: `seconds_until_allowed`, `count`, `EMAIL_CHANGE`, `EmailChangeRefused(status_code=, retry_after=)` and the `Retry-After` pass-through of the four routes from Task 2.

**Behaviour:** in `authorize_own_email_change`, for a request that changes the address and has passed the password check: limited → `EmailChangeRefused("email_change_rate_limited", "Too many email address changes. Try again later.", status_code=429, retry_after=<s>)`; this check is the only change in that function. The count is taken where the address is written: `update_user_email` (`DB_Management/user_profile_writes.py:65`) is the one writer of a self-service change and has two callers, PUT `/users/me` (`users.py:685`) and `_update_own_email` (`update_service.py:872`; PATCH v1, PATCH v2 and the administrator's own PATCH arrive there, under `if not dry_run`); each already tests `write_result.affected_user_ids`, and inside that `if` it now calls `count(<its connection>, user_id, EMAIL_CHANGE)`. So only a change that happened is counted, on the request's connection, and it commits or rolls back with the change. Not counted: an admin's change of another user (`_update_user_field`), a take-back (`restore_previous_email`), and `PUT /admin/users/{id}` on the administrator's own row (step-up, no notice mail).

- [ ] **Step 1: Failing tests** (the requests send no `profile_version`):
  1. `test_third_email_change_in_a_day_is_refused`: one change by PUT `/users/me` and one by PATCH v1 succeed; the third, tried by PUT, PATCH v1 and PATCH v2, → 429 `email_change_rate_limited` with `Retry-After` between 1 and 86400; the stored address is still the second.
  2. `test_unchanged_or_refused_changes_are_not_counted`: one PATCH with the current address and one change with a wrong password (403 `current_password_invalid`), then two changes succeed and the stored address is the last one.
  3. `test_the_email_change_cap_lifts_after_a_day`: after two changes, set the stored lockout end and window start of `user:<alice>` for `email_change` 25 hours back, as Python `isoformat()` strings; a third change succeeds and is stored.
  - PostgreSQL file: test 1.
- [ ] **Step 2:** Run; expect the third change to succeed.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the file, `test_email_change_sqlite.py`, `tests/UserProfile/`, `tests/AuthNZ/property/test_user_endpoints_property.py`, `tests/AuthNZ/integration/test_user_endpoints_integration.py`. Two existing tests change: `test_user_endpoints_property.py::TestUserEndpointsProperty::test_update_profile_with_various_emails` (its `update_user_email` mock reports a truthy mock as affected ids: let it return a real `UserWriteResult` with none, or patch `identity_write_limits.count` on the core module); `test_user_endpoints_integration.py::TestUserEndpointsIntegration::test_email_change_keeps_the_original_previous_address_postgres` (three changes for one user: its ageing helper at line 35 also moves the user's `email_change` counter and lockout back).
- [ ] **Step 5:** Commit `feat(authnz): cap self-service email changes per user (TASK-15641)`.

### Task 4: The MFA enrolment mail is a notice without the backup codes (TASK-15901 criterion 2)

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/email_service.py` (`EMAIL_TEMPLATES["mfa_enabled"]` 339-401, `send_mfa_enabled_email` 1172), `tldw_Server_API/app/api/v1/endpoints/auth.py:3662-3673`
- Test: `tldw_Server_API/tests/AuthNZ/unit/test_email_service.py`; update the stubs in `tests/AuthNZ/integration/test_auth_integration_flow_extended.py:166` and `tests/AuthNZ_Postgres/test_auth_enhanced_mfa.py:50`

**Interfaces:**
- Produces: `EmailService.send_mfa_enabled_email(self, to_email: str, username: str, ip_address: str = "Unknown") -> bool` (the `backup_codes` parameter is gone). The response of `/auth/mfa/verify` keeps returning `backup_codes`.

**Copy** (text part; the HTML part says the same, without the code box and its style):

```
Two-Factor Authentication Enabled - {{ app_name }}

Hello {{ username }},

Two-factor authentication was turned on for your account.

Your backup codes were shown on the page where you turned it on. They are not in this email.

If you did not turn this on, someone else has access to your account. Contact your administrator.

Enabled from IP: {{ ip_address }}
Time: {{ timestamp }}
```

- [ ] **Step 1: Failing test** `test_mfa_enabled_mail_carries_no_backup_codes`: `"backup_codes" not in inspect.signature(EmailService.send_mfa_enabled_email).parameters`; with `send_email` replaced by a recorder, both bodies contain "They are not in this email." and neither template source contains `backup_codes`.
- [ ] **Step 2:** Run; expect the signature assertion to fail.
- [ ] **Step 3:** Change the template, the method, the call in `verify_mfa_setup` (also its comment "Send email with backup codes") and the two stubs.
- [ ] **Step 4:** Run `tests/AuthNZ/unit/test_email_service.py`, `tests/AuthNZ_SQLite/test_mfa_login_sqlite.py`, the two stub files; `git grep -n "backup_codes=" -- tldw_Server_API` shows no call of `send_mfa_enabled_email` with it.
- [ ] **Step 5:** Commit `fix(authnz): the MFA enrolment mail no longer carries the backup codes (TASK-15901)`.

### Task 5: Records and gates

**Files:**
- Modify: `Docs/ADR/104-account-security-lock.md`: lines 85, 167 and 235 (the mail no longer carries the codes; the owner's decision); Known limits gains: the two limits and their numbers; the sign-in lockout now counts on SQLite; what the limits do not cover (the admin step-up check, `PUT /admin/users/{id}` on the administrator's own row); an intruder with a session can keep password change, email change and the two MFA routes refused by repeating wrong passwords, while sign-in, forgot-password, the lock and the take-back stay open to the owner; an account without a password is counted on `/auth/mfa/verify`; several `identity.email` entries in one PATCH count each write.
- Modify: `Docs/API-related/AuthNZ-API-Guide.md`: line 711 (the mail), and near 196, 703 and 751-754 the 429 answers `current_password_rate_limited` and `email_change_rate_limited` with `Retry-After`. `Docs/Architecture/authnz.md` needs no change. Mirrors by the refresh script.
- Backlog, only with `tools/backlog-py`, ids taken right before the push:
  - TASK-15642 Done (note: with `DISABLE_AUTHNZ_SCHEDULER=1` the scheduler does not start, so the purge does not run, and it has no fallback).
  - TASK-15641 Done; criterion 3 reworded from "(e.g. 5 per 24 h)" to "2 per 24 h (owner, 2026-12-03)".
  - TASK-15901 criterion 2 checked with a note; criteria 1 and 3 stay open.
  - New, created Done: "The SQLite failed-attempt counter did not count, so the sign-in lockout did not work on SQLite" (Task 0; it did count in the last minutes before UTC midnight).
  - New, created Done: "POST /auth/mfa/disable answered 500 for a wrong password, and on SQLite for the right one too" (Task 2).
  - New, To Do: "The admin step-up password check has no per-user limit" (`services/admin_guardrails_service.py:143`).
  - New, To Do: "A self-service email change to an address another account holds answers 500" (unhandled unique violation; a 409 would tell a signed-in user which addresses are registered, so the answer is a product choice).

- [ ] **Step 1:** Docs and mirrors; `python -m pytest tldw_Server_API/tests/Docs -q`.
- [ ] **Step 2:** Backlog edits; `python Helper_Scripts/ci/check_backlog_task_ids.py`.
- [ ] **Step 3:** Gates: ruff on touched files, `Helper_Scripts/ci/test_quality_triage.py --enforce`, bandit on touched code, `check_shard_coverage.py`, `tests/lint`, `tests/AuthNZ/unit/test_guardrail_sql_audit.py`, `test_backend_detection_guardrail.py`.
- [ ] **Step 4:** Whole `tests/AuthNZ_SQLite`, `tests/AuthNZ`, `tests/AuthNZ_Postgres`, `tests/UserProfile`, `tests/Services`, `tests/Admin` locally (ADR-106: PR CI runs static checks only; the PR body says which runs are the evidence). The whole `tests/AuthNZ_SQLite` run is also the evidence that no test relied on the dead counter.
- [ ] **Step 5:** Commit `docs(authnz): record the password and email-change limits and the enrolment mail (TASK-15641, TASK-15642, TASK-15901)`.

## Decisions taken in this plan (mine; the owner decided the mail and the number 2)

1. The count is written on the request's connection and a wrong password no longer rolls the transaction back, instead of a hook that records after a rollback: SQLite request transactions hold the write lock from `BEGIN`, the count is exact under parallel requests (the identity-write guard holds the user's row on PostgreSQL), and no second connection or tracker bootstrap runs inside a request. No route writes before its password check, so committing a refusal commits only the count.
2. No reset of the count on a correct password: the window ends by itself after 15 minutes.
3. The email-change count is a fixed window that starts at the first change, and the second change starts a 24-hour wait: never more than two changes in any 24 hours.
4. `/auth/mfa/verify` and `/auth/mfa/disable` are included although the task names three routes: they check the same password for the same reason.
5. The admin step-up check is left to a follow-up task.
6. The purge reuses `SESSION_CLEANUP_INTERVAL_HOURS`; no new setting.
7. The counter fix is Task 0 of this PR, not a PR of its own.
8. A taken address stays a 500 in this PR; it gets a follow-up task and no test here.
