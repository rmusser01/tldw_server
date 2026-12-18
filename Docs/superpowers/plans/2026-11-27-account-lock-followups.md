# Account Lock Follow-ups (TASK-15678, TASK-15681) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-27-account-lock-followups.md`

**Goal:** Forgot-password works on fresh and upgraded installs on both backends, so a taken-back owner can set a password; and no sign-in, rehash or bulk profile edit can undo or slip past a take-back.

**Architecture:**
- Reset table: fix the packaged SQLite schema, add SQLite migration 110 that rebuilds the broken table, create the table in the PostgreSQL core ensure list, and add it to the PostgreSQL serving catalog.
- Rehash: `update_user_password_hash` becomes a compare-and-set on the hash the sign-in verified.
- Straddling sign-in: the capped session insert, which already re-reads the lock under the per-user lock, also applies the existing iat rule to the second at which the caller read the account (`credential_checked_at`). Password, MFA and SSO sign-in pass it.
- Bulk route: `UserProfileUpdateService.apply_updates` refuses a caller's own `identity.email` unless the caller says it ran `authorize_own_email_change`; only `ProfileCommandService` does.

**Tech Stack:** FastAPI, SQLite and PostgreSQL through `DatabasePool`, asyncpg, aiosqlite, pytest.

**Spec:** `backlog/tasks/task-15678 - Create-the-password-reset-token-table-correctly-on-fresh-SQLite-and-PostgreSQL-installs.md`, `backlog/tasks/task-15681 - Close-the-take-back-races-left-after-the-account-lock-and-require-the-admin-check-on-the-bulk-profile-route-s-own-email-change.md`, `Docs/ADR/104-account-security-lock.md` (Known limits), `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` section 3.

## Behaviour changes

- Forgot-password and reset-password work on SQLite installs made from the packaged schema and on every PostgreSQL install. SQLite migration 110 drops the rows of the broken table (none could ever be redeemed).
- PostgreSQL where the API runs as a non-owner role refuses to start (`AUTHNZ_CORE_SCHEMA_NOT_READY`) until `password_reset_tokens` exists (owner decision 2).
- A password sign-in that read the account before an unlock or take-back committed answers 401 `Incorrect username or password` and leaves no session; MFA answers 400 `MFA session expired or invalid`; SSO answers 401 `Sign-in expired. Please sign in again.` None of them counts as a failed attempt or writes an audit event.
- The sign-in rehash writes nothing when the stored hash changed after the sign-in verified it.
- `POST /api/v1/admin/users/profile/bulk` skips an administrator's own `identity.email` (multi-user mode) with `{"key": "identity.email", "message": "current_password_required"}` in that user's result; other keys still apply (owner decision 1).

## Owner decisions (2026-11-27)

The owner answered both open questions; the plan already builds the chosen options.

1. **The bulk route and an administrator's own email: always skip it.** `POST /api/v1/admin/users/profile/bulk` skips the caller's own `identity.email` with `current_password_required`, the code `PUT /admin/users/{id}/profile` answers for the same refusal; the administrator uses `PUT /admin/users/{id}` with the step-up or the self-service profile route. The step-up fields are not added to the bulk request. The owner did not choose between `current_password_required` and the reviewer's `own_email_change_not_allowed`, so the code the single-profile route already answers stands.
2. **Owner-migrated PostgreSQL stores refuse to start until the table exists.** `password_reset_tokens` joins the serving startup catalog, with a CHANGELOG "Before upgrading" note, as the lock columns did.

Also decided the same day: the Change summary is waived for this pull request, and sweeping an intruder's Telegram links, agent triggers and scheduled workflows on take-back (TASK-15683) waits for the background-pause pull request.

## Decisions the owner should see

Not blocking; each is one place in the code.

- **A straddling password sign-in answers 401 "Incorrect username or password", also after a plain unlock**, where the password is still right. It reveals nothing about the unlock or take-back; the user signs in again. It counts no failed attempt toward lockout and writes no audit event, only an INFO log with the user id: the password was right, and counting it would let a take-back push the owner toward a lockout.
- **A straddling SSO sign-in answers 401 `{"detail": "Sign-in expired. Please sign in again."}`**, a new text the WebUI (PR 3b) has to treat as "sign in again".
- **The MFA challenge's `issued_at` becomes the second the password step read the account**, not the second it minted the challenge, so a take-back that completes during the password step voids the challenge.
- **The bulk route skips the caller's own `identity.email`, also when the address is unchanged** (Known limits); the other keys of the same request still apply, as for every per-key refusal there.

## Global Constraints

- **Worktree and base.** If PR 3a (`feat/account-lock-backend`) has merged: `git -C /Users/macbook-dev/Documents/GitHub/tldw_server fetch origin dev && git -C /Users/macbook-dev/Documents/GitHub/tldw_server worktree add .claude/worktrees/account-lock-followups -b fix/account-lock-followups origin/dev`. If not: branch from `origin/feat/account-lock-backend` instead and open the PR with that base; run `gh pr edit <this PR> --base dev` before the 3a branch is deleted. Work only there. One PR. Never `git stash`, never `--no-verify`, never arm or mention auto-merge.
- **Re-verify every cited line at branch time.** Anchors were read at `4fcf738fc9` and rechecked at `a49ab17160`. Cite by name when a line moved. The MFA lock test of `test_account_lock_enforcement_sqlite.py` is being rewritten; anchor on nothing in it. `EP` means `tldw_Server_API/app/api/v1/endpoints/auth.py`; other app paths are under `tldw_Server_API/app/`.
- **Migration number.** 110 is the next free SQLite AuthNZ migration on `a49ab17160`. Re-check `git grep -n "Migration(1[01][0-9]" origin/dev -- tldw_Server_API/app/core/AuthNZ/migrations.py` and open PRs; renumber if taken.
- **Tests run one pytest process at a time** through `run_py <id> <files...>`, which means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/alf-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/alf-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/alf-<id>` when the run ends. Every implementer brief carries this rule.
- **Both backends.** Every SQL statement this PR adds or changes has a test that runs on SQLite and on PostgreSQL. Behaviour with no SQL of its own (the bulk route's skip, the HTTP mapping) is tested on SQLite. PostgreSQL tests use `isolated_test_environment` (`tldw_Server_API/tests/AuthNZ/conftest.py`); never build a database by hand. A PostgreSQL test that makes HTTP calls creates and reads its rows through `client.portal.call` on the app's loop, never through `lock_db` (the app's pollers would recreate a pool bound to the test loop; see `_apps_db`, TASK-15684). `test_account_lock_postgres.py` allows no skips: a PostgreSQL step passes only when `-rs` shows its tests passed. Report any skip elsewhere in the PR.
- **SQLite write lock.** A route on `Depends(get_db_transaction)` holds SQLite's write lock for the whole request; writing through another pool connection inside it waits on that lock. Every new write uses the request's connection or runs after the commit. (Login, MFA login and the SSO callback use statement-autocommit connections; none of this PR's writes run inside a request transaction.)
- **Gates that fail CI:**
  - `tests/lint/test_no_raw_sql_in_endpoints.py`: no SQL in `api/v1/endpoints`.
  - Users write guard (`core/AuthNZ/profile_user_fields.py` `RAW_SAFE_USER_UPDATE_FIELDS`): a raw `UPDATE users` may set only raw-safe, non-profile-visible columns. The rehash sets only `password_hash`, which is raw-safe. The guard also refuses DDL through the pool: tests drop tables on a raw `sqlite3` or `asyncpg` connection.
  - PostgreSQL serving catalog (`core/DB_Management/postgres_auth_catalog.py`): a table or column the serving role needs is listed there; literal table names get `# nosec B105 -- canonical table name, not a credential.` as the neighbours do.
  - `tests/lint/test_function_size_ratchet.py`: `auth:login` is 440 of 454, so Tasks 2 and 3 together add at most 14 lines to it. `migrations:get_authnz_migrations` is 442 of 443: the registration is one line. Other touched functions stay under 300.
  - `tests/lint/test_endpoint_monkeypatch_ratchet.py`: no new patch of an endpoint module attribute. Tests patch core classes or modules (`SessionManager`, `MFAService`, `TokenBlacklist`).
  - `tests/lint/test_route_auth_ratchet.py` (no new routes here), `tests/lint/test_noncritical_exception_tuples.py` (no bare `except Exception`).
  - Test quality: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce`. Every HTTP test asserts a body or a database effect; no stub classes injected into the object under test; patch with `monkeypatch.setattr` and plain functions.
  - OpenAPI: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` passes (no schema change is planned).
  - Docs mirror: an edit under `Docs/ADR` or `Docs/API-related` needs `bash Helper_Scripts/refresh_docs_published.sh` and its `Docs/Published` diff in the same commit.
  - Shards: a new test file matches a glob in `.github/workflows/ci.yml`; run `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py`. The one new file here is under `tldw_Server_API/tests/AuthNZ_SQLite`, which is listed.
  - `Helper_Scripts/ci/rls_coverage_baseline.txt` already lists `password_reset_tokens`; nothing to add.
- **Each task** ends with tests that fail before its change and pass after (Task 5 proves its pins by a temporary mutation; a few tests are marked pass-after), then a commit whose message cites `TASK-15678` or `TASK-15681` and ends with the `Co-Authored-By` trailer from the executing session's attribution reminder (second `-m`).
- No new dependency, setting or environment variable. Use loguru; log user ids, never tokens or addresses. Test addresses use `@example.com`.
- **Backlog:** edit only with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd "$PWD" task edit TASK-<ID> ...`, explicit ids; stage with `git add -A backlog/tasks`.
- **Before merge:** the ADR-004 Change summary (no recorded waiver covers this PR: ask the owner); a clean-subagent `/superpowers:requesting-code-review` with its outcome posted on the PR; merge only when CLEAN.

## Review Focus

1. **An install upgraded from a packaged-schema SQLite database, with rows in the old table:** migration 110 rebuilds it, drops the rows, ends with the same indexes as a fresh install, and forgot-password works after. Task 1 `test_migration_110_rebuilds_the_packaged_table_and_drops_its_unredeemable_rows`, `test_forgot_and_reset_password_work_on_a_fresh_sqlite_install`.
2. **PostgreSQL served by a non-owner role without the table:** start refuses with `AUTHNZ_CORE_SCHEMA_NOT_READY` instead of a forgot-password that stores nothing. Task 1 `test_nonowner_serving_refuses_missing_password_reset_tokens`.
3. **A sign-in that read the account after an unlock finished is not refused.** Task 3, the second half of `test_capped_insert_refuses_a_credential_checked_before_a_take_back`; existing `test_admin_unlock_needs_step_up_and_clears_the_lock` signs in after an unlock.
4. **An out-of-date hash nobody changed is still rehashed at sign-in.** Task 2 `test_sign_in_still_rehashes_an_out_of_date_hash`.
5. **An administrator's bulk edit of another user's email, and a self-service email change with the password, still apply.** Task 4 `test_admin_bulk_email_change_of_another_user_still_applies`; existing `test_patch_v1_email_change_requires_the_owners_password`, `test_own_profile_email_edit_records_the_previous_address`.

## Files

Create: `tldw_Server_API/tests/AuthNZ_SQLite/test_password_reset_sqlite.py`.

Modify (app): `tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql`, `core/AuthNZ/migrations.py`, `core/AuthNZ/pg_migrations_extra.py`, `core/DB_Management/postgres_auth_catalog.py`, `services/auth_service.py`, `core/AuthNZ/repos/sessions_repo.py`, `core/AuthNZ/session_manager.py`, `EP`, `core/UserProfiles/update_service.py`, `core/UserProfiles/command_service.py`, `core/UserProfiles/planner.py`, `services/admin_profiles_service.py`.

Modify (tests): `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, `test_account_lock_schema_sqlite.py`, `test_account_lock_enforcement_sqlite.py`, `test_account_unlock_sqlite.py`, `test_account_lock_admin_sqlite.py`, `test_session_cap_sqlite.py`, `test_email_change_sqlite.py`, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `test_postgres_runtime_schema.py`, `tests/AuthNZ/unit/test_auth_service_backend_agnostic.py`, `test_mcp_discovery_migration.py`, `tests/AuthNZ_Federation/test_oidc_login_flow.py`, `tests/UserProfile/test_user_profile_updates.py`, `test_profile_command_service.py`, `test_profile_update_planner.py`.

Modify (docs, Task 6): `Docs/ADR/104-account-security-lock.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `CHANGELOG.md`, `Docs/Published/...`, the two Backlog tasks and one new one.

---

### Task 1: The password-reset token table on both backends (TASK-15678)

**Files:**
- Modify: `tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql:213-222,272`, `core/AuthNZ/migrations.py:392-420` (migration 011), `:6586` (registration), `core/AuthNZ/pg_migrations_extra.py:1116-1132` (after `password_history`), `core/DB_Management/postgres_auth_catalog.py` (`_STARTUP_COLUMNS` `:266`, `_STARTUP_INDEXES` `:310`, `_STARTUP_NOT_NULL`, `_STARTUP_DEFAULTS`, `_STARTUP_GENERATED_IDS` `:342`, `_FOREIGN_KEYS` `:431`, `_INDEX_COLUMNS` `:486`), `services/auth_service.py:253-279` (`store_password_reset_token`), `EP:2701-2705` (comment only)
- Create: `tldw_Server_API/tests/AuthNZ_SQLite/test_password_reset_sqlite.py`
- Test: that file, `tests/AuthNZ/integration/test_account_lock_postgres.py`, `tests/AuthNZ/integration/test_postgres_runtime_schema.py`; update `tests/AuthNZ_SQLite/test_account_unlock_sqlite.py:386-394` (`test_forgot_password_does_not_reveal_the_lock_when_no_reset_token_can_be_stored`), `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py:84-85`, `tests/AuthNZ/unit/test_mcp_discovery_migration.py:41,97`

**Interfaces:**
- Produces: table `password_reset_tokens(id, user_id, token_hash UNIQUE, expires_at, used_at, ip_address, created_at)` on both backends; `migration_110_rebuild_password_reset_tokens(conn: sqlite3.Connection) -> None`; module constant `_PASSWORD_RESET_TOKENS_TABLE_SQL: str` in `migrations.py`; PostgreSQL test helpers in `test_account_lock_postgres.py`, used again by Task 5: `async def _app_owner(username: str, email: str) -> int` (ensures the core tables, creates a verified user with `OWNER_PASSWORD`) and `async def _reset_token_used_at(user_id: int) -> Any`, both run through `client.portal.call`.

**Decisions:**
- The packaged table lacks `token_hash` and `ip_address` (both written by `store_password_reset_token`) and has `token TEXT NOT NULL`; migration 011's `ADD COLUMN token_hash TEXT UNIQUE` raises "Cannot add a UNIQUE column", which 011 suppresses. Fix the root (the packaged schema) and repair existing files with 110; 011 stays as published.
- 110 rebuilds by drop and create, and drops the rows: a row without `token_hash` can never be redeemed (`fetch_password_reset_token_record` looks tokens up by `token_hash`) and a reset link lives one hour. Copying them is code for rows nobody can use.
- 110 rebuilds only when `token_hash` is missing. A table that has it is migration 011's shape and keeps its rows.
- **Indexes, final list.** SQLite: `idx_reset_tokens_hash (token_hash)`, `idx_reset_tokens_user (user_id)`, `idx_password_reset_tokens_expires_at (expires_at)`, plus SQLite's own index for the `UNIQUE` constraint. The packaged schema creates these three, and 110 creates all three with `IF NOT EXISTS` whenever the table exists, so a fresh, a rebuilt and a migrations-only install end identical. PostgreSQL: the `UNIQUE (token_hash)` index and `idx_reset_tokens_user (user_id)`; nothing reads by `expires_at`.
- PostgreSQL gets the table in `_CREATE_AUTHNZ_CORE_TABLES` (the owner ensure that runs on every owner start and in `initialize`), next to `password_history`; that is also the upgrade path for existing PostgreSQL installs.
- PostgreSQL timestamps are `TIMESTAMPTZ`: `apply_password_reset` writes an aware `used_at` (asyncpg cannot encode an aware value into `TIMESTAMP`). `store_password_reset_token` normalizes its naive `expires_at` the way `apply_password_reset` does, or asyncpg would read it as local time.
- The catalog entries mirror `password_history`'s (columns, index, not-null, default, generated id, foreign key).
- Keep forgot-password's 200-and-log handler for a failed store: a locked or unreachable database must still not turn the anonymous answer into a 500 that tells accounts apart. Only its comment changes. The test that pins it breaks the store on purpose from now on.
- ADR lines this task obsoletes (edited in Task 6): the Known limit "Password reset on a fresh install ..."; "(but see the reset-table defect below)"; "(after a take-back only an administrator can set one, see above)"; the take-back section's last paragraph.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/AuthNZ_SQLite/test_password_reset_sqlite.py
"""TASK-15678: the password-reset token table on SQLite: packaged schema, migration 110, forgot and reset."""
SCHEMA_FILE = Path(migrations.__file__).parents[3] / "Databases" / "SQLite" / "Schema" / "sqlite_users.sql"
COLUMNS = {"id", "user_id", "token_hash", "expires_at", "used_at", "ip_address", "created_at"}
INDEXES = {"idx_reset_tokens_hash", "idx_reset_tokens_user", "idx_password_reset_tokens_expires_at"}
PACKAGED_BEFORE = (  # the table and indexes sqlite_users.sql created before TASK-15678
    "CREATE TABLE password_reset_tokens (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, "
    "token TEXT NOT NULL UNIQUE, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP, "
    "expires_at DATETIME NOT NULL, used_at DATETIME);"
    "CREATE INDEX idx_password_reset_tokens_token ON password_reset_tokens(token);"
    "CREATE INDEX idx_password_reset_tokens_expires_at ON password_reset_tokens(expires_at);"
)
FORGOT, RESET = "/api/v1/auth/forgot-password", "/api/v1/auth/reset-password"
NEW_PASSWORD = "N3w-Str0ng-Pass!2026"

def _columns(conn) -> set[str]:
    return {row[1] for row in conn.execute("PRAGMA table_info(password_reset_tokens)")}

def _indexes(conn) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND "
                                           "tbl_name = 'password_reset_tokens' AND name NOT LIKE 'sqlite_autoindex%'")}

def test_packaged_schema_creates_the_reset_table_with_token_hash(tmp_path):
    with sqlite3.connect(tmp_path / "packaged.db") as conn:
        conn.executescript(SCHEMA_FILE.read_text())
        assert (_columns(conn), _indexes(conn)) == (COLUMNS, INDEXES)

def test_migration_110_rebuilds_the_packaged_table_and_drops_its_unredeemable_rows(tmp_path):
    conn = sqlite3.connect(tmp_path / "old.db")
    conn.executescript(PACKAGED_BEFORE)
    conn.execute("INSERT INTO password_reset_tokens (user_id, token, expires_at) VALUES (1, 'old', '2026-01-01')")
    migration_110_rebuild_password_reset_tokens(conn)
    assert (_columns(conn), _indexes(conn)) == (COLUMNS, INDEXES)
    assert conn.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0] == 0
    conn.execute("INSERT INTO password_reset_tokens (user_id, token_hash, expires_at, ip_address) VALUES (1, 'h', '2026-01-01', '127.0.0.1')")

def test_migration_110_keeps_a_table_that_already_has_token_hash(tmp_path):
    # the table from _PASSWORD_RESET_TOKENS_TABLE_SQL with one row -> after 110 the row is still there and
    # _indexes(conn) == INDEXES
def test_migration_110_skips_a_database_without_the_table(tmp_path):
    # empty file: no error, and still no password_reset_tokens table
def test_migration_110_is_registered_last():
    assert migrations.get_authnz_migrations()[-1].version == 110

async def test_forgot_and_reset_password_work_on_a_fresh_sqlite_install(two_user_client, lockable):
    ctx = two_user_client  # built through get_db_pool(): the packaged schema, then every migration; no repair
    forgot = ctx.client.post(FORGOT, json={"email": "bob@example.com"})
    assert forgot.json() == {"message": "If the email exists, a reset link has been sent"}
    token = unlock_token_from(lockable, "bob@example.com")  # reads any token= link
    reset = ctx.client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert reset.json() == {"message": "Password has been reset successfully"}
    assert login(ctx.client, "bob", NEW_PASSWORD)["access_token"]
    assert await (await get_db_pool()).fetchval("SELECT COUNT(*) FROM password_reset_tokens WHERE used_at IS NOT NULL") == 1

async def test_owner_sets_a_new_password_through_forgot_password_after_a_take_back(two_user_client, lockable):
    ctx = two_user_client
    await _set_email(ctx.alice_id, INTRUDER, previous=OWNER)  # from test_account_unlock_sqlite
    assert await clear_lock(ctx.alice_id, take_back=OWNER) is not None  # the password is void now
    ctx.client.post(FORGOT, json={"email": OWNER})
    token = unlock_token_from(lockable, OWNER)
    assert ctx.client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD}).status_code == 200
    assert login(ctx.client, "alice", NEW_PASSWORD)["access_token"]
```

Import `lockable` from `_account_lock_fixtures` with `# noqa: F401 - lockable is a fixture`, as `test_account_unlock_sqlite.py` does. In `test_account_lock_schema_sqlite.py` rename `test_migration_109_is_registered_last` to `test_migration_109_is_registered` and assert `109 in [m.version for m in migrations.get_authnz_migrations()]`.

`test_forgot_password_does_not_reveal_the_lock_when_no_reset_token_can_be_stored` (`test_account_unlock_sqlite.py`) relied on the defect: once Task 1 lands, bob's forgot-password mails a reset link. Make it break the store on purpose: before its three requests, `with sqlite3.connect((await get_db_pool()).db_path) as conn: conn.execute("DROP TABLE password_reset_tokens")`. Keep every assert. Its docstring loses "The packaged schema cannot store a reset token (TASK-15678, not repaired here)" and says the table is dropped so the store fails; it still pins the TASK-15679 rule that forgot-password answers 200 when the store fails.

```python
# tests/AuthNZ/integration/test_account_lock_postgres.py
async def _app_owner(username: str, email: str) -> int:
    """A verified user with OWNER_PASSWORD on the app's pool, core tables ensured. Run with client.portal.call.
    Model: _mfa_user in test_mfa_challenge_started_before_an_unlock_is_refused_pg."""

async def _reset_token_used_at(user_id: int):
    # (await get_db_pool()).fetchval("SELECT used_at FROM password_reset_tokens WHERE user_id = $1", user_id)

async def test_reset_token_table_is_created_by_the_startup_ensure_pg(isolated_test_environment):
    _client, db_name = isolated_test_environment
    pool = await get_db_pool()  # no HTTP in this test, as test_lock_columns_exist_and_are_timestamptz_pg
    # an install from before TASK-15678: DROP TABLE IF EXISTS password_reset_tokens on a raw asyncpg
    # connection (get_pg_env, as lock_db's age() does); the pool's write guard refuses DDL
    assert await ensure_authnz_core_tables_pg(pool)
    rows = await pool.fetch("SELECT column_name, data_type FROM information_schema.columns "
                            "WHERE table_schema = 'public' AND table_name = 'password_reset_tokens'")
    tz = "timestamp with time zone"
    assert {r["column_name"]: r["data_type"] for r in rows} == {
        "id": "integer", "user_id": "integer", "token_hash": "text", "expires_at": tz,
        "used_at": tz, "ip_address": "text", "created_at": tz}

async def test_forgot_and_reset_password_work_on_postgres_pg(isolated_test_environment, lockable):
    client, _db_name = isolated_test_environment
    user_id = client.portal.call(_app_owner, "reset-pg", "reset-pg@example.com")
    # forgot, unlock_token_from(lockable, "reset-pg@example.com"), reset: the asserts of the SQLite test
    assert login(client, "reset-pg", NEW_PASSWORD)["access_token"]
    assert client.portal.call(_reset_token_used_at, user_id) is not None

# tests/AuthNZ/integration/test_postgres_runtime_schema.py (after test_nonowner_serving_refuses_missing_users_security_locked_at)
async def test_nonowner_serving_refuses_missing_password_reset_tokens(migrated_startup):
    owner, runtime_dir, env, _ids = migrated_startup
    async with unmanaged_authnz_pg_connection(owner.config.pg_database) as conn:
        await conn.execute("DROP TABLE public.password_reset_tokens")
    before = _startup_snapshot(owner)
    assert _run_runtime(runtime_dir, env, _STARTUP_SCRIPT) == {"complete": False, "error": "AUTHNZ_CORE_SCHEMA_NOT_READY"}
    assert _startup_snapshot(owner) == before
```

The PostgreSQL module imports the `lockable` fixture and `unlock_token_from` from `_account_lock_fixtures` and `login` from `_sessions_http_fixtures`. Update the pins: `test_mcp_discovery_migration.py:41` becomes `versions[-10:] == [101, ..., 110]`, `:97` `== 110`.

- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_password_reset_sqlite.py`, then `run_py t1pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`. Expected: the new SQLite file errors at collection (`ImportError: migration_110_rebuild_password_reset_tokens`); on PostgreSQL the ensure test finds no columns and the HTTP test fails in `unlock_token_from` with `RuntimeError: coroutine raised StopIteration` (no mail, because the store failed). `test_nonowner_serving_refuses_missing_password_reset_tokens` and the rewritten forgot-password test are pass-after: before Task 1 the first has no table to drop, the second still passes on the defect.
- [ ] **Step 3: Implement.**
  - `sqlite_users.sql`: the table becomes migration 011's shape (`id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, token_hash TEXT UNIQUE, expires_at TIMESTAMP NOT NULL, used_at TIMESTAMP, ip_address TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE`). The index line `idx_password_reset_tokens_token ON password_reset_tokens(token)` becomes `idx_reset_tokens_hash ON password_reset_tokens(token_hash)` (a missing column there would abort the whole script); add `CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON password_reset_tokens(user_id);`; keep the `expires_at` index.
  - `migrations.py`: move 011's `CREATE TABLE IF NOT EXISTS password_reset_tokens (...)` text, unchanged, into `_PASSWORD_RESET_TOKENS_TABLE_SQL`, used by 011 and 110. Register `Migration(110, "Rebuild password_reset_tokens with token_hash", migration_110_rebuild_password_reset_tokens),` on one line. Body of 110, placed above `migration_109_add_account_lock_columns`:

```python
if not _sqlite_table_exists(conn, "password_reset_tokens"):
    logger.info("Migration 110: password_reset_tokens table not present; skipping")
    return
if "token_hash" not in {str(row[1]) for row in conn.execute("PRAGMA table_info(password_reset_tokens)")}:
    dropped = conn.execute("SELECT COUNT(*) FROM password_reset_tokens").fetchone()[0]
    conn.execute("DROP TABLE password_reset_tokens")
    conn.execute(_PASSWORD_RESET_TOKENS_TABLE_SQL)
    logger.info("Migration 110: rebuilt password_reset_tokens; dropped {} row(s) without token_hash", dropped)
conn.execute("CREATE INDEX IF NOT EXISTS idx_reset_tokens_hash ON password_reset_tokens(token_hash)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON password_reset_tokens(user_id)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_expires_at ON password_reset_tokens(expires_at)")
```

  - `pg_migrations_extra.py`, two entries after the `password_history` index:
    `CREATE TABLE IF NOT EXISTS password_reset_tokens (id SERIAL PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE, token_hash TEXT UNIQUE, expires_at TIMESTAMPTZ NOT NULL, used_at TIMESTAMPTZ, ip_address TEXT, created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP)` and `CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON password_reset_tokens(user_id)`.
  - Catalog: `_STARTUP_COLUMNS["password_reset_tokens"] = {"id", "user_id", "token_hash", "expires_at", "used_at", "ip_address", "created_at"}`; `_STARTUP_INDEXES["idx_reset_tokens_user"] = "password_reset_tokens"` and `_INDEX_COLUMNS["idx_reset_tokens_user"] = ("user_id",)`; `_STARTUP_NOT_NULL["password_reset_tokens"] = {"user_id", "expires_at"}`; `_STARTUP_DEFAULTS["password_reset_tokens"] = {"created_at": ("CURRENT_TIMESTAMP", "now()")}`; add the table to `_STARTUP_GENERATED_IDS`; `_FOREIGN_KEYS["password_reset_tokens"] = {(("user_id",), "users", ("id",), "c")}`. All column names already pass `_column_type_allowed`.
  - `store_password_reset_token`: `expires_at = _normalize_datetime_for_backend(expires_at, backend=_versioned_user_gateway(db).backend)` before the insert, as `apply_password_reset` does.
  - `EP` forgot-password comment: drop "; the table defect that causes it on fresh installs is TASK-15678".
  - If the PostgreSQL HTTP test fails past the table (this is the first real PostgreSQL run of reset-password), fix it in this task and name the fix in the commit.
- [ ] **Step 4: Run, expect PASS.** `run_py t1 tldw_Server_API/tests/AuthNZ_SQLite/test_password_reset_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_enforcement_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_mcp_discovery_migration.py tldw_Server_API/tests/AuthNZ/unit/test_auth_service_backend_agnostic.py tldw_Server_API/tests/AuthNZ/unit/test_pg_migrations_authnz_core.py tldw_Server_API/tests/AuthNZ/integration/test_forgot_password_flow_integration.py tldw_Server_API/tests/Services/test_startup_auth.py tldw_Server_API/tests/lint/test_function_size_ratchet.py`, then `run_py t1pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_postgres_runtime_schema.py`. Expected: all pass, none skipped in the lock file.
- [ ] **Step 5: Commit** `fix(authnz): create password_reset_tokens correctly on fresh SQLite and PostgreSQL installs (TASK-15678)`.

### Task 2: The sign-in rehash writes only over the hash it verified (TASK-15681 AC 1)

**Files:**
- Modify: `services/auth_service.py:177-188` (`update_user_password_hash`), `EP:1856-1859`
- Test: `tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py` (both backends through `lock_db`), `tests/AuthNZ/integration/test_account_lock_postgres.py` (import list), `tests/AuthNZ_SQLite/test_account_lock_enforcement_sqlite.py`, update `tests/AuthNZ/unit/test_auth_service_backend_agnostic.py:169-183,255-273`

**Interfaces:**
- Produces: `async def update_user_password_hash(db: Any, user_id: int, new_hash: str, *, verified_hash: str) -> None`. SQL `UPDATE users SET password_hash = $1 WHERE id = $2 AND password_hash = $3`, params `(new_hash, user_id, verified_hash)`; the SQLite adapter runs it as `UPDATE users SET password_hash = ? WHERE id = ? AND password_hash = ?`. Writes nothing when the stored hash differs.

**Decisions:**
- No return value and no new refusal in login: when the compare-and-set loses because of a take-back, Task 3 refuses the session; refusing here as well would also fail one of two concurrent correct sign-ins.
- ADR line removed in Task 6: "Password sign-in checks the lock after it verified the password, then rewrites an out-of-date password hash ...".

- [ ] **Step 1: Write the failing tests.**

```python
# test_account_lock_schema_sqlite.py; add both names to the import list of test_account_lock_postgres.py
async def test_sign_in_rehash_keeps_a_password_a_take_back_voided(lock_db) -> None:
    verified = (await _row(lock_db))["password_hash"]  # what the sign-in checked
    await _move_email(lock_db, NEW)
    assert await clear_lock(lock_db.user_id, take_back=OLD) is not None  # replaces the password
    async with lock_db.pool.acquire_statement_autocommit() as db:  # the sign-in's connection
        await update_user_password_hash(db, lock_db.user_id, hash_password(OWNER_PASSWORD), verified_hash=verified)
    assert await _password_verifies(lock_db) is False

async def test_sign_in_rehash_writes_while_the_hash_is_unchanged(lock_db) -> None:
    verified, rehashed = (await _row(lock_db))["password_hash"], hash_password(OWNER_PASSWORD)
    async with lock_db.pool.acquire_statement_autocommit() as db:
        await update_user_password_hash(db, lock_db.user_id, rehashed, verified_hash=verified)
    assert (await _row(lock_db))["password_hash"] == rehashed

# test_account_lock_enforcement_sqlite.py (imports: from argon2 import PasswordHasher; get_settings from
# core.AuthNZ.settings): the route passes the hash it verified
async def test_sign_in_still_rehashes_an_out_of_date_hash(two_user_client) -> None:
    ctx, s = two_user_client, get_settings()
    old = PasswordHasher(time_cost=s.ARGON2_TIME_COST + 1, memory_cost=s.ARGON2_MEMORY_COST,
                         parallelism=s.ARGON2_PARALLELISM).hash(ctx.password)
    await (await get_db_pool()).execute("UPDATE users SET password_hash = ? WHERE id = ?", old, ctx.alice_id)
    assert login(ctx.client, "alice", ctx.password)["access_token"]
    stored = await _password_hash(ctx.alice_id)
    assert stored != old and get_password_service().verify_password(ctx.password, stored) == (True, False)
```

The two unit tests in `test_auth_service_backend_agnostic.py` call `update_user_password_hash(db, 42, "new-hash", verified_hash="old-hash")` and assert `db.calls == [("UPDATE users SET password_hash = ? WHERE id = ? AND password_hash = ?", ("new-hash", 42, "old-hash"))]`.

- [ ] **Step 2: Run, expect FAIL.** `run_py t2 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_auth_service_backend_agnostic.py`. Expected: `TypeError: ... unexpected keyword argument 'verified_hash'`. (`test_sign_in_still_rehashes_an_out_of_date_hash` is pass-after: it guards the wiring.)
- [ ] **Step 3: Implement** the signature and SQL above; login passes `verified_hash=user['password_hash']`, the hash it just verified (the TEST_MODE re-verify checks the same value).
- [ ] **Step 4: Run, expect PASS.** `run_py t2 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_enforcement_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_auth_service_backend_agnostic.py tldw_Server_API/tests/AuthNZ_Unit/test_auth_login_sqlite_connection_scope.py tldw_Server_API/tests/lint/test_function_size_ratchet.py`, then `run_py t2pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`.
- [ ] **Step 5: Commit** `fix(authnz): the sign-in rehash writes only over the hash it verified (TASK-15681)`.

### Task 3: No session for a sign-in that read the account before an unlock or take-back (TASK-15681 AC 2)

**Files:**
- Modify: `core/AuthNZ/repos/sessions_repo.py:119-251` (`create_session_record_with_cap`), `core/AuthNZ/session_manager.py:1091-1167` (`create_session`), `EP` `_issue_multi_user_tokens` (`:434`), `federation_callback` (`:685`, `:722-730`), `login` (`:1700`, `:1910`, `:1939-1947`, `:2020-2024`), `mfa_login` (`:3734-3741`)
- Test: `tests/AuthNZ_SQLite/_account_lock_fixtures.py`, `test_account_lock_schema_sqlite.py` (both backends), `test_account_lock_postgres.py` (import list), `test_account_lock_enforcement_sqlite.py`, `tests/AuthNZ_Federation/test_oidc_login_flow.py`; update `tests/AuthNZ_SQLite/test_session_cap_sqlite.py:257` (its direct call of `auth._issue_multi_user_tokens` passes `credential_checked_at=None`)

**Interfaces:**
- Produces:
  - `AuthnzSessionsRepo.create_session_record_with_cap(*, ..., max_live_sessions: int, credential_checked_at: int | None = None) -> tuple[int, list[dict[str, Any]]]`. Raises `AccountSecurityLockedError` (locked) or `StaleCredentialError` (when `credential_checked_at` is before `credentials_valid_after`), with nothing written.
  - `SessionManager.create_session(..., alert_new_sign_in: bool = False, credential_checked_at: int | None = None) -> dict[str, Any]`, passed straight through; both errors propagate unwrapped (neither is in `_SESSION_MANAGER_NONCRITICAL_EXCEPTIONS`).
  - `_issue_multi_user_tokens(*, request, db, user, jwt_service, session_manager, settings, credential_checked_at: int | None) -> TokenResponse` (required keyword, no default).
  - Test helper `take_back_before_the_next_session(monkeypatch, user_id: int, address: str) -> list` in `_account_lock_fixtures.py`: wraps `SessionManager.create_session` so the first call runs `clear_lock(user_id, take_back=address)` and appends its result, then calls the real method. The model is `_owner_takes_back_first` in `test_account_unlock_sqlite.py:236-246`.

**Decisions:**
- The check is the existing rule, `assert_account_not_locked(state, token_iat=credential_checked_at)`, where `credential_checked_at` is `int(time.time())` taken just before the caller reads the user row it checks the credential against. Every unlock and take-back sets `credentials_valid_after` to a whole second after its lock second, and a sign-in that read the row before that lock was written read it in that second or earlier, so it is refused. A sign-in that read the row after the unlock passes. Rejected: comparing the stored `credentials_valid_after` value with the one the caller read; it is clock-free, but the MFA challenge would have to carry a backend-typed timestamp through the cache, and the iat rule already governs every other credential.
- Where: inside the capped insert's own transaction, right where it reads the lock today, after the per-user advisory lock. PostgreSQL: `SELECT security_locked_at, credentials_valid_after FROM users WHERE id = $1 FOR SHARE` (`fetchrow`; `FOR SHARE` waits for an uncommitted lock or unlock). SQLite: `SELECT security_locked_at, credentials_valid_after FROM users WHERE id = ?` inside `BEGIN IMMEDIATE`. Then, when a row came back, `assert_account_not_locked({"security_locked_at": row[0], "credentials_valid_after": row[1]}, token_iat=credential_checked_at)`. Import `assert_account_not_locked` inside the method (`account_lock` imports the repos; `session_manager` imports it the same way); `StaleCredentialError` comes from `account_lock_errors` at module level. The method's `except AccountSecurityLockedError: raise` gains a sibling `except StaleCredentialError:` that logs `logger.info("Session for user {} refused: the sign-in read the account before its last unlock or take-back", user_id)` and re-raises: one log line for all three routes.
- The refusal counts no failed attempt toward lockout and writes no audit event (the routes raise before `record_auth_failure` and the login audit): the password was right, and counting it would let a take-back push the owner toward a lockout.
- Which sign-ins pass it:
  - Password sign-in: yes. `credential_checked_at` is taken before `fetch_user_by_login_identifier`.
  - MFA sign-in: yes, with the challenge's `issued_at`. The password step now sets `issued_at = credential_checked_at` instead of a fresh `int(time.time())` (`EP:1910`): today a take-back that completes during the password step yields a challenge minted after it, which passes `mfa_login`'s existing iat check. A legacy challenge without `issued_at` passes `None` (no time check), as `mfa_login` already treats it.
  - SSO: yes. A take-back drops the intruder's SSO links, but a callback that resolved such a link before the drop would otherwise get its session after it. `credential_checked_at` is taken before `resolve_user_for_login`.
  - Magic link: no. A take-back always leaves the account on its previous address, and `verify_magic_link` re-checks the link's email after it creates the session and revokes the session on a mismatch (`EP:3334-3336`); a link to that address was mailed to the owner. The unlock link creates its session after its own `clear_lock`.
- HTTP answers (each route already maps a stale credential its own way): login 401 `{"detail": "Incorrect username or password"}` with `WWW-Authenticate: Bearer`; MFA 400 `{"detail": "MFA session expired or invalid"}` (its existing stale-challenge answer); SSO 401 `{"detail": "Sign-in expired. Please sign in again."}`. Login: an `except StaleCredentialError` clause between `except HTTPException` and `except _AUTH_NONCRITICAL_EXCEPTIONS` (`StaleCredentialError` is an `InvalidTokenError`, which the tuple contains). MFA and SSO: a `try/except StaleCredentialError` around their `_issue_multi_user_tokens` call.
- ADR lines in Task 6: remove "A password sign-in that verified just before a take-back can create its session ..."; rewrite the "capped session insert" bullet and the clock-skew limit.

- [ ] **Step 1: Write the failing tests**, and the test helper `take_back_before_the_next_session` (Interfaces).

```python
# test_account_lock_schema_sqlite.py (add `import time`; StaleCredentialError from account_lock);
# add the name to test_account_lock_postgres.py's import list
async def _capped_session(db, tag: str, *, checked_at: int) -> int:
    # _session's arguments, through create_session_record_with_cap(..., max_live_sessions=4, credential_checked_at=checked_at)

async def test_capped_insert_refuses_a_credential_checked_before_a_take_back(lock_db) -> None:
    checked_at = int(time.time())  # the sign-in reads the account
    await _move_email(lock_db, NEW)
    valid_after = await clear_lock(lock_db.user_id, take_back=OLD)
    assert valid_after is not None
    with pytest.raises(StaleCredentialError):
        await _capped_session(lock_db, "straddled", checked_at=checked_at)
    assert await _live_session_count(lock_db) == 0
    # a sign-in that read the account in the take-back's valid_after second: no wall clock involved
    await _capped_session(lock_db, "after", checked_at=int(valid_after.timestamp()))
    assert await _live_session_count(lock_db) == 1

# test_account_lock_enforcement_sqlite.py
async def test_password_sign_in_that_read_the_account_before_a_take_back_gets_no_session(two_user_client, monkeypatch):
    ctx = two_user_client
    async with (await get_db_pool()).transaction() as conn:  # alice@example.com becomes the previous address
        await update_user_email(conn, backend="sqlite", user_id=ctx.alice_id, email="alice-new@example.com")
    took_back = take_back_before_the_next_session(monkeypatch, ctx.alice_id, "alice@example.com")
    response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == {"detail": "Incorrect username or password"}
    assert await _live_sessions(ctx.alice_id) == []

async def test_mfa_sign_in_whose_second_step_straddles_a_take_back_gets_no_session(tmp_path, monkeypatch):
    # model: test_mfa_login_http_sqlite (test_mfa_login_sqlite.py) for the app and the two requests
    pool, user_id, secret = await _mfa_user(tmp_path, monkeypatch)
    # update_user_email(... email="mfa-new@example.com"): "mfa-user@example.com" is the previous address
    # /auth/login -> 202; then take_back_before_the_next_session(monkeypatch, user_id, "mfa-user@example.com");
    # /auth/mfa/login with pyotp.TOTP(secret).now()
    assert took_back[0] is not None
    assert response.status_code == 400 and response.json() == {"detail": "MFA session expired or invalid"}
    assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id) == []

async def test_mfa_challenge_from_a_password_step_that_straddled_a_take_back_is_refused(tmp_path, monkeypatch):
    # as above, but the take-back runs inside the password step: wrap MFAService.get_user_mfa_status so its first
    # call runs clear_lock(user_id, take_back="mfa-user@example.com") and then the real method.
    assert challenge.status_code == 202  # the password step verified before the take-back
    assert took_back[0] is not None
    assert response.status_code == 400 and response.json() == {"detail": "MFA session expired or invalid"}
    assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id) == []

# tests/AuthNZ_Federation/test_oidc_login_flow.py (model: test_federation_callback_refuses_a_locked_account_before_linking_it)
def test_federation_callback_that_resolved_before_a_take_back_gets_no_session(federation_client, monkeypatch):
    # seed alice@example.com, then update_user_email to new@example.com; provider with allow_email_account_linking;
    # claims {"sub": "external-subject-123", "email": "new@example.com"}; take_back_before_the_next_session(...,
    # "alice@example.com")
    assert response.status_code == 401 and response.json() == {"detail": "Sign-in expired. Please sign in again."}
    assert asyncio.run(_live_sessions()) == [] and asyncio.run(_links()) == []  # the take-back dropped the new link
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t3 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_schema_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_enforcement_sqlite.py tldw_Server_API/tests/AuthNZ_Federation/test_oidc_login_flow.py`. Expected: `TypeError` on `credential_checked_at` for the repo test, and 200 with a live session for the four route tests.
- [ ] **Step 3: Implement** the signatures, SQL, log and answers in Interfaces and Decisions; pass `credential_checked_at=None` in `test_session_cap_sqlite.py`'s direct call. Login grows by at most 8 lines (budget with Task 2: 14).
- [ ] **Step 4: Run, expect PASS.** `run_py t3` on the Step 2 files plus `tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_mfa_login_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_session_cap_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_session_cap_http_sqlite.py tldw_Server_API/tests/AuthNZ/unit/test_auth_endpoints_extended.py tldw_Server_API/tests/lint/test_function_size_ratchet.py tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py`; then `run_py t3pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_authnz_sessions_repo_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py`.
- [ ] **Step 5: Commit** `fix(authnz): no session for a sign-in that read the account before an unlock or take-back (TASK-15681)`.

### Task 4: The bulk profile route cannot change the caller's own email (TASK-15681 AC 3)

**Files:**
- Modify: `core/UserProfiles/update_service.py:128-137,283-296` (`apply_updates`), `:311` (`_apply_key_update`; the `identity.email` branch is `:323-341`), `core/UserProfiles/command_service.py:164-172` (`executor_kwargs`), `core/UserProfiles/planner.py:31-39`, `services/admin_profiles_service.py:935-947,965-977`
- Test: `tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py`, `tests/UserProfile/test_user_profile_updates.py`; update `tests/UserProfile/test_user_profile_updates.py:224-231` (pass `own_email_authorized=True`), `tests/AuthNZ_SQLite/test_email_change_sqlite.py:123` (`test_own_profile_email_edit_records_the_previous_address` stands in for the command path: pass `own_email_authorized=True`), `test_profile_command_service.py:644-654` (add `"own_email_authorized": True`), `test_profile_update_planner.py:79-101` (stub takes and records `own_email_authorized`) and `:122-131` (the exact-dict assert gains `"own_email_authorized": True`)

**Interfaces:**
- Produces: `UserProfileUpdateService.apply_updates(*, user_id: int, updates, roles: set[str], dry_run: bool, db_conn, updated_by: int | None, scope: ProfileUpdateScope | None = None, own_email_authorized: bool = False) -> UpdateResult`, which passes it to `_apply_key_update(..., own_email_authorized: bool = False)` (a default, so `test_invalid_identity_email_log_excludes_validation_details`, which calls `_apply_key_update` directly, is unchanged: its invalid value is refused before the new check). An `identity.email` entry with `updated_by == user_id` and `own_email_authorized` false is skipped as `{"key": "identity.email", "message": "current_password_required"}`, in a dry run too, and nothing is written for it.

**Decisions:**
- Where: in the executor, `_apply_key_update`'s `identity.email` branch, after the value is validated and before the `dry_run` test (`raise ValueError("current_password_required")`, which `apply_updates` turns into the skip). Every caller of `apply_updates` passes through it and the default denies, so a future caller cannot skip it. The rejected place, `bulk_update_user_profiles` alone, leaves the next caller open.
- Who passes `own_email_authorized=True`: `ProfileCommandService.apply` in `executor_kwargs` (its `_own_email_change_refusal` ran and returned None just above), and `ProfileUpdatePlanner.plan` (a preview for that same command, which runs the check before it writes; without it the preflight would skip and change today's answers). The bulk service passes `own_email_authorized=is_single_user_mode()` (`core.AuthNZ.settings`), computed once before its loop: `authorize_own_email_change` asks no password in single-user mode, so that mode keeps today's behaviour.
- The answer matches `PUT /admin/users/{id}/profile` without `current_password` (403 `current_password_required`) in the bulk route's own form: HTTP 200, that user's `skipped` entry, the other keys applied, as the route treats every per-key refusal. Q1 covers allowing it with the step-up instead.
- An unchanged address is skipped too, where the command path accepts it. Telling them apart needs the stored address read on the request's connection, and the bulk preview runs `apply_updates` on the pool, not on a transaction; a pool read would take a second PostgreSQL slot. That is more than a few lines, so it is a known limit.
- ADR line removed in Task 6: "The bulk profile route also lets an administrator change their own email ...". The limit about administrator routes changing other users' emails without the identity-write guard stays.

- [ ] **Step 1: Write the failing tests.**

```python
# test_account_lock_admin_sqlite.py
BULK = "/api/v1/admin/users/profile/bulk"

@pytest.mark.parametrize("dry_run", [False, True], ids=["apply", "preview"])
async def test_admin_changing_their_own_email_in_bulk_is_skipped(admin_client, dry_run) -> None:
    ctx = admin_client
    body = {"user_ids": [ctx.bob_id], "dry_run": dry_run,
            "updates": [{"key": "identity.email", "value": "new-admin@example.com"}]}
    result = ctx.client.post(BULK, json=body, headers=_admin_headers(ctx)).json()["results"][0]
    assert result["applied"] == []
    assert result["skipped"] == [{"key": "identity.email", "message": "current_password_required"}]
    assert (await _row(ctx.bob_id))["email"] == "bob@example.com"

async def test_admin_bulk_email_change_of_another_user_still_applies(admin_client) -> None:
    # user_ids=[alice] -> results[0]["applied"] == ["identity.email"] and the stored email is the new one

# test_user_profile_updates.py
async def test_own_identity_email_is_skipped_without_the_callers_authorization(monkeypatch) -> None:
    # _update_own_email patched to record calls (as the pydantic test does); apply_updates(user_id=7, updated_by=7,
    # updates=(("identity.email", "new@example.com"),), dry_run=False, ...) without own_email_authorized
    assert result.applied == [] and result.skipped == [{"key": "identity.email", "message": "current_password_required"}]
    assert updates == []
```

- [ ] **Step 2: Run, expect FAIL.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py tldw_Server_API/tests/UserProfile/test_user_profile_updates.py`. Expected: the own-email bulk case shows `applied == ["identity.email"]` and the new email stored; the unit test sees the write. (`test_admin_bulk_email_change_of_another_user_still_applies` is pass-after.)
- [ ] **Step 3: Implement** as in Interfaces and Decisions; update the pinned tests listed under Files.
- [ ] **Step 4: Run, expect PASS.** `run_py t4 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_admin_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_email_change_sqlite.py tldw_Server_API/tests/UserProfile tldw_Server_API/tests/AuthNZ/unit/test_user_profile_command_backend_selection.py`, then `run_py t4pg tldw_Server_API/tests/AuthNZ_Postgres/test_profile_update_pool_capacity_pg.py`.
- [ ] **Step 5: Commit** `fix(admin): the bulk profile route cannot change the caller's own email (TASK-15681)`.

### Task 5: Pin reset-password's inline revoke and the guard-before-credential order on PostgreSQL (TASK-15681 AC 4, 5)

**Files:**
- Test: `tests/AuthNZ/integration/test_account_lock_postgres.py` only. No app change.

**Interfaces:**
- Consumes: Task 1's PostgreSQL table and its helpers `_app_owner(username, email)` and `_reset_token_used_at(user_id)`; `store_password_reset_token`, `get_jwt_service().create_password_reset_token`, `login`, `bearer`, `get_pg_env`.

**Decisions:**
- AC 4 pins the inline revoke by its observable consequence: a revoke that fails inside the request rolls the reset back. Were PostgreSQL to defer the revoke like SQLite, the reset would commit first. (Counting sessions after a successful request cannot tell the two apart: `TestClient` returns only after the dependency teardown that runs the after-commit hooks.)
- AC 5 pins the order by behaviour, not by spying. Another connection holds an uncommitted change to the user's row, the way a take-back does; the request blocks on the guard's `FOR NO KEY UPDATE`; then the change commits. Guard first: the request reads the changed credential and refuses. Credential first: it read the old one before it blocked and succeeds.
- The wait: a third connection, `watcher`, in autocommit, polls `SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE $1 = ANY(pg_blocking_pids(pid)))` with `blocker.get_server_pid()`. A separate autocommit connection, because PostgreSQL snapshots `pg_stat_activity` for the rest of a transaction, so polls inside the blocker's transaction would keep returning their first answer. The blocker's pid, because any other lock wait (an advisory lock of a background poller) would otherwise release the commit early and let the Step 3 mutations pass vacuously. Timeout 10 s.
- What each route reads after the guard: change-password the password hash, the self-service email change (`PATCH /api/v1/users/me/profile`, the shared `authorize_own_email_change`) the password hash, reset-password the user row whose email the token must match (its token record is read before the guard by design; a take-back does not touch it).

- [ ] **Step 1: Write the tests.**

```python
TAKEN_BACK_PASSWORD, NEW_PASSWORD = "Taken-Back-Pass-2026!", "N3w-Str0ng-Pass!2026"

async def _stored_reset_token(user_id: int, email: str) -> str:
    """A reset token and its row, as forgot-password stores them (run with client.portal.call)."""

async def _until_blocked_by(watcher, blocker_pid: int) -> None:
    # poll SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE $1 = ANY(pg_blocking_pids(pid))) on `watcher`
    # every 50 ms for up to 10 s; raise AssertionError("the request never waited on the users row") on timeout

@pytest.mark.asyncio
async def test_reset_password_revokes_inside_the_request_so_a_failed_revoke_rolls_it_back_pg(
    isolated_test_environment, monkeypatch
) -> None:
    client, _db_name = isolated_test_environment
    user_id = client.portal.call(_app_owner, "reset-owner", "reset-owner@example.com")
    token = client.portal.call(_stored_reset_token, user_id, "reset-owner@example.com")

    async def _revoke_fails(self, *args, **kwargs):
        raise DatabaseError("revoke failed (test)")

    monkeypatch.setattr(TokenBlacklist, "revoke_all_user_tokens", _revoke_fails)
    response = client.post("/api/v1/auth/reset-password", json={"token": token, "new_password": NEW_PASSWORD})
    assert response.status_code == 500 and response.json() == {"detail": "Failed to reset password"}
    assert client.portal.call(_reset_token_used_at, user_id) is None
    # and, read on the app loop the same way, the stored hash still verifies OWNER_PASSWORD

@pytest.mark.parametrize("route", ["change-password", "reset-password", "email-change"])
@pytest.mark.asyncio
async def test_identity_write_reads_the_credential_only_after_the_lock_guard_pg(isolated_test_environment, route):
    client, db_name = isolated_test_environment
    # arrange per route (table below): user_id = client.portal.call(_app_owner, route, f"{route}@example.com"), then:
    pg = get_pg_env()
    blocker = await asyncpg.connect(host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=db_name)
    watcher = await asyncpg.connect(host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=db_name)
    request = None
    try:
        tx = blocker.transaction()
        await tx.start()
        await blocker.execute(change_sql, change_value, user_id)
        request = asyncio.create_task(asyncio.to_thread(send))
        await _until_blocked_by(watcher, blocker.get_server_pid())
        await tx.commit()
        response = await asyncio.wait_for(request, 30)
    finally:
        await blocker.close()  # rolls back an open transaction, which releases a waiting request
        await watcher.close()
        if request is not None:  # never leave the request's thread using the client during teardown
            await asyncio.gather(asyncio.wait_for(request, 30), return_exceptions=True)
    # assert the refusal and the stored state in the table below
```

| `route` | request (`send`) | uncommitted change | refusal | stored afterwards |
| --- | --- | --- | --- | --- |
| `change-password` | `POST /api/v1/users/change-password` `{"current_password": OWNER_PASSWORD, "new_password": NEW_PASSWORD}`, owner's bearer | `UPDATE users SET password_hash = $1 WHERE id = $2`, hash of `TAKEN_BACK_PASSWORD` | 401 `{"detail": "Current password is incorrect"}` | hash verifies `TAKEN_BACK_PASSWORD` |
| `email-change` | `PATCH /api/v1/users/me/profile` `{"updates": [{"key": "identity.email", "value": "third@example.com"}], "current_password": OWNER_PASSWORD}`, owner's bearer | the same | 403, `error_code == "current_password_invalid"` | email unchanged |
| `reset-password` | `POST /api/v1/auth/reset-password` with a stored token | `UPDATE users SET email = $1 WHERE id = $2`, `restored@example.com` | 400 `{"detail": "Invalid or expired reset token"}` | hash verifies `OWNER_PASSWORD` |

The owner signs in (`login(client, route, OWNER_PASSWORD)`) before the blocker starts; stored values are read through `client.portal.call`.

- [ ] **Step 2: Run, expect PASS.** `run_py t5pg tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py`. Expected: the four new cases pass, none skipped.
- [ ] **Step 3: Prove each pin fails without what it pins**, one mutation at a time, reverting each before the next (`git diff --stat` empty afterwards): (a) `EP` reset-password `if is_pg or not defer_until_after_commit(...)` → `if not defer_until_after_commit(...)`: the AC 4 test fails (the reset commits, so the hash changed; the client may also raise the revoke's error); (b) move `assert_identity_write_allowed` below `_fetch_password_hash_for_user` in `api/v1/endpoints/users.py` `change_password`: `change-password` fails with 200; (c) move it below `fetch_email_and_password_hash` in `core/AuthNZ/email_change.py`: `email-change` fails with 200; (d) move it below `fetch_active_user_by_id` in `EP` reset-password: `reset-password` fails with 200. Record the four results in the commit body.
- [ ] **Step 4: Commit** `test(authnz): pin reset-password's inline revoke and the guard-before-credential order on PostgreSQL (TASK-15681)`.

### Task 6: Delete the test-only repair, update the records, verify, open the PR (TASK-15678 AC 4, TASK-15681 AC 6)

**Files:**
- Modify: `tests/AuthNZ_SQLite/_account_lock_fixtures.py` (delete `repair_reset_tokens_table` and its `sqlite3` import if unused), `test_account_lock_enforcement_sqlite.py` (its import and the call in `_reset_token`), `test_account_unlock_sqlite.py` (its import and the calls in `test_forgot_password_on_a_locked_account_mails_the_unlock_link_not_a_reset_link` and `test_anonymous_answers_do_not_reveal_the_lock`); the docs listed in Files; `backlog/tasks/`

- [ ] **Step 1: Delete `repair_reset_tokens_table`** and its three calls and two imports. `git grep -n repair_reset_tokens_table -- tldw_Server_API` prints nothing. `run_py t6 tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_enforcement_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py`: all pass. Commit `test(authnz): drop the reset-table repair helper (TASK-15678)`.
- [ ] **Step 2: File the follow-up** for the limit TASK-15681 does not close (its ADR line names TASK-15681): `task create "A take-back ends tokens without a session row only to the second" --id TASK-<NEW> -l authnz,security -d "<the ADR limit's text>" --ac "A virtual-key or impersonation token minted in the same second as a take-back's credentials_valid_after, by a request that passed its lock check before the take-back's fresh lock, is refused"`. Take the next free id after `git ls-tree --name-only origin/dev backlog/tasks/` and open PRs (15685 was the highest on 2026-11-27).
- [ ] **Step 3: ADR 104.**
  - Header "Related task": add TASK-15678 and TASK-15681.
  - "The capped session insert" bullet becomes: it re-reads `security_locked_at` and `credentials_valid_after` in its own transaction (`FOR SHARE` on PostgreSQL); a sign-in racing the lock leaves no session, and password, MFA and SSO sign-in pass the second at which they read the account, so one that read it before an unlock or take-back committed gets no session (password 401, MFA 400, SSO 401; no failed-attempt count, no audit event). The MFA challenge's `issued_at` is that second.
  - Take-back section, last paragraph becomes: after a take-back the password is void; the owner signs in by emailed link and sets a new password through forgot-password (the reset link goes to the restored address), which `/mfa/disable` then accepts.
  - "Other behaviour", admin bullet, add: `POST /admin/users/profile/bulk` never changes an administrator's own email; it skips that entry with `current_password_required`.
  - Consequences, follow-ups sentence: TASK-15678 and TASK-15681 are closed by the follow-up PR; add TASK-<NEW>.
  - Known limits, remove: "The bulk profile route also lets ..." (Task 4); "Password sign-in checks the lock after it verified the password ..." (Task 2); "A password sign-in that verified just before a take-back ..." (Task 3); "Password reset on a fresh install ..." (Task 1).
  - Known limits, rewrite: clock skew (add: the same skew applies to the sign-in check, and a sign-in that read the account after an unlock committed but before its `credentials_valid_after` second began, at most one second, is refused and signs in again); "Once the intruder has changed the email back ..." (drop "(but see the reset-table defect below)"); "A take-back ends every token minted before it only to the second ..." (the list becomes "a virtual-key or impersonation token"; add that a reset token minted that way is refused by the reset route's email check, the take-back having restored the previous address; `TASK-15681` becomes `TASK-<NEW>`); "An intruder can enrol MFA ..." ("after a take-back only an administrator can set one, see above" becomes "after a take-back, through forgot-password"); "An API key or SSO link whose lock check passed ..." (add: an SSO sign-in in that position gets no session, but the link it wrote can survive).
  - Known limits, add: the bulk route skips the caller's own email even when it is unchanged.
- [ ] **Step 4: Other docs.** `Docs/API-related/AuthNZ-API-Guide.md:686` becomes: after a take-back the owner signs in by emailed link and sets a new password through forgot-password. Its administrator paragraph gains the bulk sentence. `Docs/Design/2026-11-23-session-cap-alert-lock-design.md:224`: "until the password-reset table defect is fixed only an administrator can set the taken-back account's password (ADR known limits)" becomes "the owner then sets a password through forgot-password". `CHANGELOG.md` `[Unreleased]` → Fixed, two bullets:
  - Password reset works on fresh installs: forgot-password could not store a token because the packaged SQLite schema created `password_reset_tokens` without `token_hash` and `ip_address` and PostgreSQL created no such table; SQLite migration 110 rebuilds it (its old rows could never be redeemed and are dropped) and PostgreSQL creates it at startup (TASK-15678). **Before upgrading:** on PostgreSQL where the schema owner migrates the schema and the API runs as another role, the API refuses to start with `AUTHNZ_CORE_SCHEMA_NOT_READY` until the table exists. Run the owner migration (`python -m tldw_Server_API.app.core.AuthNZ.initialize`, or one start, as the owner role), or create it by hand: `CREATE TABLE IF NOT EXISTS public.password_reset_tokens (id SERIAL PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES public.users(id) ON DELETE CASCADE, token_hash TEXT UNIQUE, expires_at TIMESTAMPTZ NOT NULL, used_at TIMESTAMPTZ, ip_address TEXT, created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP)` and `CREATE INDEX IF NOT EXISTS idx_reset_tokens_user ON public.password_reset_tokens(user_id)`. Either way, grant the API role `SELECT, INSERT, UPDATE, DELETE` on `public.password_reset_tokens` and `USAGE, SELECT` on `public.password_reset_tokens_id_seq`.
  - A password, MFA or SSO sign-in that read the account before an unlock or take-back committed gets no session; the sign-in rehash no longer writes over a password changed after the sign-in checked it; `POST /api/v1/admin/users/profile/bulk` skips an administrator's own email change with `current_password_required` (TASK-15681).
  Then `bash Helper_Scripts/refresh_docs_published.sh` and stage the `Docs/Published` diff.
- [ ] **Step 5: Full verification**, one process at a time. Compare any failure with the same test on the base branch head before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_postgres_runtime_schema.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_authnz_sessions_repo_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_auth_*.py tldw_Server_API/tests/AuthNZ/integration/test_forgot_password_flow_integration.py tldw_Server_API/tests/AuthNZ_Postgres`
  - `run_py full-c tldw_Server_API/tests/AuthNZ/unit tldw_Server_API/tests/AuthNZ_Unit tldw_Server_API/tests/AuthNZ_Federation tldw_Server_API/tests/Services/test_startup_auth.py`
  - `run_py full-d tldw_Server_API/tests/UserProfile tldw_Server_API/tests/Admin`
  - `run_py full-e tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`, the OpenAPI check and `Helper_Scripts/ci/check_shard_coverage.py` (commands in Global Constraints).
  - Bandit on the touched app files when installed (`.venv/bin/python -m bandit -q <files>`), else record the skip.
- [ ] **Step 6: Close the tasks.** TASK-15678: `--check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5`, the DoD items that hold, `--final-summary` (what changed, the tests that prove each AC, the PostgreSQL tests' pass/skip state, the Before-upgrading note), `--status Done`. TASK-15681: the same, AC 1-6, and name TASK-<NEW>. Commit `docs(authnz): known limits after the account-lock follow-ups; close TASK-15678 and TASK-15681`.
- [ ] **Step 7: PR.** Push; open against the base from Global Constraints. Body: Behaviour changes, the Before-upgrading note, Known limits after this PR, the two owner decisions with what was built, the decisions the owner should see, the Task 5 mutation results, what was not run locally, and the Change summary (or the owner's waiver). Then the clean-subagent review, its outcome posted on the PR.

## Known limits after this PR

- A virtual-key or impersonation JWT (it has no session row) is valid when a request that passed its lock check before the lock was written (for a take-back, before its fresh lock) mints it after the unlock or take-back returned, or mints it after `credentials_valid_after`'s second began when the take-back's compare-and-set commits only then. TASK-15685.
- The sign-in check uses each worker's clock in whole seconds: skew can let a straddling sign-in through by the skew, or refuse one that began just after an unlock (it signs in again).
- An SSO callback whose link write lands after the take-back's link sweep keeps that link; it gets no session.
- Administrator routes still change other users' emails and passwords without the identity-write guard, so such a write in flight when a take-back starts can land after it.
- The bulk route cannot change an administrator's own email at all (owner decision 1), and it skips the caller's own `identity.email` even when the address is unchanged, which the command path accepts (Task 4, Decisions).
- A SQLite reset table that has `token_hash` but some other defect is not rebuilt; a hand-made PostgreSQL table of another shape is kept by `CREATE TABLE IF NOT EXISTS`. A non-owner start refuses it through the catalog when a column, a key or the unique `token_hash` is missing; the catalog accepts `timestamp` without time zone for its time columns, so such a table starts, and forgot-password then logs an error and answers 200 without mail.

## Review history

- 2026-11-27, one independent review against `4fcf738fc9`: ready to execute after two blockers and eight should-fix points. What changed:
  - B1: Task 1 rewrites `test_forgot_password_does_not_reveal_the_lock_when_no_reset_token_can_be_stored` to drop the table before its requests (asserts kept, the TASK-15678 sentence gone from its docstring), and marks it pass-after.
  - B2: Task 5 polls a separate autocommit connection and waits for a backend whose `pg_blocking_pids` names the blocker's pid; timeout kept at 10 s.
  - S1: Task 3 lists `test_session_cap_sqlite.py`'s direct call of `_issue_multi_user_tokens` (`credential_checked_at=None`).
  - S2: Task 4 lists `test_email_change_sqlite.py`'s own-email call (`own_email_authorized=True`) and gives `_apply_key_update` `own_email_authorized: bool = False`, so the test that calls it directly needs no change.
  - S3: Task 1's PostgreSQL HTTP test creates its user and reads `used_at` through `client.portal.call` (`_app_owner`, `_reset_token_used_at`, shared with Task 5) and no longer takes `lock_db`; Global Constraints states the rule.
  - S4: the extra suites run where the change they cover is made (forgot-password flow and startup auth in Task 1; the PostgreSQL `test_auth_*.py` and sessions-repo files in Task 3) and all of them in Task 6, rather than all in Task 3.
  - S5: Task 5's `finally` closes both connections and then awaits the request (30 s).
  - S6: one SQLite index list (Task 1, Decisions); the packaged schema and migration 110 both create the three indexes, so fresh, rebuilt and migrations-only installs end identical; the migration tests assert it.
  - S7: the refused straddling sign-in counts no failure and writes no audit event; the sessions repo logs it at INFO with the user id; the 401 text is under "Decisions the owner should see".
  - S8: `test_nonowner_serving_refuses_missing_password_reset_tokens` is marked pass-after.
  - Minors: the expected error is `RuntimeError: coroutine raised StopIteration`; the planner test's exact-dict assert is listed; the needed imports are named; the second half of the repo test uses the returned `valid_after` instead of the wall clock, which removes the slew risk instead of accepting it; the unchanged-address skip stays and is a known limit (Task 4, Decisions); SSO stays.
  - Anchors: `command_service.py:164-172`, `update_service.py:311` (branch `:323-341`), `test_auth_service_backend_agnostic.py:169-183,255-273`.
  - Owner questions: Q1 names the reviewer's alternative code; the four silent choices are under "Decisions the owner should see".

## Changes during execution

- Task 3 (fix round): an unlock's `credentials_valid_after` became `max(floor(now), floor(lock)) + 1s`, the second after both the lock's second and the clear's own, for every unlock and take-back (it was `max(floor(now), floor(lock) + 1s)`). A take-back stamps its fresh lock before the lock's UPDATE commits, so a sign-in could read the pre-take-back row in the second after the stamp and, when the clear ran in that same second, still pass the old rule. This closes TASK-15685 criterion 1; the cost is that every unlock waits up to a second, and a sign-in in that second is refused once (ADR 104 Known limits).
- Task 3 found and deferred a gap: `federation_callback` writes the SSO identity link after it resolved the user, so a take-back's link sweep that lands between the two leaves the intruder's link written again. That callback gets no session, but the next SSO sign-in through the link does (TASK-15685).
- Task 5: the wait query gained `AND query LIKE '%FOR NO KEY UPDATE%'`, and the change-password and email-change cases send a refused warm-up request first, because the first authenticated request's CREATE INDEX on `users` queued behind the blocker and otherwise ended the wait early.
- Task 1: the pin that migration 110 is registered last was loosened to "110 is registered", so later migrations do not break it.
- Task 6 Step 2 was replaced: no new Backlog task. TASK-15685 took the open token and SSO link races and a pin on the SSO callback's read time as criteria, with criterion 1 checked.
- The fix wave after the whole-branch review: the unlock's wait moved out of the take-back's guarded block and reads the clock again after each sleep; the serving catalog requires the reset table's unique `token_hash`; a test pins that the SSO callback takes its sign-in time before it reads the account.
- The bulk service passes nothing for `own_email_authorized` instead of `is_single_user_mode()`: the single-user principal holds only the `admin` role and `identity.email` is `editable_by: [user]`, so that mode's entry is skipped as `forbidden` before the argument is read.
