# UserProfiles Stage 2 Single-Update Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace every UserProfiles single-update caller with one typed, transaction-owning pipeline that preserves caller contracts while making versioning, membership writes, required effects, rollback, and concurrency behavior explicit.

**Architecture:** AuthNZ owns the durable transaction, profile-version anchor, and shared membership-write primitives. UserProfiles builds immutable plans, executes typed mutations on the supplied transaction, dispatches applicable effects, commits once, and maps a transport-neutral result through caller-specific adapters. Profile limits remain layered overrides under ADR064; actual evaluations configuration writers are generation-fenced. Delivery is split into five sequential review packages; each package must have its own Backlog child task, verification record, commit series, and review checkpoint.

**Tech Stack:** Python 3.11+, FastAPI adapters, frozen dataclasses, asyncio, aiosqlite, asyncpg, SQLite/PostgreSQL migrations, pytest/pytest-asyncio, Hypothesis for pure policy, Loguru, Bandit.

**Source design:** `Docs/superpowers/specs/2026-07-20-userprofiles-single-update-pipeline-stage2-design.md`

**ADR check (Work Package 2):** ADR required: yes. ADR path: `Docs/ADR/085-authnz-membership-writer-transaction-and-version-ownership.md` (formerly the unmerged ADR060 filename). The approved shared membership writer creates a durable AuthNZ transaction, authorization, lock-order, and profile-version ownership boundary; the ADR backfills that decision without changing the approved Stage 2 scope. Upstream Embeddings now owns accepted ADR060; only the membership record's number and references change, not its accepted rationale. Historical checkpoints retain the numbers used at their recorded time.

**Planning baseline:** Reconciled against `origin/dev` at `2e0d3f1a2cfcad9798008f5bd249d91bbac43f07`. Before implementation, start a fresh `codex/` worktree from the then-current `origin/dev` and bring this spec and plan onto it. Re-run the inventory tests before editing because the runtime writer set may have grown.

---

## File Responsibility Map

### Storage and transaction foundations

- Create `tldw_Server_API/app/core/AuthNZ/profile_version.py`: strict UTC timestamp normalization, one-statement candidate reads, final-touch calculation, anchor persistence, and connection-aware versioned user writes.
- Modify `tldw_Server_API/app/core/AuthNZ/database.py`: generic rollback pass-through, typed PostgreSQL concurrency pass-through, bounded transaction acquisition, cancellation propagation, and sanitized translation.
- Modify `tldw_Server_API/app/core/AuthNZ/exceptions.py`: `RollbackSignal` and `DatabaseConcurrencyConflict` without backend text.
- Modify `tldw_Server_API/app/core/AuthNZ/settings.py`: resolve `AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS` with a five-second default.
- Create `tldw_Server_API/app/core/AuthNZ/transaction_policy.py`: one sanitized policy object for SQLite entry retry/backoff, busy retry metadata, and PostgreSQL acquisition timeout; UserProfiles, membership wrappers, and FastAPI dependencies all consume it.
- Modify `tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql`, `tldw_Server_API/Databases/Postgres/Schema/postgresql_users.sql`, `tldw_Server_API/app/core/AuthNZ/migrations.py`, and `tldw_Server_API/app/core/AuthNZ/pg_migrations_extra.py`: add, backfill, and verify `users.profile_version`.
- Create `tldw_Server_API/app/core/UserProfiles/version_gateway.py`: pool-owning stale reads and supplied-connection transaction reads over the AuthNZ profile-version store.
- Create `tldw_Server_API/app/core/UserProfiles/transaction_gateway.py`: preserve SQLite entry retry/backoff and map transaction failures to stable domain failures.
- Modify `tldw_Server_API/app/core/UserProfiles/overrides_repo.py`: connection-required version candidate queries that never reacquire or hide failures.

### Membership writer protocol

- Create `tldw_Server_API/app/core/AuthNZ/membership_writer.py`: closed actor/trusted-system context, complete lock-set derivation, total-order locking, volatile rechecks, request-order mutation, and explicit anchor ownership.
- Modify `tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py`: make every membership DML path delegate to the shared writer.
- Modify `tldw_Server_API/app/core/AuthNZ/orgs_teams.py`: preserve public return/exception contracts while passing actor context and bounded transaction settings.
- Modify `tldw_Server_API/app/services/registration_service.py` and current invite/provisioning entry points found by the inventory test: use the audited `registration` trusted reason.

### Typed pipeline and effects

- Create `tldw_Server_API/app/core/UserProfiles/pipeline/contracts.py`: discriminated immutable commands, plans, mutations, effects, rejections, and command results.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/update_policy.py`: pure catalog, role, scalar, email, and membership-payload policy.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/planner.py`: read-only planning with injected operation time, lockout configuration, and membership gateway.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/executor.py`: validated typed mutation registry and storage-bound executors.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/effects.py`: validated typed effect registry, required pre-commit dispatch, and best-effort post-commit dispatch.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/command_service.py`: transaction ownership, two version checks, one final touch, rollback signaling, commit confirmation, and post-commit effects.
- Create `tldw_Server_API/app/core/UserProfiles/pipeline/composition.py`: the typed pipeline construction root and readiness hook, activated only at WP4 cutover.
- Create `tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py`: generation-aware configuration repository used by every configuration writer and cache reader.
- Create `tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py`: cycle-free `UserTier`, `RateLimitConfig`, ordered limit changes, reservation, and applied-write contracts.
- Create `tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py`: killable subprocess adapter with bounded terminate, kill, and reap phases.
- Modify `tldw_Server_API/app/core/Evaluations/user_rate_limiter.py`: delegate default creation, expiry reset, direct tier update, and cache validation to the repository.

### Adapters and removal

- Rewrite `tldw_Server_API/app/core/UserProfiles/response_mappers.py`: pure v1, v2, admin, Chatbooks, and deprecated-email mappings.
- Modify `tldw_Server_API/app/core/UserProfiles/error_mapping.py`: domain-only taxonomy with no FastAPI import.
- Modify `tldw_Server_API/app/api/v1/endpoints/users.py`, `tldw_Server_API/app/api/v2/endpoints/user_profiles.py`, `tldw_Server_API/app/services/admin_profiles_service.py`, and `tldw_Server_API/app/core/Chatbooks/chatbook_service.py`: call only `apply(command)`.
- Modify `tldw_Server_API/app/core/UserProfiles/update_service.py` (the actual bulk facade), `bulk_command_service.py` and the admin bulk adapter: share pure policy and preserve the existing one caller-owned anchor touch without adopting Stage 2 all-or-nothing semantics.
- Retain `tldw_Server_API/app/core/UserProfiles/update_service.py` for bulk compatibility; remove only its obsolete single-update dependencies after adapter cutover.
- Update `tldw_Server_API/app/core/UserProfiles/README.md`: architecture, cross-system limitation, writer boundaries, and operational failure semantics.

## Delivery Rules

1. Create one child of `TASK-13001` for each work package below before package edits begin. Use the package title verbatim and attach this plan and the design spec.
2. Keep at most one package in progress. Complete its focused tests, PostgreSQL gate where required, Bandit, review, and Backlog finalization before starting the next.
3. Infrastructure may be unused until its adapter package, but no runtime flag or second production single-update path may be introduced.
4. Do not retry a transaction after any required external effect could have completed.
5. Use barriers/events for concurrency tests. Do not use sleeps as correctness synchronization.
6. Treat a skipped local PostgreSQL fixture as incomplete verification; PostgreSQL CI is a merge gate.

## Work Package 1: Storage and Transaction Foundations

### Task 1: Freeze caller contracts and writer inventories

**Files:**
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_caller_characterization.py`
- Create: `tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_user_profile_legacy_contract_characterization.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_user_profile_v2_contract.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_admin_profiles_service_update.py`
- Modify: `tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_user_profile_legacy_me_update.py`

- [x] **Step 1: Add parameterized caller characterization before changing internals**

Create a table whose rows contain `caller`, `dry_run`, `updates`, expected status, exact detail shape, applied-key order, headers, and audit count. Include duplicate keys, mixed accepted/rejected input, stale version, runtime rollback, empty updates, and the complete deprecated-email matrix.

```python
@pytest.mark.parametrize("case", CALLER_CASES, ids=lambda case: case.name)
async def test_stage2_caller_contract_is_characterized(case, caller_harness):
    observed = await caller_harness.invoke(case)
    assert observed.status_code == case.status_code
    assert observed.body == case.body
    assert observed.headers == case.headers
    assert observed.audit_count == case.audit_count
```

- [x] **Step 2: Add AST inventories for profile-visible users writes and membership DML**

Parse Python string constants and call sites rather than grepping source text. Classify AuthNZ `users` INSERT/UPDATE statements separately from content-database tables. Make the expected file/operation inventory explicit so a new writer fails the test with its path and line.

```python
PROFILE_VISIBLE_COLUMNS = frozenset({
    "uuid", "username", "email", "role", "is_superuser", "is_active",
    "is_verified", "two_factor_enabled", "last_login",
    "storage_quota_mb", "storage_used_mb",
})
MEMBERSHIP_TABLES = frozenset({"org_members", "team_members"})
```

- [x] **Step 3: Run the characterization and inventory tests**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_caller_characterization.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
```
Expected: characterization passes against current behavior; boundary tests fail with the complete current direct-writer inventory printed for migration.

- [x] **Step 4: Record the inventory in the Work Package 1 Backlog task**

Record exact production files, writer functions, and parent-delete paths. Do not add exemptions for runtime writers; only offline migrations and unrelated content databases may be classified as exclusions.

- [x] **Step 5: Commit the characterization checkpoint**

```bash
git add tldw_Server_API/tests/UserProfile tldw_Server_API/tests/Chatbooks backlog/tasks
git commit -m "test: characterize UserProfiles stage 2 boundaries"
```

### Task 2: Add rollback, conflict, and bounded transaction primitives

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/exceptions.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/database.py:605`
- Modify: `tldw_Server_API/app/core/AuthNZ/settings.py`
- Create: `tldw_Server_API/app/core/AuthNZ/transaction_policy.py`
- Modify: `tldw_Server_API/app/api/v1/API_Deps/auth_deps.py:147`
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_database_transaction_signals.py`
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_database_transaction_acquire_timeout.py`
- Modify: `tldw_Server_API/tests/AuthNZ/unit/test_sqlite_transaction_modes.py`

- [x] **Step 1: Write failing transaction-boundary tests**

Cover unchanged `RollbackSignal` identity, no log emission for that signal, SQLSTATE `40P01` and `40001` from statements and commit, pool acquisition timeout, explicit exhaustion, cancellation, SQLite rollback, and absence of raw exception text/path in logs and translated exceptions.

```python
class TestRollback(RollbackSignal):
    pass

async def test_transaction_rethrows_rollback_signal_unchanged(pool):
    signal = TestRollback()
    with pytest.raises(TestRollback) as raised:
        async with pool.transaction(acquire_timeout_seconds=5.0):
            raise signal
    assert raised.value is signal
```

- [x] **Step 2: Run tests and confirm the missing contracts fail**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_database_transaction_signals.py tldw_Server_API/tests/AuthNZ/unit/test_database_transaction_acquire_timeout.py tldw_Server_API/tests/AuthNZ/unit/test_sqlite_transaction_modes.py -q
```
Expected: FAIL because the signal types and bounded transaction argument do not exist.

- [x] **Step 3: Implement the generic exception and transaction contracts**

Use this public shape; neither exception stores raw backend text. The policy parser is the only place that reads SQLite retry/backoff, busy retry metadata, and PostgreSQL acquisition timeout settings.

```python
class RollbackSignal(Exception):
    """Trusted control-flow signal that requires transaction rollback."""


class DatabaseConcurrencyConflict(DatabaseError):
    """Sanitized deadlock or serialization conflict."""


@asynccontextmanager
async def transaction(self, *, acquire_timeout_seconds: float | None = None):
    if not self._initialized:
        await self.initialize()
    async with self._transaction_context(acquire_timeout_seconds) as conn:
        yield conn
```

Implement `_transaction_context()` as the existing backend-specific body, not as a second public transaction API. Pass the timeout to asyncpg acquisition, catch `RollbackSignal` and `DatabaseConcurrencyConflict` before broad translation, classify SQLSTATE from statement and commit failures, re-raise cancellation, sanitize ordinary translation with `from None`, and preserve SQLite `BEGIN IMMEDIATE` plus rollback. Resolve `AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS=5` in `AuthnzTransactionPolicy`; do not import FastAPI. Make `get_db_transaction()` consume the same policy while preserving its exact HTTP mapping at the dependency boundary.

- [x] **Step 4: Run the transaction tests**

Run the command from Step 2.
Expected: PASS; captured logs contain exception class and stable backend code only.

- [x] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/AuthNZ/exceptions.py tldw_Server_API/app/core/AuthNZ/database.py tldw_Server_API/app/core/AuthNZ/settings.py tldw_Server_API/app/core/AuthNZ/transaction_policy.py tldw_Server_API/app/api/v1/API_Deps/auth_deps.py tldw_Server_API/tests/AuthNZ/unit
git commit -m "refactor(authnz): add safe transaction rollback contracts"
```

### Task 3: Add and verify the durable profile-version anchor

**Files:**
- Modify: `tldw_Server_API/Databases/SQLite/Schema/sqlite_users.sql:1`
- Modify: `tldw_Server_API/Databases/Postgres/Schema/postgresql_users.sql:1`
- Modify: `tldw_Server_API/app/core/AuthNZ/migrations.py`
- Create: `tldw_Server_API/app/core/AuthNZ/sqlite_profile_version_schema.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/pg_migrations_extra.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/database.py`
- Modify: `tldw_Server_API/app/core/DB_Management/UserDatabase_v2.py`
- Modify: `tldw_Server_API/app/core/DB_Management/Users_DB.py`
- Modify: `tldw_Server_API/tests/AuthNZ/conftest.py`
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_profile_version_migration.py`
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_sqlite_profile_version_schema.py`
- Create: `tldw_Server_API/tests/AuthNZ_Postgres/test_profile_version_migration_pg.py`
- Create: `tldw_Server_API/tests/DB_Management/test_userdatabase_v2_profile_version_schema.py`

- [x] **Step 1: Write migration tests first**

Test fresh schema type/default, upgrade backfill from naive/aware `updated_at`, canonical SQLite `YYYY-MM-DDTHH:MM:SS.ffffffZ`, PostgreSQL `TIMESTAMPTZ`, idempotence, null/unparsable rejection, startup failure, and unchanged external version at the migration boundary.

```python
def test_sqlite_profile_version_backfill_is_canonical(tmp_path):
    db_path = create_legacy_users_db(tmp_path, updated_at="2026-01-02 03:04:05.123456")
    ensure_authnz_tables(db_path)
    value = fetch_scalar(db_path, "SELECT profile_version FROM users")
    assert value == "2026-01-02T03:04:05.123456Z"
```

- [x] **Step 2: Run migration tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_profile_version_migration.py -q
python -m pytest tldw_Server_API/tests/AuthNZ_Postgres/test_profile_version_migration_pg.py -q
```
Expected: SQLite FAIL because the column is absent; PostgreSQL FAIL or explicit local skip, with CI required to pass.

- [x] **Step 3: Implement schema and upgrade migration**

Fresh SQLite uses `profile_version TEXT NOT NULL DEFAULT (STRFTIME('%Y-%m-%dT%H:%M:%f000Z', 'now'))` so the staged migration remains deployable before every creator is converted; converted creators still supply an explicit canonical value. PostgreSQL uses `profile_version TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP`. The upgrade adds nullable, backfills after strict normalization, verifies every row, then enforces readiness. Keep `update_users_timestamp` limited to `updated_at`; it must not write `profile_version`.

Review amendment: extract the SQLite column definition, normalization,
rebuild, and strict readiness validation into one leaf module shared by
migration 091 and embedded bootstrap. File-backed `DatabasePool` owns migration
and post-migration validation before serving; `UsersDB` fails closed if that
boundary leaves the column missing. `UserDatabase_v2` runs the owning helper on
its pooled raw SQLite connection before installing its managed serving guard.
The owning helper uses `BEGIN IMMEDIATE`, disables and restores the original
foreign-key mode outside the transaction, rolls back on `BaseException`, and
refuses a caller-owned transaction. Valid canonical schemas use a validate-only
fast path. Rebuild tests preserve custom columns/order, constraints, indexes,
triggers, foreign keys, and `sqlite_sequence`, preserve canonical values,
normalize nulls from valid `updated_at`, prove idempotence and omitted six-digit
defaults, and fail without partial mutation for malformed data or an incomplete
schema. Readiness validates only the canonical anchor once present; legacy
`updated_at` is required and normalized only when deriving a missing/null
anchor. Cleanup-failure tests preserve the primary exception, mark the
connection invalid, and prove the owning pool retires it before reuse.

- [x] **Step 4: Run both migration suites and existing schema fail-fast tests**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_profile_version_migration.py tldw_Server_API/tests/AuthNZ/unit/test_database_sqlite_schema_fail_fast.py tldw_Server_API/tests/AuthNZ/unit/test_pg_migrations_user_timestamps.py -q
python -m pytest tldw_Server_API/tests/AuthNZ_Postgres/test_profile_version_migration_pg.py -q
```
Expected: all available tests PASS; PostgreSQL CI remains a required check when local Docker is unavailable.

- [x] **Step 5: Commit**

```bash
git add tldw_Server_API/Databases tldw_Server_API/app/core/AuthNZ/migrations.py tldw_Server_API/app/core/AuthNZ/pg_migrations_extra.py tldw_Server_API/tests/AuthNZ tldw_Server_API/tests/AuthNZ_Postgres
git commit -m "feat(authnz): add durable user profile version anchor"
```

### Task 4: Build the fail-closed profile-version and transaction gateways

**Files:**
- Create: `tldw_Server_API/app/core/AuthNZ/profile_version.py`
- Create: `tldw_Server_API/app/core/UserProfiles/version_gateway.py`
- Create: `tldw_Server_API/app/core/UserProfiles/transaction_gateway.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/overrides_repo.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/service.py:280`
- Create: `tldw_Server_API/tests/UserProfile/test_profile_version_gateway.py`
- Create: `tldw_Server_API/tests/UserProfile/test_profile_transaction_gateway.py`
- Modify: `tldw_Server_API/tests/AuthNZ_Postgres/test_user_profile_version_locking_pg.py`

- [x] **Step 1: Write failing version and transaction gateway tests**

Assert one backend-specific statement returns the complete candidate set, all transaction reads use the supplied connection, missing users and component failures fail closed, normalization rejects invalid timestamps, old/new snapshots never hybridize, lock reads include the user row, and `touch_value` is exactly `max(clock_now_utc, version_floor + timedelta(microseconds=1))`.

```python
def test_compute_touch_value_exceeds_future_floor():
    now = utc("2026-01-01T00:00:00.000000Z")
    floor = utc("2026-01-02T00:00:00.999999Z")
    assert compute_touch_value(now, floor) == utc("2026-01-02T00:00:01.000000Z")
```

Also assert SQLite retry count/backoff, exact `database_busy` retry metadata, PostgreSQL deadline, conflict mapping, cancellation, and no automatic conflict retry.

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_profile_version_gateway.py tldw_Server_API/tests/UserProfile/test_profile_transaction_gateway.py tldw_Server_API/tests/AuthNZ_Postgres/test_user_profile_version_locking_pg.py -q
```
Expected: FAIL because the gateway modules do not exist.

- [x] **Step 3: Implement the narrow contracts**

Use these interfaces and return immutable candidates rather than a permissive timestamp fallback.

```python
@dataclass(frozen=True)
class ProfileVersionCandidates:
    user_exists: bool
    values: tuple[datetime, ...]

    @property
    def maximum(self) -> datetime:
        if not self.user_exists or not self.values:
            raise ProfileVersionNotFound()
        return max(self.values)


class ProfileVersionGatewayProtocol(Protocol):
    async def read(self, user_id: int) -> datetime:
        raise NotImplementedError

    async def read_in_transaction(
        self, conn: Any, user_id: int, *, lock_user: bool
    ) -> datetime:
        raise NotImplementedError

    async def touch(self, conn: Any, user_id: int, value: datetime) -> None:
        raise NotImplementedError
```

The SQL statement must include `users.profile_version`, personal override timestamps, current membership IDs, and inherited org/team override timestamps. The PostgreSQL locked-user CTE performs `SELECT ... FOR UPDATE` before candidate aggregation. Define sanitized `ProfileVersionNotFound`, `ProfileVersionInvalid`, and `ProfileVersionReadFailed` types in `AuthNZ/profile_version.py`. `UserProfileService.get_profile_version()` delegates to the gateway; `build_profile()` no longer catches component failure or returns `datetime.now()` for the version.

- [x] **Step 4: Run focused and existing profile read/version tests**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_profile_version_gateway.py tldw_Server_API/tests/UserProfile/test_profile_transaction_gateway.py tldw_Server_API/tests/UserProfile/test_user_profile_effective_layers.py tldw_Server_API/tests/UserProfile/test_profile_query_service.py -q
```
Expected: PASS.

- [x] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/AuthNZ/profile_version.py tldw_Server_API/app/core/UserProfiles tldw_Server_API/tests/UserProfile tldw_Server_API/tests/AuthNZ_Postgres/test_user_profile_version_locking_pg.py
git commit -m "feat(userprofiles): add fail-closed version transaction gateways"
```

### Task 5: Route profile-visible AuthNZ users writes through one gateway

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/profile_version.py`
- Create: `tldw_Server_API/app/core/AuthNZ/profile_user_fields.py`
- Create: `tldw_Server_API/app/core/AuthNZ/profile_user_write_guard.py`
- Create: `tldw_Server_API/app/core/AuthNZ/profile_user_sync_boundary.py`
- Create: `tldw_Server_API/app/core/AuthNZ/postgres_profile_version_schema.py`
- Modify: `tldw_Server_API/app/api/v1/API_Deps/auth_deps.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/database.py`
- Modify: `tldw_Server_API/app/core/DB_Management/Users_DB.py`
- Modify: `tldw_Server_API/app/core/DB_Management/UserDatabase_v2.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/users_repo.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/mfa_repo.py`
- Modify: `tldw_Server_API/app/services/auth_service.py`
- Modify: `tldw_Server_API/app/services/registration_service.py`
- Modify: `tldw_Server_API/app/services/admin_users_service.py`
- Modify: `tldw_Server_API/app/services/storage_quota_service.py`
- Modify: `tldw_Server_API/app/api/v1/endpoints/admin/admin_tenant_provisioning.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/update_service.py`
- Modify: `tldw_Server_API/app/api/v1/endpoints/users.py`
- Modify: `tldw_Server_API/app/services/admin_profiles_service.py`
- Modify: every additional inventoried production writer from Task 1
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_versioned_user_write_gateway.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py`

- [x] **Step 1: Add gateway behavior tests**

Test user-row lock, pre/post candidate capture, explicit one-touch write, insert initialization, caller-owned mode, strict advance under a same-clock update, future inherited override floor, secret-only exclusion, and rollback on failure.

```python
class UserVersionOwnership(str, Enum):
    GATEWAY_OWNS_ANCHOR = "gateway_owns_anchor"
    CALLER_OWNS_ANCHOR = "caller_owns_anchor"


@dataclass(frozen=True)
class UserWriteResult:
    affected_user_ids: tuple[int, ...]
    version_floor: datetime
```

- [x] **Step 2: Run behavior and boundary tests to identify remaining direct writes**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_versioned_user_write_gateway.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
```
Expected: gateway tests FAIL initially; the boundary test reports every unmigrated creator/writer.

- [x] **Step 3: Implement and migrate the complete inventory**

`VersionedUserWriteGateway` accepts a supplied connection, a closed whitelist of columns, operation time, and ownership mode. It initializes `profile_version` on every user insert. For each inventoried update it locks, captures pre/post candidates, performs the write, and touches once unless the caller owns the anchor. Secret-only password/TOTP/backup-code changes do not touch unless the same statement changes an inventoried field. During this foundation package, route the still-transitional `UserProfileUpdateService`, deprecated email endpoint, and admin bulk path through the gateway without changing their public contracts; Work Package 4 later replaces those adapters with the command service. The boundary test permits no direct SQL exception for them.

Review amendment: enforce the migrated ownership contract at every managed
serving AuthNZ write boundary with a bounded runtime SQL classifier. The global
marker prototype is rejected because it required whole-program inference or
annotations at 1,256 unrelated dynamic SQL sinks. Managed asyncpg, aiosqlite,
FastAPI adapter, `UsersDB`, and `UserDatabase_v2` surfaces reject raw protected
`users` writes before I/O. The gateway alone mints a private, one-shot
connection-bound capability for its exact validated `INSERT` or `UPDATE`.
Keep bootstrap and offline migrations as narrow non-serving maintenance phases;
do not add a process-wide bypass. Freeze SQLite's existing
`update_users_timestamp` trigger as an `updated_at`-only raw-safe exception and
freeze that PostgreSQL bootstrap has no users-writing stored routine or trigger.
Managed serving connections reject function, procedure, trigger, and rule
creation. Every raw users-table creation is rejected. Only the exact canonical
`CREATE TABLE IF NOT EXISTS main.users`/`public.users` shape, including required
anchor columns, can execute through a private one-shot bootstrap capability;
CTAS, incomplete schemas, shadow relations, and rename-to-`users` operations
are rejected. SQLite readiness rejects temporary serving/rebuild shadows and
audits main and temporary triggers. All
managed `DROP` and `TRUNCATE` statements are rejected. Additive non-anchor or
constraint-strengthening `ALTER TABLE users` actions remain available, while
`profile_version` alterations require a private capability and destructive or
shape-changing alterations fail closed. Raw `profile_version` updates are
also protected; the profile-version gateway mints and revokes the exact
connection-bound touch capability. Hostile same-process
reflection or monkeypatching and database principals that bypass the managed
AuthNZ openers are explicitly outside the firewall threat model.
The static scanner retains its committed local-resolution inventory behavior;
plain unresolved query parameters delegate to runtime enforcement.

Review amendment: centralize PostgreSQL readiness in one caller-transaction
async/sync helper. It addresses `public.users` explicitly, audits triggers,
non-extension routines/rules, dynamic SQL, event triggers, and
DML/COPY/TRUNCATE indirect users writes before and after repair. It normalizes
naive timestamps as UTC, backfills only a missing anchor from
`updated_at`, rejects existing null anchors, and enforces the canonical
`TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP` metadata. Direct pool
bootstrap, `UsersDB`, `UserDatabase_v2`, and the advisory-lock migration all
delegate to it; fresh bootstrap and readiness validation are atomic before pool
availability.

Review amendment: make synchronous managed wrappers generation-bound leases.
Pool return or context exit invalidates every derived wrapper/cursor before raw
release, and duplicate return fails before pool I/O. The explicit FastAPI test
adapter owns one request connection and transaction for SQLite and PostgreSQL,
commits once at successful dependency exit, or rolls back on exceptional exit;
compatibility `commit()` calls do not finalize the request transaction.
`UsersDB.update_user`
uses one acquisition with no inner commit or nested post-read acquisition.
Candidate tables use explicit `main`/`public` schemas. Bootstrap and storage
errors are sanitized to stable domain messages.

Closing review amendment: the PostgreSQL helper owns its transaction-scoped
advisory lock so every direct caller is serialized, and its pre/post audit also
rejects updatable views that depend on `public.users`. Required core bootstrap
DDL uses guard-compatible ordinary statements and fails fast on the first
error; startup cannot report readiness after a suppressed migration failure.
Candidate organizations, teams, memberships, and override tables use their full
canonical constraints instead of reduced stand-ins. The private users-bootstrap
capability validates the complete required identity/auth/version shape,
including keys, uniqueness, nullability, and defaults. SQL parser and tokenizer
failures are translated to the same sanitized rejection. Pool-owned repository,
user, quota, and auth transactions never commit from inside the operation, and
changed synchronous backends expose only stable database-error messages.

- [x] **Step 4: Run affected AuthNZ and structural suites**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_versioned_user_write_gateway.py tldw_Server_API/tests/AuthNZ/unit/test_authnz_mfa_repo_backend_selection.py tldw_Server_API/tests/AuthNZ/unit/test_registration_service_backend_selection.py tldw_Server_API/tests/AuthNZ/unit/test_storage_quota_service_backend_selection.py tldw_Server_API/tests/Admin/test_admin_users_role_consistency.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
```
Expected: PASS and no runtime profile-visible users writer outside approved gateway/caller-owned paths.

- [x] **Step 5: Run Work Package 1 security and review gates**

Run:
```bash
source .venv/bin/activate
python -m compileall -q tldw_Server_API/app/core/AuthNZ tldw_Server_API/app/core/UserProfiles
python -m bandit -r tldw_Server_API/app/core/AuthNZ tldw_Server_API/app/core/UserProfiles -f json -o /tmp/bandit_userprofiles_stage2_wp1.json
git diff --check
```
Expected: zero compile failures, no new Bandit findings, clean diff check. Request code review, resolve valid findings, complete the Work Package 1 Backlog child, then commit any review fixes.

Final controller evidence (2026-08-08): the complete UserProfiles suite passed
301 tests; the final touched non-PostgreSQL matrix passed 557 tests; and the
dedicated SessionManager matrix passed 19 tests. The standard PostgreSQL gate
reported 1 schema-only pass and 11 database-backed skips because PostgreSQL was
unavailable locally; those checks remain CI-required. Full app compileall,
Ruff on every touched Python file, and `git diff --check` passed. Bandit scanned
36 touched production files (32,661 LOC) with the established B105/B106
false-positive baseline and reported zero findings and zero errors at
`/tmp/bandit_task13001_1_final.json`. Final specification-compliance and
code-quality/security reviews both approved with no open P0-P3 findings. No
Work Package 2 membership protocol or later typed-pipeline/adapter scope was
introduced.

## Work Package 2: Membership Writer Protocol

### Task 6: Implement deterministic membership write contracts and lock planning

**Files:**
- Create: `tldw_Server_API/app/core/AuthNZ/membership_writer.py`
- Create: `tldw_Server_API/tests/AuthNZ_Unit/test_membership_writer_lock_plan.py`
- Create: `tldw_Server_API/tests/AuthNZ/unit/test_membership_writer_context.py`

- [ ] **Step 1: Write pure lock-plan and context tests**

Cover actor versus closed trusted reasons, rejection of missing context, complete unique sets, ascending user/org/team order, `(scope_type, scope_id, user_id)` membership order, owner rows last, team parent-org inclusion, opposite request orders producing identical locks, and original mutation-order preservation.

```python
class AnchorOwnership(str, Enum):
    CALLER_OWNS_ANCHOR = "caller_owns_anchor"
    WRITER_OWNS_ANCHOR = "writer_owns_anchor"


@dataclass(frozen=True)
class MembershipWriteContext:
    actor_user_id: int | None = None
    trusted_reason: TrustedMembershipReason | None = None


@dataclass(frozen=True)
class MembershipLockSet:
    user_ids: tuple[int, ...]
    org_ids: tuple[int, ...]
    team_ids: tuple[int, ...]
    membership_rows: tuple[MembershipRowLock, ...]
    owner_user_ids: tuple[int, ...]
```

- [ ] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ_Unit/test_membership_writer_lock_plan.py tldw_Server_API/tests/AuthNZ/unit/test_membership_writer_context.py -q
```
Expected: FAIL because the writer module does not exist.

- [ ] **Step 3: Implement immutable planning and validation**

Trusted reasons are a closed enum containing `registration`, `bootstrap`, and `offline_migration`; runtime wrappers reject `offline_migration` while serving. Lock planning performs no writes. PostgreSQL lock SQL is generated in the documented total order; SQLite relies on the caller's `BEGIN IMMEDIATE` and still computes the same set for rechecks and tests.

- [ ] **Step 4: Run tests and commit**

Run the command from Step 2; expected PASS.

```bash
git add tldw_Server_API/app/core/AuthNZ/membership_writer.py tldw_Server_API/tests/AuthNZ_Unit/test_membership_writer_lock_plan.py tldw_Server_API/tests/AuthNZ/unit/test_membership_writer_context.py
git commit -m "feat(authnz): define ordered membership writer protocol"
```

### Task 7: Migrate direct membership APIs to the shared writer

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/membership_writer.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py:846`
- Modify: `tldw_Server_API/app/core/AuthNZ/orgs_teams.py:127`
- Modify: `tldw_Server_API/tests/AuthNZ_SQLite/test_authnz_orgs_teams_repo_sqlite.py`
- Modify: `tldw_Server_API/tests/AuthNZ/integration/test_authnz_orgs_teams_repo_postgres.py`
- Create: `tldw_Server_API/tests/AuthNZ_Postgres/test_membership_writer_concurrency_pg.py`

- [ ] **Step 1: Write connection, authorization, and concurrency tests**

For add/remove/role changes on orgs and teams, assert one supplied connection, parent locks before membership locks, actor authorization re-read after locking, membership existence and last-owner recheck, request-order mutation, exact legacy return shape, and one strict affected-user anchor advance in writer-owned mode.

- [ ] **Step 2: Run focused suites and verify current bypasses fail**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ_SQLite/test_authnz_orgs_teams_repo_sqlite.py tldw_Server_API/tests/AuthNZ/integration/test_authnz_orgs_teams_repo_postgres.py tldw_Server_API/tests/AuthNZ_Postgres/test_membership_writer_concurrency_pg.py -q
```
Expected: new delegation/locking assertions FAIL against direct repository DML.

- [ ] **Step 3: Implement the transaction-aware core and wrappers**

Expose a single write entry point:

```python
async def apply_membership_mutations(
    self,
    *,
    conn: Any,
    context: MembershipWriteContext,
    mutations: tuple[MembershipMutation, ...],
    anchor_ownership: AnchorOwnership,
    operation_time: datetime,
) -> MembershipWriteResult:
    raise NotImplementedError
```

Public direct functions open the bounded AuthNZ transaction and select `WRITER_OWNS_ANCHOR`. Stage 2 and bulk will supply their transaction and select `CALLER_OWNS_ANCHOR`. Preserve existing public exceptions and result dictionaries at wrapper boundaries.

- [ ] **Step 4: Run SQLite/PostgreSQL suites and commit**

Run the command from Step 2; expected all available tests PASS and PostgreSQL CI required.

```bash
git add tldw_Server_API/app/core/AuthNZ/membership_writer.py tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py tldw_Server_API/app/core/AuthNZ/orgs_teams.py tldw_Server_API/tests/AuthNZ_SQLite tldw_Server_API/tests/AuthNZ/integration tldw_Server_API/tests/AuthNZ_Postgres/test_membership_writer_concurrency_pg.py
git commit -m "refactor(authnz): route membership APIs through ordered writer"
```

### Task 8: Migrate ownership, provisioning, default-team, and scope deletion paths

**Files:**
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py:469`
- Modify: `tldw_Server_API/app/services/registration_service.py`
- Modify: current invite/bootstrap provisioning files reported by Task 1
- Modify: `tldw_Server_API/tests/AuthNZ/unit/test_registration_default_role_membership.py`
- Modify: `tldw_Server_API/tests/AuthNZ/integration/test_registration_role_membership_postgres.py`
- Create: `tldw_Server_API/tests/AuthNZ_Postgres/test_membership_scope_delete_concurrency_pg.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py`

- [ ] **Step 1: Write failing all-writer and scope-delete race tests**

Cover ownership transfer, registration/invite, default-team helpers, org/team deletion, affected-user one-touch behavior, removal of future inherited overrides, and complete-set changes after preflight including a new membership and an empty child team. Assert changed discovery aborts and restarts from a fresh transaction within a bounded retry count.

- [ ] **Step 2: Run tests and verify boundary failures**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ/unit/test_registration_default_role_membership.py tldw_Server_API/tests/AuthNZ/integration/test_registration_role_membership_postgres.py tldw_Server_API/tests/AuthNZ_Postgres/test_membership_scope_delete_concurrency_pg.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
```
Expected: new concurrency and boundary assertions FAIL until every writer delegates.

- [ ] **Step 3: Migrate all paths without exemptions**

Registration/invite use trusted reason `registration`; bootstrap uses `bootstrap`. Parent deletion locks the preflight set, locks parent scopes in total order, recomputes the complete set, and raises a private retry signal on any difference. The outer wrapper starts a fresh bounded transaction; it never acquires a newly discovered lower-order lock in place.

- [ ] **Step 4: Run package verification**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ_SQLite/test_orgs_teams_sqlite.py tldw_Server_API/tests/AuthNZ_Postgres/test_orgs_teams_pg.py tldw_Server_API/tests/AuthNZ tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
python -m bandit -r tldw_Server_API/app/core/AuthNZ/membership_writer.py tldw_Server_API/app/core/AuthNZ/repos/orgs_teams_repo.py tldw_Server_API/app/core/AuthNZ/orgs_teams.py tldw_Server_API/app/services/registration_service.py -f json -o /tmp/bandit_userprofiles_stage2_wp2.json
git diff --check
```
Expected: focused suites PASS, no new Bandit findings, and structural inventory contains no runtime membership DML bypass.

- [ ] **Step 5: Review and commit**

Request code review with special attention to lock order and owner invariants. Resolve valid findings, complete the Work Package 2 Backlog child, then commit:

```bash
git add tldw_Server_API/app/core/AuthNZ tldw_Server_API/app/services tldw_Server_API/tests/AuthNZ tldw_Server_API/tests/AuthNZ_Postgres tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py backlog/tasks
git commit -m "refactor(authnz): complete membership writer migration"
```

### October 3 PR Integration Gates

## Stage 1: Current Dev Rebase and Required Gate Corrections
**Goal**: Preserve current dev behavior and repair WP2's CI baseline/publication drift.
**Success Criteria**: Current dev is an ancestor; Jobs ADR058 and backlog-py ADR059 are preserved; WP2 ADR060 is published; existing tenant predicate baseline matches without new exemptions.
**Tests**: Required ratchets, backend unit smoke, profile/writer/tenant/email regression, live PostgreSQL gate, strict docs build after publication commit.
**Status**: Complete

## Stage 2: Full-Suite Fixture Compatibility
**Goal**: Align fixtures and fakes with the approved managed membership and persisted authorization contracts.
**Success Criteria**: Related CI failures are reproduced and pass after focused corrections; production guards and authorizations are unchanged; independent review and touched-scope Bandit have no new actionable finding.
**Tests**: Failed AuthNZ, Privileges, Admin, Billing, Sharing, Chunking and MCP cases, plus structural inventory.
**Status**: Complete

## Stage 3: Exact-Head Review and Merge
**Goal**: Merge PR2821 only after the authorized gates pass.
**Success Criteria**: Exact-head required CI and Qodo review are successful, current dev is an ancestor, human Change summary remains verbatim, merge commit is read back, TASK-13001.2 is finalized, and the heartbeat is paused.
**Tests**: Authoritative GitHub PR/ref/check/review readbacks and expected-head merge precondition.
**Status**: In Progress

### October 4 Latest-Dev Reconciliation

## Stage 1: Rebase and Contract Reconciliation
**Goal**: Preserve latest dev's quota work and the reviewed WP2 membership writer.
**Success Criteria**: Authoritative dev75ab224081 is an ancestor; Jobs058 and backlog-py059 remain unchanged; WP2 ADR060 is published; the generated API retains new quota routes and only the approved tenant-role schema difference.
**Tests**: Range-diff, canonical dev/current OpenAPI exports, Published parity, profile/Usage quota regressions.
**Status**: Complete

## Stage 2: Fresh Integration Verification
**Goal**: Validate conflict resolutions and new-dev fixture compatibility.
**Success Criteria**: Focused profiles, writer, tenant, quota and official PostgreSQL tests pass; CI contracts and Docs pass; touched-scope lint/Bandit and independent review have no new actionable finding.
**Tests**: UserProfile/Usage tests, writer/context/lock-plan/guard/candidate/tenant tests, official live PostgreSQL WP2 gate, required CI contracts, strict Docs, Ruff/compileall and Bandit baseline comparison.
**Status**: Complete

October 4 evidence: 545 UserProfile/Usage tests passed (two Usage PostgreSQL
cases skipped for their missing/unreachable configured database), 448 focused
writer/profile/tenant tests passed, and all 48 official live PostgreSQL WP2
tests passed without skips. CI contracts and ratchets passed 469 tests; four
license-fetch cases require Bash >=4 and skip on this host's Bash 3. Publication
and task-format parity passed 37 tests. Runtime Bandit matches latest dev's 20
existing findings exactly, with no new findings or scan errors. Independent
range-diff/runtime/docs/OpenAPI and fixture reviews reported no actionable
findings. Strict Docs passed all 212 tests after commit570fb262ac supplied
Git history for renamed ADR060. The three fixture corrections retain
authorization guards and assertions; final Ruff/compileall and diff checks
pass. No runtime guard, required check, or license policy was weakened.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish the verified rebase and merge only after fresh required gates and review pass.
**Success Criteria**: Latest authoritative dev is an ancestor; new head is pushed with an explicit lease; Qodo references that exact head with no unresolved feedback; every required gate succeeds; human Change summary remains verbatim; expected-head merge is read back and task tracking finalized.
**Tests**: Remote ref/PR/review/check readbacks, merge commit verification.
**Status**: In Progress

### October 5 Claims-Dev Rebase

## Stage 1: Preserve Upstream Integration
**Goal**: Replay reviewed WP2 onto authoritative dev `ba553fdc51`.
**Success Criteria**: All 27 reviewed commits retain identical patches; upstream Claims/MediaDB changes and both scope-predicate entries are preserved; WP2 runtime, tests, ADR and API fingerprint remain unchanged.
**Tests**: Clean rebase at `b4f0d013c4`, range-diff and touched-tree comparisons.
**Status**: Complete

## Stage 2: Focused Requalification
**Goal**: Verify shared SQLite/startup integration without changing WP2 behavior.
**Success Criteria**: Profile/Usage, writer/tenant, existing-only SQLite, official live PostgreSQL, CI contracts and strict Docs pass; API fingerprint and Bandit remain unchanged; independent rebase review has no actionable finding.
**Tests**: Existing profile/writer gates plus MediaDB existing-only tests, Python3.12 export, touched-scope Bandit and independent review.
**Status**: Complete

Fresh verification: Profile/Usage 546 passed, with one existing Usage aggregator PostgreSQL skip because `DATABASE_URL` is unset; writer/context/lock-plan/guard/candidate/tenant plus existing-only SQLite 485 passed; official live PostgreSQL WP2 48 passed with no skips; CI contracts/ratchets 469 passed with four local Bash 3 license-fetch skips; strict Docs 212 passed. Ruff, compileall and diff checks passed. Python 3.12 OpenAPI fingerprint remains `5cb6cf6736d7` (2107 paths, 3247 schemas). Runtime Bandit matches the prior reviewed head and unchanged dev touched scope exactly: 20 existing findings, no new findings or scan errors. Independent bounded rebase review found no actionable regression and confirmed upstream-only integration, both predicate entries and all 27 equal patches. No implementation or fixture changes; WP3 remains untouched.

## Stage 3: Publish and Gated Merge
**Goal**: Publish with an explicit lease and merge only after fresh exact-head gates pass.
**Success Criteria**: Latest authoritative dev remains an ancestor; human Change summary stays verbatim; current-head Qodo is clear and all required checks succeed; expected-head merge is verified and task tracking finalized.
**Tests**: Authoritative remote/PR/review/check readbacks and merge verification.
**Status**: In Progress

Before publication, authoritative dev remains `ba553fdc51a16ba04330754671f0c2ee3398e17f` and remote PR head remains `8658dc4b8098bcd1771835ae9a1b51e4b8f0c7dd`. All previous Qodo conversations, reviews and four resolved inline threads are unchanged, pagination is complete, and no review requests changes. Old-head backend, security, coverage, e2e and container gates succeeded; frontend remained queued with no actionable failures. Those statuses do not qualify the new head. Publish with an explicit old-head lease, then require fresh exact-head Qodo and all seven required gates before merging. Human Change summary remains verbatim.

### October 5 Privilege-Snapshot Dev Rebase

## Stage 1: Preserve Reviewed Patches
**Goal**: Replay WP2 onto authoritative dev `61589721bc` without changing runtime behavior.
**Success Criteria**: All 28 reviewed patches remain equal; only the upstream privilege-route snapshot differs from the reviewed tree; runtime, executable tests, ADR and API fingerprint remain byte-identical.
**Tests**: Clean rebase at `da90f7cf01`, range-diff and tree comparison.
**Status**: Complete

## Stage 2: Snapshot Integration Verification
**Goal**: Requalify the only changed fixture and its live privilege registry contract.
**Success Criteria**: Privileges, CI contracts and backend ratchets pass; Python 3.12 fingerprint and runtime Bandit remain unchanged; independent bounded rebase review finds no actionable issue.
**Tests**: Privileges/CI/ratchets, API export, runtime Ruff/compile/Bandit, snapshot parity and independent review.
**Status**: Complete

The earlier October 5 Profile/Usage, writer/SQLite and live PostgreSQL evidence is carried forward because that implementation and its executable tests are byte-identical; these broader suites are not claimed as freshly rerun. No runtime edits or WP3 work are included.

Fresh combined Privileges/CI/ratchet verification initially produced 511 passed, four host Bash 3 skips and one warm-schema guard failure: earlier app clients had already warmed the process memo before the guard installed its spy. The guard passed all four cases alone, but the reduced endpoint-before-guard ordering reproduced the positive-control failure (19 passed, one failed). Clearing the existing schema-verification test cache before warmup retains both assertions and fixes test isolation without changing runtime caching. The exact combined GREEN rerun passed 512 tests with the same four skips; fresh strict Docs passed 212 tests. Runtime/fixture Ruff and compileall, canonical task normalization and diff checks passed. Python 3.12 fingerprint remains `5cb6cf6736d7` (2107 paths, 3247 schemas). Runtime Bandit retains 20 baseline findings with no new findings or errors; guard-file Bandit retains its 10 baseline B101 assertions. Independent rebase and three-line fixture reviews found no actionable issues. Upstream snapshot remains exact; all 28 replayed patches are equal.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish with an explicit lease, then require fresh exact-head Qodo and all seven merge gates.
**Success Criteria**: Authoritative dev remains an ancestor; human Change summary is verbatim; review feedback is resolved and every required gate succeeds; expected-head merge and task finalization are verified.
**Tests**: Remote refs, PR/review/check readbacks and merge verification.
**Status**: In Progress

Authoritative dev is still `61589721bc9e05c2be619a076cf5d575adea3d56`; remote PR head is still `5812eab045186b19d220d9d67ae52c6cde5c8448` before the explicit-lease push. Old-head Qodo is clear, all four threads resolved, and no review requests changes. Old-head security, coverage, e2e and license gates passed, with no actionable CI failures; old-head results do not qualify the new head. Human Change summary remains verbatim.

### October 5 Notes/Chat Documentation Dev Rebase

## Stage 1: Preserve Reviewed Patches
**Goal**: Replay WP2 onto authoritative dev `49cec71190` without changing reviewed behavior.
**Success Criteria**: All 29 reviewed patches remain equal; the only tree delta is the exact three upstream Notes/Chat UX documents; WP2 runtime, executable tests, ADR and API fingerprint stay byte-identical.
**Tests**: Clean rebase at `5e71bf9c27`, full range-diff and tree/object comparison.
**Status**: Complete

## Stage 2: Documentation Integration Verification
**Goal**: Requalify documentation, privilege contracts and CI ratchets after the docs-only upstream merge.
**Success Criteria**: Focused gates pass, runtime static/security and API evidence remains unchanged, and independent bounded rebase review reports no actionable issues.
**Tests**: Combined Docs/Privileges/CI/backend ratchets, runtime Ruff/compile/Bandit, Python 3.12 OpenAPI export and independent review.
**Status**: Complete

Fresh combined verification passed 724 tests (212 Docs plus 512 Privileges/CI/ratchets), with four existing host Bash 3 license-fetch skips. Runtime Ruff and compileall passed across all 27 PR-touched runtime files. Bandit exactly matches the prior 20 baseline findings with zero new findings or scan errors. The fresh Python 3.12 fingerprint remains `5cb6cf6736d7` (2107 paths, 3247 schemas). Independent review confirms all 29 patches are equal, all three upstream documents are byte-identical to dev, and no WP3, instruction or CI-policy changes were introduced.

Earlier October 5 Profile/Usage (546 passed, one environment skip), writer/SQLite (485 passed) and official live PostgreSQL WP2 (48 passed, no skips) evidence is carried forward because those runtime and executable test files are byte-identical; those suites were not freshly rerun for this docs-only upstream change. The prior test-only schema memo reset and both assertions remain unchanged. ADR060 remains governing; no new architecture decision is introduced.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish with a lease against `6fa4502f63`, then require new exact-head Qodo and all seven successful merge gates.
**Success Criteria**: Latest authoritative dev remains an ancestor; the human Change summary remains verbatim; no feedback is unresolved; expected-head merge and task finalization are read back.
**Tests**: Remote refs, paginated PR/review/check readbacks and merge verification.
**Status**: In Progress

Old-head Qodo is clear with all four threads resolved and no changes-requested review. Old-head security, coverage, e2e, container and trusted-license gates passed, backend was running and frontend remained incomplete; no actionable CI failures were present. Those checks do not qualify the new head. TASK-13001.2 remains In Progress until verified merge; WP3 remains untouched.

### October 5 D7 Conversation-Model Documentation Dev Rebase

## Stage 1: Preserve Reviewed Patches
**Goal**: Replay WP2 onto authoritative dev `c2260945ee` without changing reviewed behavior.
**Success Criteria**: All 30 reviewed patches remain equal; the only tree delta is the exact upstream D7 conversation-model document; executable files, ADR060 and API fingerprint stay byte-identical.
**Tests**: Clean rebase at `157218e5fc`, full range-diff and whole-tree/object comparison.
**Status**: Complete

The sole upstream addition is `Docs/Design/2026-10-04-d7-conversation-model.md` (724 lines). Its blob and mode match dev exactly. Excluding that document, the previous and rebased committed trees are identical; no runtime, test, instruction, CI-policy or WP3 change is introduced.

## Stage 2: Documentation and Tracking Verification
**Goal**: Verify the documentation integration and unchanged touched-scope static/security baseline.
**Success Criteria**: Docs/task-format tests pass, runtime lint/compile/security baseline is unchanged, and independent bounded review finds no actionable issues.
**Tests**: Docs/task-format ratchet, runtime Ruff/compileall/Bandit and independent range/tree review.
**Status**: Complete

Fresh verification passed 216 tests (212 Docs plus four task-format checks), with no skips. Ruff and compileall passed across the 27 PR-touched runtime files. Fresh runtime Bandit exactly matches the previous 20 findings (19 low, one medium), with zero new findings or scan errors. Independent review confirms all 30 patches remain equal and the sole tree delta is the byte-identical upstream document.

Previous combined Docs/Privileges/CI/ratchet verification (724 passed, four host Bash 3 license-fetch skips), Profile/Usage (546 passed, one environment skip), writer/SQLite (485 passed), official live PostgreSQL WP2 (48 passed, no skips), guard-file Bandit and Python 3.12 OpenAPI export evidence are carried forward, not freshly rerun. Whole-tree identity outside the upstream document establishes that their executable inputs, prior schema memo reset/assertions and fingerprint `5cb6cf6736d7` (2107 paths, 3247 schemas) are unchanged. ADR060 remains governing.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish with a lease against `47a262cae6`, then require new exact-head Qodo and all seven successful merge gates.
**Success Criteria**: Latest authoritative dev remains an ancestor; the human Change summary stays verbatim; feedback is resolved; expected-head merge and official task finalization are read back.
**Tests**: Remote refs, fully paginated PR/review/check readbacks and merge verification.
**Status**: In Progress

Before publication, old-head Qodo remains clear with all four threads resolved and no changes-requested review. Trusted license passed; remaining required CI is pending or absent, with no actionable failure. Old-head checks never qualify the new head. TASK-13001.2 stays In Progress until verified merge; WP3 remains untouched.

### October 5 Cached Chat-Settings Dev Rebase

## Stage 1: Preserve Reviewed Patches and Upstream Fix
**Goal**: Replay WP2 onto authoritative dev `025627214c` without changing reviewed WP2 behavior or the upstream cached-settings fix.
**Success Criteria**: All 31 reviewed patches remain equal; only the three exact upstream files differ from the previous head; WP2 executable inputs, ADR060 and API fingerprint stay byte-identical.
**Tests**: Clean rebase at `0301768119`, complete range-diff, whole-tree comparison and upstream blob/mode parity.
**Status**: Complete

The upstream delta changes `CurrentChatModelSettings.tsx` to reuse `buildBaseValues()`, adds its cached Save/remount and explicit-clear regression cases, and adds TASK-13452 (122 insertions, two deletions total). All three files match dev byte-for-byte and retain mode `100644`. Excluding those files, the old and rebased committed trees are identical. No backend, instruction, CI-policy or WP3 changes were introduced; the unrelated upstream task is preserved without edits.

## Stage 2: Scoped Verification and Independent Review
**Goal**: Verify integration tracking and unchanged touched-scope backend static/security evidence.
**Success Criteria**: Docs/task-format tests pass, runtime lint/compile/security baseline is unchanged, and independent bounded review finds no actionable issues.
**Tests**: Docs/task-format ratchet, 27-file runtime Ruff/compileall/Bandit, canonical task normalization and independent range/tree review.
**Status**: Complete

Fresh verification passed 216 tests (212 Docs plus four task-format checks), with no skips. Runtime Ruff and compileall passed across 27 PR-touched files. Fresh runtime Bandit exactly matches the prior 20 findings (19 low, one medium), with zero new findings or scan errors. Independent bounded review confirms all 31 patches are equal, the complete tree outside the three upstream files is unchanged, and their blobs/modes match dev. Local frontend tests were not rerun because this checkout has no frontend dependencies; successful required frontend CI on the new published head remains mandatory.

Previous combined Docs/Privileges/CI/ratchets (724 passed, four host Bash 3 license-fetch skips), Profile/Usage (546 passed, one environment skip), writer/SQLite (485 passed), official live PostgreSQL WP2 (48 passed, no skips), guard-file Bandit and Python 3.12 OpenAPI export evidence are carried forward, not freshly rerun. Their executable inputs are byte-identical; the fingerprint remains `5cb6cf6736d7` (2107 paths, 3247 schemas), and the prior schema memo reset plus both assertions are unchanged. ADR check: no new ADR is required for this mechanical integration; [ADR060](../../ADR/085-authnz-membership-writer-transaction-and-version-ownership.md) remains governing because transaction/version ownership is unchanged.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish with an explicit lease against `3c9b42e795`, then require fresh exact-head Qodo and all seven successful merge gates.
**Success Criteria**: Latest authoritative dev is an ancestor; the human Change summary stays verbatim; feedback is resolved; expected-head merge and official task finalization are read back.
**Tests**: Remote refs, fully paginated PR/review/check readbacks and merge verification.
**Status**: In Progress

All seven required gates succeeded for the old pushed head `3c9b42e795`, but none qualify the new head. All four inline threads remain resolved and no review requests changes. Qodo's last completed report still references `47a262cae6`; the single manual review request at 11:29 UTC received `qodo:billing-blocked` because the workspace is out of credits. The user has been notified; do not repeat manual triggers, change billing/settings, purchase credits or waive review while this condition persists. Merge remains prohibited until a fresh exact-head report is inspected and all required gates succeed. The known optional media-ingestion Redis/offline-harness failure and its aggregate remain failed historical checks, with baseline reproduction evidence preserved; neither was relabeled successful or re-diagnosed during this rebase. TASK-13001.2 stays In Progress until verified merge; WP3 remains untouched.

### October 5 Native Chat-Ownership Dev Rebase

## Stage 1: Preserve Reviewed Patches and Upstream Repair
**Goal**: Replay WP2 onto authoritative dev `27ce976387` without changing reviewed WP2 behavior or the upstream native chat-ownership repair.
**Success Criteria**: All 32 reviewed patches remain equal; only the 14 exact upstream files differ from the previous head; WP2 executable inputs, ADR060 and API fingerprint stay byte-identical.
**Tests**: Clean rebase at `3375447652`, complete range-diff, whole-tree comparison and upstream blob/mode parity.
**Status**: Complete

The upstream delta restores native ownership for fresh connected saved normal chats, fences cancelled or stale creation/load, resets selection after accepted New chat navigation, preserves reasoning text, and updates focused frontend regressions and two native-persistence journey oracles. Its plan and TASK-13461 are preserved without edits. All 14 files match dev byte-for-byte and retain their modes (615 insertions, 121 deletions total). Outside those files, the old and rebased committed trees are identical; backend, instructions, CI policy and WP3 are unchanged.

## Stage 2: Scoped Verification and Independent Review
**Goal**: Verify integration tracking and unchanged touched-scope backend static/security evidence.
**Success Criteria**: Docs/task-format tests pass, runtime lint/compile/security baseline is unchanged, and independent bounded review finds no actionable issues.
**Tests**: Docs/task-format ratchet, 27-file runtime Ruff/compileall/Bandit, canonical task normalization and independent range/tree review.
**Status**: Complete

Fresh verification passed 216 tests (212 Docs plus four task-format checks), with no skips. Runtime Ruff and compileall passed across 27 PR-touched files. Fresh runtime Bandit exactly matches the prior 20 findings (19 low, one medium), with zero new findings or scan errors. Independent bounded review found no actionable integration issues and confirmed all 32 patches are equal, the complete tree outside the 14 upstream files is unchanged, and their blobs/modes match dev. Native chat creation uses the existing scoped authenticated client; authorization/quota enforcement remains unchanged. Local frontend tests were not run because frontend dependencies are absent; successful new exact-head required frontend and e2e CI remain mandatory.

Previous combined Docs/Privileges/CI/ratchets (724 passed, four host Bash 3 license-fetch skips), Profile/Usage (546 passed, one environment skip), writer/SQLite (485 passed), official live PostgreSQL WP2 (48 passed, no skips), guard-file Bandit and Python 3.12 API export evidence are carried forward, not freshly rerun. Their executable inputs are byte-identical; the fingerprint remains `5cb6cf6736d7` (2107 paths, 3247 schemas), with the prior schema memo reset and both assertions unchanged. ADR check: no new ADR for this mechanical integration; [ADR060](../../ADR/085-authnz-membership-writer-transaction-and-version-ownership.md) remains governing.

## Stage 3: Publish and Exact-Head Merge
**Goal**: Publish with an explicit lease against `3fc99cd1a1`, then require fresh exact-head Qodo and all seven successful merge gates.
**Success Criteria**: Latest authoritative dev is an ancestor; the human Change summary stays verbatim; feedback is resolved; expected-head merge and official task finalization are read back.
**Tests**: Remote refs, fully paginated PR/review/check readbacks and merge verification.
**Status**: In Progress

All seven required gates succeeded for old head `3fc99cd1a1`, but none qualify the new head. Fully paginated feedback is unchanged: all four threads resolved, no changes-requested review. Qodo remains explicitly billing-blocked after the single manual trigger; do not repeat triggers, change billing/settings, purchase credits or waive review. Its last completed report is for `47a262cae6`, not this head. The historical optional Redis/offline-harness shard failure and its aggregate retain their failed status and existing evidence without repeated diagnosis. TASK-13001.2 stays In Progress until verified merge; WP3 remains untouched.

### November 1 Current-Dev Integration

## Stage 1: Rebase and Preserve Upstream Contracts
**Goal**: Rebase WP2 onto pinned authoritative dev `54b321dcec` without restoring superseded quota or exception ownership.
**Success Criteria**: Preserve the unchanged membership writer/repository/tenant implementation, retain new registration quota and asynchronous hashing tests, and avoid the central/AuthNZ exception import cycle.
**Tests**: Rebase conflict review, runtime upstream-delta comparison, both exception import orders, foundation identity and rollback tests.
**Status**: Complete

The pre-rebase head is preserved on `codex/userprofiles-wp2-pre-nov1-rebase`. Registration tests retain both upstream and WP2 cases. AuthNZ base errors remain centrally owned; `RollbackSignal` now joins them with an identity-preserving AuthNZ re-export. Existing managed transaction handlers and private scope-deletion retry share that class. API generation follows dev's shared `apps/packages/api-types` package rather than the retired frontend-local artifact. The scope-predicate baseline changes only the existing registration predicate's line number. ADR060 remains governing; this integration introduces no new architecture rule or WP3 behavior.

## Stage 2: Requalify the Combined Code
**Goal**: Verify WP2 against the newer persistence, quota, and foundation contracts.
**Success Criteria**: Focused and broader backend regressions, official PostgreSQL fixtures, API comparison, lint/compilation, baseline Bandit and independent integration review pass without weakened assertions or exemptions.
**Tests**: UserProfiles/writer/registration/tenant/SQLite/PostgreSQL suites, exception/foundation regressions, touched Python Ruff/compileall/Bandit, structural boundary and scope ratchets, canonical API export and independent runtime integration review.
**Status**: Complete

The initial 825-test run exposed four failures: two upstream fixture adapters lacked required membership context and two guard cases bypassed dev's positive canonical savepoint identifier restriction. All were reproduced and corrected. Six added driver-command negatives first failed, then an additional uppercase rollback alias exposed the SQL parser fallback; the final guard uses one strict driver pattern and rejects noncanonical parsed rollbacks in the reserved driver namespace. Four ordinary application rollback positives remain supported. Final guard/managed-boundary/exception gate: 241 passed. Final broader UserProfiles/writer/guard/invite gate: 777 passed with 63 structural tests intentionally selected separately; the initial run passed 62 structural cases and the corrected direct-context case passed its scoped pytest rerun. No structural exemption or assertion was removed.

Additional fresh gates: 124 focused writer/registration/tenant/foundation tests, 44 exception/rollback tests, 52 official live PostgreSQL tests, 67 SQLite/federation tests, 253 Docs/task-format/scope/foundation tests, 17 quota-writer tests, three PostgreSQL billing-source tests, and two native storage recovery cases passed. The three upstream fixture adapters retain their original quota, billing, lease and accounting assertions. Ruff and compileall passed for all PR-touched Python files; the scope-predicate baseline is exact. Runtime Bandit matches the pinned dev baseline's 20 findings (19 low, one medium), with zero new findings or scan errors. The fixed-interpreter import-order subprocess has an explicit B603 justification; only pre-existing subprocess findings and pytest assertions remain in that test scope.

Python 3.12 reproduced dev's `69f4ca8a2db0` API fingerprint. The regenerated shared-package fingerprint is `f76f17d0de73`, with 2140 paths and 3316 schemas; the only schema delta is the approved owner-only tenant role. The committed path union is unchanged and rich frontend types were regenerated. Independent bounded runtime and correction reviews found no actionable issues. The membership writer, org/team repository and tenant service are byte-identical to the pre-rebase reviewed head. WP3 remains untouched.

## Stage 3: Publish and Gated Merge
**Goal**: Push with an exact old-head lease and merge only after current-head review and required checks qualify the new head.
**Success Criteria**: Human Change summary remains verbatim, current `dev` ancestry is verified, all current required checks pass, and expected-head merge/readback plus Backlog finalization complete.
**Tests**: Authoritative remote refs, paginated reviews/comments/threads, exact-head CI and merged-state readback.
**Status**: In Progress

On November 1, the requester explicitly replaced Qodo with `superpowers:requesting-code-review`. A fresh independent whole-PR review of `54b321dcec..11d95c2119` now supplies the review gate; the earlier Qodo-credit blocker and current-head Qodo-report requirement are superseded. Validate and address review findings, explicitly rule on declined-to-judge behaviors, and re-review any subsequent runtime changes before merging. This substitutes the reviewer, not the review or CI requirements. All prior required statuses qualify only the previous head, not this rebase. Current dev rules require eight checks, including `E2E Critical (Tier 1 + Journeys)` and the trusted license status; verify all current rules at merge time rather than relying on the older seven-check list.

The first exact-head backend gate exposed four new entries in dev's test-quality ratchet. Local RED reproduced them, and seven assertion-instrumentation cases failed before the test doubles recorded their observations. The corrected tests assert backend method selection together with normalized results, bounded acquisition together with lock-order or persisted-registration outcomes, and exact sanitized HTTP error details. All four affected test files pass (118 tests); repository-wide test-quality enforcement passes with the baseline unchanged. No detector suppression, baseline increase or runtime change was introduced. Touched-test Ruff/compileall and diff checks pass; Bandit has no scan errors or new security issue beyond pytest assertions and unchanged synthetic schema/password fixtures. The independent reviewer is checking this delta as part of the final review.

The whole-PR reviewer identified five compatibility defects and a configuration-dependent timeout assertion. Focused TDD reproduced each: org-admin enrollment in a team the target has not joined; platform-admin transfer from another owner (including transfer to the actor and a true-owner no-op); contention mapped to admin HTTP 500; inactive child scopes blocking removal; and known membership not-found/conflict errors escaping profile mapping. Remediation adds persisted scope identity reads with bounded acquisition or the supplied connection, retains the writer's locked authorization/pointer checks, allows removal-only cleanup from existing inactive scopes without allowing grants, and preserves controlled sanitized 403/404/409/503 responses. Tests pin a restoring nondefault 13-second policy. Re-review found one remaining provisioning-only parent check in organization removal; SQLite and PostgreSQL RED tests confirmed it. Activity-neutral lower-order parent locking now supports removal discovery, while provisioning wraps it with the active-parent requirement. Mixed removal/grant batches remain fail-closed in either order. Independent final review approves all findings and the follow-up correction, with no open issue; no new ADR or WP3 work is introduced.

Fresh verification includes 833 broader tests before the final helper extraction, 185 focused tests after it, all 54 official live PostgreSQL tests, final six SQLite and two PostgreSQL cleanup/provisioning controls, and 17 tracking/scope checks. Full-tree test-quality enforcement passes with the baseline unchanged; Ruff/compileall and diff checks pass. All six remediation runtime files have zero Bandit findings/errors; touched-test warnings are pytest assertions and unchanged existing fixtures. The initial simultaneous PostgreSQL runs collided on the fixture's fixed database name and are not passing evidence; the successful rerun uses the official fixtures serially against a dedicated DSN database, without manual database setup. New-head required CI and expected-head merge/readback remain outstanding.

Review exclusions were explicitly evaluated: WP3 remains deferred, the ADR's nonparticipating-writer version limitation remains accepted, and pre-existing invite/federation accounting redesign is not folded into this membership migration. Existing transaction-safety tests remain required. External-provider and production-load behavior are not claimed verified; remote CI, rules, feedback and merge policy remain coordinator-owned gates.

### November 1 Moderation-Dev Rebase

## Stage 1: Preserve the Approved WP2 Tree
**Goal**: Rebase only this merge candidate onto authoritative dev `61d02ed484`.
**Success Criteria**: All 36 reviewed patches remain identical, with no conflicts or WP2 runtime changes; all eight unrelated upstream paths match dev exactly.
**Tests**: Authoritative remote refs, clean-worktree check, full range-diff and blob/mode comparisons.
**Status**: Complete

Head `00f2e9aa47` is preserved at `codex/userprofiles-wp2-pre-dev61d`. The mechanical replay ends at `403809fc11`; all 36 range-diff entries are equal. Upstream retires unused private Moderation delegates and migrates their tests. Its paths do not intersect WP2, and all other files equal the previously approved tree. ADR060 remains governing; no new architecture decision or WP3 work is introduced.

## Stage 2: Verify Rebase Integration
**Goal**: Requalify the unrelated upstream delta without repeating unchanged whole-PR review or broad suites.
**Success Criteria**: Scoped tests, lint/compile/diff, Bandit and bounded independent review pass; earlier whole-PR approval remains applicable to preserved WP2 content.
**Tests**: Moderation compiler/compatibility/blocklist/user-override tests plus profile commands, membership writer/repository and SQLite concurrency tests.
**Status**: Complete

All 271 scoped tests pass with no skips. Ruff, compileall, diff and ancestry checks pass. Bandit on the sole upstream runtime file has zero findings/errors; unchanged WP2 scan evidence is carried forward rather than claimed rerun. Independent integration review approves with no findings and confirms the complete PR diff, all touched blobs/modes, upstream tree and no remaining repository callers of removed delegates. The executor accepts the prior WP3, version-linearity and bookkeeping deferrals; external private Moderation consumers are upstream-owned with no WP2 dependency, and production-load behavior is not claimed verified.

## Stage 3: Publish and Qualify the New Head
**Goal**: Publish with a lease against `00f2e9aa47`, then merge only after exact-head review and required CI qualify the rebased candidate.
**Success Criteria**: Latest remote dev is an ancestor; the human Change summary is unchanged; all eight current required checks pass; expected-head merge/readback and official Backlog finalization complete.
**Tests**: Current rules/queue mode, paginated review state, authoritative refs, exact-head CI, unchanged summary and merged-state readback.
**Status**: In Progress

MERGE_QUEUE is unset and auto-merge is unarmed. Existing review threads are resolved, no review requests changes, and the requester-selected independent workflow replaces Qodo. Old-head statuses never qualify the new head. Publish once with the tracking checkpoint and preserve the human summary verbatim; keep TASK-13001.2 In Progress until verified merge.

### November 1 Backend Ratchet Remediation

## Stage 1: Reproduce the Exact-Head Failure
**Goal**: Diagnose backend-required run `41341064484` on reviewed head `8d976f1e5a`.
**Success Criteria**: Reproduce the function-size and four endpoint getter violations without modifying any ratchet baseline.
**Tests**: Function-size and service-singleton ratchets; shared busy-response RED test and federation role-ownership characterization.
**Status**: Complete

Local RED reproduced both ratchet failures (21 other tests passed); the new omitted-argument helper regression failed as expected, with 12 characterization/explicit-argument cases passing.

## Stage 2: Preserve Behavior While Removing the Violations
**Goal**: Extract the existing federation role-grant loop and reuse the existing AuthNZ busy-response adapter with live policy fallback.
**Success Criteria**: Assignment verification, manual-versus-managed ownership, transaction boundaries, sanitized logs and policy-derived retry headers remain unchanged. ADR060 continues to govern; no new architecture decision or WP3 work.
**Tests**: Focused federation, endpoint/helper regressions, unchanged-baseline CI ratchets, Ruff/compile/diff and touched-scope Bandit; independent remediation review.
**Status**: Complete

GREEN evidence: 127 focused tests; 165 wider authentication adapter/structural tests; 13 final helper/federation tests after test formatting; and 1006 CI-contract tests passed with one existing host Bash-version skip. Full-tree test-quality enforcement passes with all baselines unchanged. Ruff, compilation and whitespace checks pass. Runtime Bandit matches the pre-remediation head exactly: 11 existing low B106 token-label findings in unchanged `auth.py` lines, zero new findings/errors. The two test files report 25 expected pytest B101 assertions and one unchanged synthetic-secret B105 fixture warning, with no scan errors.

Independent remediation review found no Critical, Important or Minor issue. It verified the extracted role loop is AST-identical, the old method falls from 320 to 294 lines, the helper is 46 lines, and all four getter counts return to their unchanged ceilings. Reusing the existing response adapter is genuine rendering consolidation, not aliases or ratchet suppression. No behavior was declined within this remediation scope; unchanged WP2 and remote qualification retain their earlier review and coordinator-owned gates.

The repository-wide `pytest -q --maxfail=1` attempt was interrupted during collection to set a fixture-managed isolated PostgreSQL DSN. Its safe retry stopped during collection at unchanged `tests/Workspaces/test_workspaces_api.py`: `ModuleNotFoundError: httpx2` (12 skips). This is not a passing full-suite result, and no unrelated dependency or test was modified to hide it. No new PostgreSQL evidence is claimed for the unchanged transaction paths.

## Stage 3: Publish and Qualify the Remediated Head
**Goal**: Push only the reviewed remediation and related tracking, then wait for all required exact-head gates.
**Success Criteria**: Preserve the human Change summary, latest-dev ancestry, resolved feedback and expected-head merge policy; TASK-13001.2 remains In Progress until verified merge.
**Tests**: Fresh authoritative refs, queue/auto-merge state, current required checks and merged-state readback.
**Status**: In Progress

Authoritative dev remains `61d02ed484` and the old reviewed remote head is `8d976f1e5a`; auto-merge is unarmed and MERGE_QUEUE is unset. All old-head statuses remain historical after publication. Preserve the human summary verbatim and publish the bounded reviewed remediation once; do not mark the task Done or merge before fresh required checks succeed.

### November 1 Current-Head Feedback and Chunking-Dev Integration

## Stage 1: Validate All Feedback and Preserve the Reviewed Base
**Goal**: Qualify the conflict-free rebase onto authoritative dev `6bf581da089a7aa6d90440a8801de07f8fdd238b` and validate all 26 Cubic comments on prior head `58d3870f21` as hypotheses, not instructions.
**Success Criteria**: All 38 existing patches remain equal; each thread has a code-backed disposition. Previously approved compatibility/trusted boundaries are not silently redesigned.
**Tests**: Range-diff, upstream path/mode comparison, persisted authority/caller inventory and focused RED regressions for confirmed defects.
**Status**: Complete

## Stage 2: Remediate Confirmed Defects Without WP3 Expansion
**Goal**: Fix validated contention/invite handling, shared-key boundaries, profile command validation, membership/federation invariants and test-evidence gaps in disjoint focused slices.
**Success Criteria**: Preserve public contracts, fail-closed authority and transaction/version ownership; no new trusted bypass, ratchet-baseline increase, policy/settings change or unrelated refactor. ADR060 continues to govern; accepted ADR rationale is not rewritten.
**Tests**: Strict RED/GREEN for each behavioral fix, focused suites and official isolated PostgreSQL fixtures as applicable; unchanged-baseline ratchets, Ruff/compile/diff, touched-scope Bandit and independent remediation/integration review.
**Status**: Complete

Main slice: four SQLite and one federation RED cases preceded the fixes; 113 repository/federation/SQLite tests pass, plus a deterministic official live PostgreSQL race proving a non-default team grant after preflight survives cleanup with no extra profile touch. Three E2E API gating/stable-seed cases pass. Existing ownerless/stale-owner E2E fixture scopes are recreated only through managed deletion/creation; correct fixture scopes retain IDs. Parent lookup reuse keeps the supplied connection. Upstream Chunking qualification passes 428 tests. Main runtime Ruff/compile/diff pass; Bandit has only the unchanged E2E temp-root allowlist B108.

Profile slice: absent actor lock sorting and scalar/dictionary role validation were reproduced RED. Independent review caught an overbroad early abort for invalid scalar roles; eight corrected RED cases prove it would suppress valid bulk fields. The final dictionary-only abort retains ordinary scalar skips and bulk partial success; 99 final role/command tests pass with persisted override, membership and version assertions. Earlier 143-test evidence predates this correction and is not substituted for the final run.

Boundary slice: expired invite scopes keep their sanitized 400 contract; registration, invite redemption, tenant provisioning and shared-key read/write boundaries propagate/map translated transaction conflicts to live-policy 503 responses. Real SQLite rollback/success cases retain bookkeeping, anchors and success-audit assertions. Boundary worker suites pass 129 plus 15 adjacent tests; final sanitizer/SQLite fixture corrections pass 61 tests using real settings, diagnostics and password hashing where applicable.

Shared-key follow-up: all HTTP credential mutations now supply actor context, including both Telegram aliases with persisted platform-admin rechecks. Reject userless principals before provider/storage effects and map busy errors during precheck, acquisition and mutation. OpenAI/oai mutation-lock and sanitization coverage is restored; internal LocalEncryptedSecretBackend optional-context compatibility remains intentional. Final Telegram/shared-key suites pass 171 tests; earlier adapter/repository runs are separate, overlapping evidence.

Test evidence: wrong-connection capability rejection consumes its token, a fresh token succeeds and replay fails; expiry tests now exercise stored expired rows and real SQLite; closed relationship enums are covered. Pure planner tests moved to AuthNZ_Unit (51 pass), away from heavy conftest initialization. Content-keyed single-snapshot scanner cache has deterministic content/root/add/delete invalidation coverage; the full boundary suite passes 74 tests. The exact endpoint-proxy inventory addition does not permit new raw DML or context-free writes. Earlier test-evidence worker suites pass 448 tests.

Final integration/security: 52 official live PostgreSQL tests pass with fixture-managed databases, including the federation race; upstream Chunking has 428 passes. Backend CI-contract group passes 1006 with one existing local Bash-capability skip; 23 size/getter ratchets pass. Full-tree test-quality enforcement passes with its baseline unchanged; all changed Python files pass Ruff and compilation, and diff checks are clean. All 13 changed runtime files match their old-head Bandit baseline exactly (11 low and one medium, zero new findings/errors). Changed tests contain expected assertions and 31 unchanged synthetic-fixture/SQL findings; no new non-assert finding or scan error.

Independent requesting-code-review review approves the frozen remediation and bounded mechanical integration with no remaining critical, important or minor findings. It upholds the evidence-backed rejections for the approved legacy facade (4437219280), invented trusted runtime audit-proof (4437219289), and batch-wide 503 that would hide committed bulk successes (4437219287). Comment 4437219266 is resolved by fixing missed Telegram HTTP actor authorization, while retaining the internal storage contract. Accepted ADR060 is unchanged; WP3/bulk redesign and previously approved unchanged behavior remain outside this review.

Non-green local limits: root full-suite collection remains blocked by unchanged Workspaces import of missing httpx2. Separate upstream WebSocket tests have 185 passes and eight ACP-runner failures because Go is unavailable locally (preaccept 4404, runner unavailable); these are not passes or silently skipped tests. Fresh exact-head remote CI remains mandatory and cannot be replaced by the local evidence above.

## Stage 3: Resolve Threads and Publish One Qualified Candidate
**Goal**: Reply to each feedback thread with evidence, resolve only addressed or technically rejected requests, and publish the reviewed integration once.
**Success Criteria**: Preserve the human summary; latest-dev ancestry, current review/rules and all required exact-head gates qualify before an expected-head merge commit. Keep TASK-13001.2 In Progress until readback/finalization.
**Tests**: Paginated feedback inventory, authoritative refs, queue/auto-merge checks, exact-head CI and merge readback.
**Status**: In Progress

Publication candidate rebases all 38 patches unchanged onto dev 6bf581da089a7aa6d90440a8801de07f8fdd238b; all 32 upstream paths/modes match dev. Remote head remains 58d3870f21 before the explicit-lease push, MERGE_QUEUE is unset, and auto-merge is unarmed. Current rules retain eight required checks and merge commits only. Reply/resolve all 26 reviewed feedback threads with commit evidence, preserve the human summary verbatim, then wait for the new candidate's checks; no merge while any gate is absent, pending or unsuccessful.

### November 1 UX Smoke and Test-Shard CI Remediation

## Stage 1: Diagnose the Exact-Head Failure
**Goal**: Explain UX Smoke Gate job 124990761117 and Shard coverage guard job 124994280729 on 524722d9b5 without widening WP2 runtime scope.
**Success Criteria**: CI logs/artifacts identify a real scenario mismatch, not an assumed flaky test or product authorization failure.
**Tests**: Three failed browser CI attempts; captured UI has two messages and no history-review button, matching the existing one-exchange presentation policy and its tests. All involved frontend paths equal dev. The guard identifies exactly two new Telegram test modules with no shard; the correct local guard reproduces both uncovered paths before relocation.
**Status**: Complete

## Stage 2: Preserve Gate Coverage and Scenario Preconditions
**Goal**: Send the existing real follow-up turn after both Stop outcomes before selecting saved history, and relocate the two uncovered authority tests into existing AuthNZ shards.
**Success Criteria**: One E2E scenario changes; both user questions remain persisted. Retain every recovery, selection, provider payload, regeneration, source-preservation and unsent-draft assertion. Move the Telegram unit and SQLite authority tests into AuthNZ_Unit and AuthNZ_SQLite without changing test-body AST. No UI/runtime, timeout, skip, workflow, shard baseline or ignore changes. No new ADR is required for test-only corrections.
**Tests**: Production frontend build/token-sync/bundle-budget pass; real-server six-case browser gate passes with zero skips, unexpected or flaky results. Existing history presentation/control suites pass 120 tests. Guard RED2 to GREEN0 keeps 869 shards, 5339 test files, four ignored and baseline44 unchanged. Relocated tests and adjacent Telegram API tests pass 48 cases; Ruff/compile/diff pass. Bandit reports only 19 test assertions, no non-assert findings/errors. Full-tree test-quality enforcement passes unchanged baseline. Independent bounded review approves both corrections with no findings.
**Status**: Complete

Explicit verification limit: the bare configured frontend unit attempt includes 2978 test files and was interrupted with exit130 after observing StandaloneHtmlWorkspace's `keeps an extension runtime source-free after standalone metadata dispatch` five-second timeout. The unchanged case passes alone, and the entire unchanged file passes 111/111 with one worker; this does not establish a green broad suite. No unrelated source fix or skip was introduced. The corrected E2E qualifies regeneration of the subsequent saved answer, not direct regeneration of the initial stopped answer; the reviewer exclusion is accepted. Prior unchanged WP2 runtime approval carries forward; WP3 and remote CI remain separate.

## Stage 3: Publish the Reviewed Test Correction
**Goal**: Commit related plan/task evidence and publish one qualified candidate without bypassing any gate.
**Success Criteria**: Human summary unchanged, previous runtime approval preserved, exact-head test remediation approved, queue/unarmed and authoritative refs checked; wait for fresh required CI before merge/readback.
**Tests**: Canonical tracking, diff/Bandit applicability, review and remote readback.
**Status**: In Progress

### November 1 Embeddings-Dev Integration

## Stage 1: Preserve Approved WP2 and Accepted Upstream Records
**Goal**: Rebase onto authoritative dev b4040a6be81e1857292c4bdb8e59812ca0c12800, preserving reviewed runtime/tests and both ADR decisions.
**Success Criteria**: All 40 patches replay; range-diff changes are confined to ADR index context and the already-upstream E2E precondition. Every WP2 runtime/test blob matches a946130dd4. Upstream Embeddings ADR060 stays intact; membership becomes next-sequential ADR085 after checking dev/open PR paths, with rationale unchanged.
**Tests**: Object/mode and range-diff comparisons, duplicate-number/path/publication checks, conflict review.
**Status**: Complete

## Stage 2: Qualify the Bounded Integration
**Goal**: Verify the new Jobs contract/import foundation coexists with WP2 without extending upstream Jobs design.
**Success Criteria**: Preserve upstream helper/baseline changes exactly except the preexisting WP2 predicate-line adjustment. Scoped Jobs/CI/profile/writer and boundary gates pass; published membership ADR matches source, no new security finding or policy edit.
**Tests**: Scoped SQLite/pure Jobs contract/import tests, WP2 regressions, updated quality/shard/CI/Docs checks, upstream-runtime Bandit baseline comparison and independent bounded review. Unchanged broad-suite/live PostgreSQL evidence is carried forward, not claimed rerun.
**Status**: Complete

Qualification: 244 Jobs SQLite/pure import-contract/admission/lifecycle tests pass; 79 PostgreSQL cases are deliberately deselected from this scoped run, not claimed verified. WP2/updated quality tests pass 205 cases; full boundary suite passes 74. The CI folder passes 940 tests with five existing host Bash>=4 skips (four license-fetch isolation cases and one merge-queue license-dispatch case). The updated dev quality checker passes full-tree enforcement with its baseline unchanged. Shard coverage has zero new uncovered files (869 shards, 5349 files, four ignored, baseline44). Upstream runtime compilation passes; Bandit reports one existing medium B608 in Jobs/manager.py:10114 and zero scan errors, on byte-identical accepted-dev runtime blobs.

Identity checkpoint 2fec219ac349cdf9b8bd9f52f0fe685d6da7ba59 supplies Git history for ADR085. All 212 Docs tests pass without skips, including the actual strict MkDocs build; source/published membership records match and preserve the approved rationale. Independent bounded review finds no issues, confirms 122 prior runtime/test/API artifact files and modes unchanged, and independently passes four cold-import audits plus six direct contract checks. Its upstream-internals and WP3 exclusions are accepted: only rebase-induced compatibility is qualified here, with prior unchanged runtime/live-PG evidence carried forward. Earlier non-green broad-suite/local-environment limits remain recorded, not silently converted to passes. Final publication approval will bind the committed checkpoint SHA; no runtime, dependency, instruction or CI-policy change is introduced by this integration.

## Stage 3: Publish One Reviewed Latest-Dev Candidate
**Goal**: Commit rebase/identity evidence and push with a lease against a946130dd4 after queue/remote/summary qualification.
**Success Criteria**: Exact-head independent approval, human summary unchanged, latest-dev ancestry and all fresh required gates before expected-head merge/readback. WP3 stays untouched.
**Tests**: Current rules/feedback/checks and remote readback; task stays In Progress until verified merge.
**Status**: In Progress

### November 2 VZ-Evidence Dev Integration

## Stage 1: Preserve the Approved Tree on Latest Dev
**Goal**: Replay the reviewed WP2 branch onto authoritative dev b9d77af490c9de5d538b51d532bcb19ad2c7c58a.
**Success Criteria**: All 42 patches are range-diff equal. The four upstream VZ evidence/task files match dev exactly; all other committed blobs and modes match approved head 29a4ba6877. ADR085 remains governing, with no new architecture decision or WP3 work.
**Tests**: Full-tree object/mode comparison, disjoint-path and range-diff qualification.
**Status**: Complete

## Stage 2: Qualify Documentation and Tracking
**Goal**: Validate the documentation-only integration without rerunning unchanged runtime remediation.
**Success Criteria**: Docs and canonical task-format tests pass; independent bounded review validates preservation and the final tracking checkpoint. Prior runtime, browser and security evidence applies to identical blobs, not claimed freshly rerun; existing non-green broad-suite limits remain explicit.
**Tests**: Docs suite including strict MkDocs build, canonical tracking tests, diff check and independent requesting-code-review review. No Python or executable test changes mean no newly touched Bandit scope.
**Status**: Complete

Qualification: all 212 Docs tests pass without skips, including the actual strict MkDocs build; four canonical task-format tests pass. Full-tree comparison verifies that all four upstream files/modes equal dev and every other committed object/mode equals approved head 29a4ba6877 before this new two-file tracking checkpoint. All 42 replayed patches are range-diff equal; the upstream paths have no overlap with WP2's changed paths. Independent bounded review finds no critical, important or minor findings and confirms ADR085 rationale/publication parity. Its exclusions are accepted: unchanged WP2 implementation and prior live PostgreSQL/browser/security evidence are carried through exact blobs, not re-audited or rerun; VZ runtime/private receipt authenticity is upstream-owned, while documentation integration is checked; unchanged WP3 stays excluded. GitHub/ref/summary/CI gates remain the coordinator's responsibility. No new Python or executable file is touched, so prior qualified Bandit applies to identical runtime blobs rather than a fresh scan. Existing non-green broad-suite limits remain recorded above. Final exact-SHA tracking review and all fresh remote merge gates remain mandatory.

## Stage 3: Publish and Await Fresh Required Gates
**Goal**: Publish the exact independently approved candidate using a lease against 29a4ba6877 after confirming queue mode, auto-merge state and authoritative refs.
**Success Criteria**: Preserve the human summary; merge only after latest-dev ancestry, exact-head review and all current required checks pass, using merge-commit with an expected-head SHA and readback. TASK-13001.2 remains In Progress until verified merge.
**Tests**: Current rules, feedback, exact-head CI and remote readback. Do not cancel unrelated jobs, dispatch required gates or change policy.
**Status**: In Progress

### November 2 Native-Quota Fixture Integration

## Stage 1: Diagnose Current-Head Storage Failures
**Goal**: Trace gap-verified-8 job125059650783's 19 native-quota failures without relaxing the serving boundary.
**Success Criteria**: Reproduce the SQLite bulk-current failure and identify the first failing managed write using safe diagnostic frames, not raw subprocess output.
**Tests**: Existing bulk-current SQLite regression is RED; a private diagnostic identifies ProfileUserWriteRejected at the fixture org_members INSERT before quota assertions. Remote shard: 19 failed / 936 passed.
**Status**: Complete

## Stage 2: Qualify Test-Only Fixture Repair
**Goal**: Seed ordinary memberships through MembershipWriter and retain intentional legacy NULL/inactive membership states via explicit test-only capability writes.
**Success Criteria**: All existing quota/rollback expected results and cases remain intact on SQLite and official fixture-managed PostgreSQL; no runtime, workflow, dependency, policy or WP3 changes. ADR085 governs unchanged, so no new ADR is needed.
**Tests**: Full native-quota file; managed-boundary tests; unchanged-baseline test-quality enforcement; canonical task tests; touched-test Bandit, Ruff, compile and diff checks; independent bounded remediation review.
**Status**: Complete

Local qualification: the existing bulk-current SQLite case is RED before the fixture repair and GREEN after it. All 52 native-quota cases pass without skips, including 25 live PostgreSQL cases through the official isolated fixtures with the dedicated review DSN. Guard and canonical tracking tests pass 218/218. Full-tree test-quality enforcement passes with its baseline unchanged; the shard guard remains 869 shards, 5349 files, four ignored, baseline44 and zero new uncovered. Ruff, compile and diff checks pass. The outer test AST excluding SCRIPT, all six original SCRIPT assertions and all result payloads are unchanged. Touched-file Bandit reports six existing B101 assertions only; separately scanning the embedded SCRIPT exactly preserves prior finding contexts: six LOW B101, one LOW B106 fixture hash and one MEDIUM B608 dynamic fixture SELECT, with no new finding or scan error. Fresh bare pytest is not green: exit2 during collection after 85849 items and 12 collection skips because unchanged Workspaces/test_workspaces_api.py imports unavailable httpx2. Prior broader frontend and WebSocket limits remain explicit above. Logs are /private/tmp/pr2821-gap8-{red,green-focused,native-full,guard-tracking,root-pytest,quality,shards}.log. Independent bounded remediation review finds no critical, important or minor findings and approves the content for publication, not merge. Accepted exclusions: unchanged whole-PR runtime/WP3, full-repository and broader frontend/WebSocket correctness, and unrelated remote failures are not re-audited; fresh coordinator verification evidence is used rather than duplicating suites; authoritative refs/rules/summary/feedback/CI remain the coordinator's responsibility. The reviewer confirms unchanged executable assertions, cases, payloads and mocks, correct managed setup and explicit legacy-state fixture writes. Final committed-SHA qualification remains required; no runtime or gate changes and no remote retry have occurred.

## Stage 3: Publish Reviewed Candidate and Await Fresh Gates
**Goal**: Publish the independently reviewed test-only repair after verifying authoritative refs and unarmed merge state.
**Success Criteria**: Human Change summary preserved verbatim; latest-dev ancestry, exact reviewed head, feedback and all fresh required gates pass before expected-head merge commit. Prior failed-run retry permissions do not authorize retries of another head or run. TASK-13001.2 remains In Progress until verified merge.
**Tests**: Current branch rules, exact-head CI and GitHub readback. No required-gate dispatch or tracking-only CI invalidation.
**Status**: In Progress

### November 2 Admin-Webhook Fixture Isolation

## Stage 1: Reproduce Exact Current-Head Failures
**Goal**: Diagnose admin-watchlists-webhooks job125078441728 without weakening production egress policy.
**Success Criteria**: Reproduce the same five failures under CI's WORKFLOWS_EGRESS_ALLOWLIST and identify rejection before the intended test branch.
**Tests**: Existing service suite is RED: five failures / 19 passes with CI allowlist; remote shard has five failures / 43 passes. Host-policy rejection precedes both dispatch filtering and private-address checks.
**Status**: Complete

## Stage 2: Qualify Fixture-Local Environment Isolation
**Goal**: Own the webhook unit fixture's allow/deny inputs and host profile, plus the GitHub adapter fixture's API-host inputs, while retaining private-address blocking and all original assertions.
**Success Criteria**: Tests pass under the inherited CI allowlist and hostile external egress inputs; adjacent shard tests and explicit test-owned deny/private/DNS-rebinding cases remain effective. No runtime, workflow, dependency, trusted-policy or WP3 changes. Existing ADR085 governs unchanged; no new ADR is required.
**Tests**: Admin webhook service and full admin-watchlists-webhooks shard; GitHub adapter and complete Ingestion_Sources folder under inherited CI/hostile inputs; quality and shard ratchets; Ruff, compile, canonical tracking, touched-test Bandit; independent bounded review. Existing root-suite and broader frontend/WebSocket limits stay explicit rather than waived.
**Status**: Complete

Local qualification: the exact five CI failures reproduce with the inherited CI allowlist, then all 24 service cases pass after fixture isolation. All 24 also pass with hostile inherited global/workflow allow/deny lists, strict host profile and private blocking disabled externally; the fixture retains private blocking and per-test overrides. The complete 48-case admin-watchlists-webhooks shard passes under CI's allowlist with no skips. Every original test body, assertion and mock has identical AST. Ruff, compile, diff, full-tree quality enforcement with unchanged baseline, canonical task checks (four passed) and shard guard (869 shards/5349 files/four ignored/baseline44/zero new) pass. Touched-test Bandit finding contexts exactly match the original: 72 LOW B101 plus three LOW B105 and five LOW B106 fixture secrets, zero new/errors. Fresh bare pytest remains non-green: exit2 on unchanged Workspaces missing httpx2 after 85849 collected and 12 collection skips. Independent bounded review finds no critical, important or minor findings and approves content publication, not merge. The reviewer confirms identical original AST and Bandit contexts, real private/DNS/rebinding/redirect/denylist checks, and 128 in-memory fixture checks of later overrides and restoration of present/absent values, including exceptional exits. Accepted exclusions: unchanged WP2/WP3 and broader runtime behavior; explicitly non-green root/frontend/WebSocket correctness; unrelated E2E capacity and UI9 causality; duplicate expensive PostgreSQL/broad suites; and coordinator-owned remote refs, queue, human summary, retry authorization and exact-head CI. Final committed-SHA scope qualification is still required. No runtime policy or workflow changes were made.

Separate non-green frontend controls: the current-head UI9 CI failure is VisualPackEditor.test.tsx:3282 (second candidate-review request absent); its identical-input prior shard passed 1505 tests with one existing skip. Fresh affected-file control passes 66/66; full configured UI9 with coverage/default two workers/default+blob reporters exits1, 1501 passed/four failed/one skipped, 171 files passed/two failed. VisualPackEditor passes all 66 inside this full control. Four different local failures are useSpeechHistory's B04 malformed-owned-array test (line135) and useComposerVariantPreference's cross-tab storage update, unrelated-key and invalid-value cases (lines242/260/277, StorageEvent storageArea type errors). Local Node22.16/Bun1.3.5 differs from CI Node20.20.2/Bun1.3.2; these controls neither reproduce nor explain the CI assertion and do not prove harmlessness. E2E Critical failed before tests with browser-download ENOSPC; no retry occurred. Source review approval does not waive any fresh required gate. Logs: /private/tmp/pr2821-webhooks-*.log and /private/tmp/pr2821-ui9-{focused,shard}.log. No local test/server processes remain.

Additional validated fixture failure before publication: gap-verified-4 job125078437734 reports 11 GitHub adapter failures, 1015 passes and one skip. All 11 reproduce under CI's inherited allowlist (11 failed/13 passed in the adapter file), before the intended HTTP-client policy branches. The GitHub-specific autouse fixture owns api.github.com's allowlist and clears inherited global allow/deny plus workflow deny inputs before per-test overrides; the existing transport helper retains private blocking and socket/DNS interception. All original redirect, denylist, metadata-resolution, size-cap and status-propagation assertions remain unchanged. This is the same test-isolation defect category, not a runtime policy change or new architecture decision. The previously exact-head-approved webhook repair is unchanged; qualification of this additional fixture and one batched publication remain in progress.

Additional local qualification: all 24 GitHub cases pass under CI's allowlist, and all 24 pass under hostile inherited allow/deny inputs with strict host profile and private blocking disabled externally. The complete Ingestion_Sources folder plus AdminW shard passes 196 cases with one existing opt-in external-git skip. Final GitHub cases pass 24/24 after two existing Ruff findings are corrected: import order and constant-name getattr replaced by equivalent direct attribute access. All original assertions, cases and mocks remain unchanged; those lint-only edits are the sole AST differences besides the new fixture. Ruff, compile, diff, full-tree quality enforcement with unchanged baseline, and shard guard (869/5349/four ignored/baseline44/zero new) pass. GitHub test Bandit reports the same 58 LOW finding identities/counts: one B404, 49 B101, two B607, two B603 and four B106; all contexts except the reordered subprocess import are identical, zero new/errors. The webhook test blob remains exactly the approved b2f24 blob. Fresh root pytest is still exit2 on unchanged missing httpx2 with 12 collection skips; no full-suite pass is claimed. Full gap-verified-4 was not rerun; unaffected scope and existing non-green limits remain explicit. Logs: /private/tmp/pr2821-github-*.log and /private/tmp/pr2821-egress-combined.log. Independent bounded review finds no critical, important or minor findings and approves content publication, not merge. The reviewer verifies the preserved assertions/mocks/cases/helper AST, prior approved webhook blob and 512 in-memory fixture checks of strict/permissive profiles, later overrides and restoration of present/absent values, including exceptional exits. Accepted exclusions: unchanged WP2/WP3 and broader runtime; full gap4/PostgreSQL/live-network/whole-suite correctness; unresolved UI9/WebSocket/E2E capacity behavior; and coordinator-owned refs, queue, human summary, retry authorization and exact-head CI. Final committed-SHA parent/scope/blob/tracking qualification remains required, and both cab8-specific retry requests become obsolete after publication.

## Stage 3: Publish and Requalify Required CI
**Goal**: Publish only the independently approved exact head after authoritative-ref and unarmed queue checks.
**Success Criteria**: Preserve the human Change summary verbatim, carry unchanged-content approvals and require fresh exact-head CI before merge. Retry requests for an older head must not be exercised after publication. TASK-13001.2 remains In Progress until verified merge.
**Tests**: Current rules, feedback, exact-head checks and expected-head merge/readback. No manual required-gate dispatch or tracking-only CI invalidation.
**Status**: Complete

Verified WP2 merge closeout (2026-11-02): PR #2821 merged at 05:10:16 UTC as
`3ab1ce5d3a49d5a7fd130e8939d55d7639e5a373`. Its verified parents are authoritative
dev `db97dbc7330bbeddc854e6f44a869fb1803a372a` and independently approved exact
head `21dee5349e81d1a821097592f33ea9b4ab4c873f`. GitHub merged-state/commit and
authoritative remote-dev readbacks agree. All eight current required checks
succeeded on that head from the required integration: backend, security,
coverage, frontend, e2e, container, E2E Critical and trusted frontend license.
Rules, latest-dev ancestry, all 30 resolved inline threads, absence of
changes-requested reviews, verbatim human summary and unarmed merge state were
verified before the expected-head merge commit. Exact-head approval is recorded
at https://github.com/rmusser01/tldw_server/pull/2821#issuecomment-6568777659.

The advisory shared-UI coverage 1/16 failure remains explicit: one failed test
with 1927 passed; the local affected file passed 19/19, not the full shard.
Its root cause remains unresolved; evidence is at
https://github.com/rmusser01/tldw_server/pull/2821#issuecomment-6569225730.
Earlier root httpx2 collection, frontend-control and missing-Go WebSocket limits
are not converted to green. No CI retry, gate/settings/policy change or unrelated
product fix was made. This closes WP2's historical publication checkpoints;
TASK-13001.2 is finalized through backlog-py. ADR085 and all WP3 work remain
unchanged. This post-merge closeout changes only the plan and task record; no
Python/executable file is touched and no new Bandit scope is introduced.

## Work Package 3: Typed Pipeline and Effects

### November 2 WP3 Execution Rulings

Tracking: TASK-13001.3; fresh managed worktree starts at dev
`5937f33065c4b5b5b2d0f731d1914c0651532eb5`. The requester approved continuing
the remaining packages and preserving ADR064 over the stale evaluation effect
mapping. These rulings govern Tasks 9-18 where their original examples conflict.

1. Tasks 9-13 create the typed modules in `UserProfiles/pipeline/`, including a
   domain-only `pipeline/error_mapping.py`; do not rewrite live flat contracts,
   error mapping, planner, effects or command service in WP3. New test basenames
   use `test_stage2_` in place of `test_profile_` to coexist with legacy tests.
   WP4 migrates all five adapters atomically, then WP5 removes unused old
   single-update code. No runtime flag, public connection/prepared-result bridge
   or second active production path is permitted. Task 10 may share pure policy
   with the transitional facade (also used by current single updates); this
   behavior-preserving extraction does not activate new command orchestration.
2. The real bulk compatibility owner is `UserProfileUpdateService` in
   `update_service.py`. Task 10 makes it consume pure policy without changing
   target ordering, partial success, transaction ownership or dry-run results.
   Tasks 15/17 preserve its existing final touch and retain that bulk facade;
   never add a second anchor touch or delete the facade wholesale.
3. Every `limits.*` key remains a layered override upsert/null-delete under
   ADR064, not tier-store DML, CUSTOM selection or users-column mutation.
   Invalidate the effective quota resolver after confirmed commit. Keep Task 12
   fencing for actual evaluations configuration writers and the typed required
   effect capability; do not emit it for current profile-limit changes.
4. Task 11 adds a narrow supplied-connection staged interface to the existing
   AuthNZ membership writer: prepare the complete batch, acquire all sorted
   user locks (actor and target included) before higher-order scope/member/
   authority locks, then recheck authority before any mixed mutation. Return
   an internal connection-bound prepared capability whose ordinal execution
   reuses the existing writer DML. Executors consume each prepared membership
   item at its original request position; do not pre-run the batch, reacquire
   per key, duplicate DML, or lock the target ahead of a lower-ID actor.
   The capability is private to AuthNZ integration, not a public profile API.
5. Task 9 first defines the canonical frozen `EvaluationLimitChange` in
   `Evaluations/rate_limit_config_models.py`. Task 12 moves UserTier and
   RateLimitConfig there once, with old imports re-exported for compatibility.
   Do not create duplicate nominal types. Preserve unrelated read contracts.
6. Task 11 owns narrow connection-required override methods and an AuthNZ
   account-lock repository for exact sets on failed_attempts/account_lockouts.
   No rate-limiter increment API, nested transaction, pool fallback or request-
   time schema creation is allowed; authentication counters stay unchanged.
7. Use caller-owned user/membership writes, combine pre/post inherited floors,
   and perform exactly one `max(operation_time, floor + 1 microsecond)` anchor
   touch for every nonempty accepted apply plan, including value no-ops.
   Dry-run/empty plans do not touch. Preserve future timestamps.
8. Reuse `ProfileTransactionGateway.run(callback)`. Raise `_ProfileRollback`
   inside the callback and map outside the awaited gateway. Never retry the
   body, effects or commit. Distinguish entry/body/commit observations for
   metrics rather than labelling every storage error a commit failure.
9. Freeze nested containers and suppress submitted values from repr. All
   ordered evaluation changes share one token and complete-state write;
   duplicate keys retain last-write behavior without intermediate writes.
10. Verification includes every new test (including account-lock executors),
    all touched runtime Python in Bandit/compile, official isolated PostgreSQL,
    and current quality/shard ratchets. No skipped fixture is backend proof.
11. New domain errors contain stable codes/precedence only. Adapters own HTTP
    and caller text; membership-not-found follows the binding compatibility
    matrix (404), not the old 422 mapping. Preserve bulk skips and ordered
    per-key diagnostics.
12. Required workers have finite busy/async deadlines, terminate/kill/reap,
    fatal unreaped-child handling, parent eviction before success and
    applied-generation cache validation. Best-effort storage and effective
    quota cache eviction occurs only after confirmed commit, without swallowing
    cancellation. No `to_thread` timeout substitutes for killable writers.

ADR check: required, proposed
`Docs/ADR/107-userprofiles-typed-transaction-pipeline.md` and
`Docs/ADR/108-evaluations-config-generation-and-worker-ownership.md` record the
two distinct durable decisions. They do not claim unimplemented WP3 behavior
already exists or rewrite accepted ADR064/085 rationale.

### Task 9: Replace open payload contracts with frozen discriminated types

**Files:**
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/__init__.py`
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/contracts.py`
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/error_mapping.py`
- Create: `tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py` (canonical leaf only)
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_contracts.py`

- [x] **Step 1: Write exhaustive immutability and discrimination tests**

Assert recursive immutability, submitted values hidden from repr, ordered duplicates retained, no command contract mode/connection, distinct accepted/applied keys, exactly one touch marker in non-empty apply plans, and stable domain outcomes. Define and test `LockoutConfiguration`, the minimum-data `MembershipSnapshot`, immutable execution identifiers, `ExecutionState`, `ProfileOutcome`, and `ProfileFailureCode` here so later tasks do not invent incompatible shapes.

```python
Mutation = (
    UserFieldMutation | TouchUserVersionMutation | AccountLockStateMutation |
    OverrideUpsertMutation | OverrideDeleteMutation | OrgRoleMutation |
    TeamRoleMutation | TeamMembershipMutation
)
Effect = SetEvaluationLimits | InvalidateStorageQuotaCache
PlanDecision = PlanAccepted | PlanRejected
```

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_contracts.py -q
```
Expected: FAIL because the dormant typed package is absent; live flat contracts remain unchanged under R1.

- [x] **Step 3: Implement complete frozen contracts**

Define explicit fields for every variant. Use `repr=False` for normalized email and other submitted values. `ProfileCommandResult` contains outcome, profile version, accepted keys, applied keys, ordered rejections, stable error code, and optional bounded retry seconds; it contains no HTTP status or caller text. Move taxonomy precedence and stable domain codes into `error_mapping.py` without importing FastAPI; numeric status and caller detail text remain adapter concerns.

- [x] **Step 4: Run and commit**

Run the command from Step 2; expected PASS.

```bash
git add tldw_Server_API/app/core/UserProfiles/pipeline tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py tldw_Server_API/tests/UserProfile/test_stage2_contracts.py
git commit -m "refactor(userprofiles): define typed stage 2 contracts"
```

November 2 qualification: bd24a6588a plus d7ff866114 implement the dormant
contracts. Initial review found three Important compatibility gaps; the
correction preserves 30 closed diagnostic reasons, full active-classifier
precedence, blank request keys and schema-admitted deep payloads. Targeted RED
19fail/8pass becomes GREEN27pass; full contract file127pass. Ruff/compile pass;
unfiltered Bandit82expected test assertions only, zero runtime/nonassert
findings/errors. Boole's independent scoped re-review approves I1-I3 addressed,
no new findings. M1 result-only retry clipping is explicitly deferred to
Task13's central-policy integration, not declared fixed. No active pipeline or
PostgreSQL correctness is claimed by these contract tests.

### Task 10: Extract pure policy and preserve bulk parity

**Files:**
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/update_policy.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/update_service.py` (actual facade)
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_update_policy.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_profile_bulk_command_service.py`

- [x] **Step 1: Write table and property tests**

Cover every catalog type/boundary, admin implied roles, editable-by rules, email normalization, null preference delete, membership payload parsing, duplicate/order preservation, deterministic rejection precedence, numeric limits, and equality with characterized bulk policy results. Keep Hypothesis tests database-free.

Use independent pre-extraction expected tables and actual facade write-sequence
controls. Alias identity and repeated per-item properties establish sharing or
purity, not legacy facade ordering/partial-success parity by themselves.

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_update_policy.py tldw_Server_API/tests/UserProfile/test_profile_bulk_command_service.py -q
```
Expected: FAIL because pure policy does not exist.

- [x] **Step 3: Implement pure functions only**

No database, cache, limiter, logger, clock, FastAPI, or service imports are allowed in `update_policy.py`. The bulk facade consumes the policy decisions but preserves current target ordering, partial success, result shape, dry-run behavior, and transaction ownership.

- [x] **Step 4: Run and commit**

Run the command from Step 2; expected PASS.

```bash
git add tldw_Server_API/app/core/UserProfiles/pipeline/update_policy.py tldw_Server_API/app/core/UserProfiles/update_service.py tldw_Server_API/tests/UserProfile/test_stage2_update_policy.py tldw_Server_API/tests/UserProfile/test_profile_bulk_command_service.py
git commit -m "refactor(userprofiles): extract shared pure update policy"
```

November 2 qualification: c7a29f84d6 extracts one pure implementation and keeps
legacy aliases, with no typed command activation. Focused79pass and complete
nine-file policy/SQLite/facade controls229pass/no skips; independent Nietzsche
spec+quality review approves with no findings. Expected tables are independent
of aliases, and actual facade/SQLite controls preserve partial success, null
limits, permissions, duplicates, connection and final-anchor behavior. Ruff and
compile pass. Unfiltered Bandit56B101 assertions only, zero runtime/nonassert
findings/errors (baseline8assertions). Full-tree quality baseline unchanged;
shard guard869/5351/fourignored/baseline44/new0. PostgreSQL/package release gates
remain pending, not inferred from these bounded controls.

### Task 11: Build the independent planner and typed executor registry

**Files:**
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/planner.py`
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/executor.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/overrides_repo.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/membership_writer.py`
- Modify: `tldw_Server_API/app/core/AuthNZ/repos/rate_limits_repo.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_update_planner.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_mutation_executors.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_account_lock_executor.py`
- Extend existing AuthNZ writer controls and add official-fixture backend controls as needed.

The staged writer/storage handoff is R4/R6 above and is recorded in the task's
execution brief. Preserve old caller signatures/DML through shared internals.
Both preparation and non-touch execution receive the service's same sampled
operation_time for override timestamps and failed-attempt window_start; no
executor clock or new public profile connection/prepared-result API.

- [x] **Step 1: Write planner isolation and executor tests**

Prove the planner performs no write/effect call, loads minimal membership context only for membership keys, fails closed on authorization gateway failure, validates each payload once, emits ordered typed variants, binds exact lock expiry from operation time/config, preserves duplicates, and rejects all-or-nothing. Prove registry duplicate/missing handlers fail before transaction entry.

- [x] **Step 2: Add executor transaction tests**

Assert whitelisted user writes, override upsert/delete, `CALLER_OWNS_ANCHOR` membership delegation, volatile rechecks, account lock exact set semantics on `failed_attempts` and `account_lockouts`, repeated lock idempotence, unlock reset/removal, no rate-limiter calls, one supplied connection, and typed sanitized unique-email/execution failures.

- [x] **Step 3: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_update_planner.py tldw_Server_API/tests/UserProfile/test_stage2_mutation_executors.py tldw_Server_API/tests/UserProfile/test_stage2_account_lock_executor.py -q
```
Expected original RED: missing dormant planner/executor modules; the transitional flat pipeline remains active by R1.

- [x] **Step 4: Implement planner and executor interfaces**

```python
class ProfileUpdatePlanner:
    async def plan(
        self,
        command: ProfileUpdateCommand,
        *,
        operation_time: datetime,
        lockout: LockoutConfiguration,
    ) -> PlanDecision:
        raise NotImplementedError


class MutationExecutorRegistry:
    def validate_plan(self, plan: PlanAccepted) -> None:
        raise NotImplementedError

    async def prepare_memberships(
        self, conn: Any, plan: PlanAccepted, *, operation_time: datetime
    ) -> Any | None:
        raise NotImplementedError

    async def execute_non_touch(
        self, conn: Any, plan: PlanAccepted, *,
        operation_time: datetime, memberships: Any | None
    ) -> ExecutionState:
        raise NotImplementedError

    async def execute_touch(
        self, conn: Any, mutation: TouchUserVersionMutation, value: datetime,
        *, user_id: int
    ) -> None:
        raise NotImplementedError
```

Connection-aware repositories do not call `ensure_tables()`, acquire another connection, catch-and-omit failures, or log raw exceptions.

- [x] **Step 5: Run focused tests and commit**

Run the command from Step 3; expected PASS.

```bash
git add tldw_Server_API/app/core/UserProfiles/pipeline/planner.py tldw_Server_API/app/core/UserProfiles/pipeline/executor.py tldw_Server_API/app/core/UserProfiles/overrides_repo.py tldw_Server_API/app/core/UserProfiles/pipeline/update_policy.py tldw_Server_API/app/core/UserProfiles/update_service.py tldw_Server_API/app/core/AuthNZ/membership_writer.py tldw_Server_API/app/core/AuthNZ/repos/rate_limits_repo.py tldw_Server_API/tests/UserProfile/_stage2_executor_helpers.py tldw_Server_API/tests/UserProfile/test_stage2_update_planner.py tldw_Server_API/tests/UserProfile/test_stage2_mutation_executors.py tldw_Server_API/tests/UserProfile/test_stage2_account_lock_executor.py tldw_Server_API/tests/AuthNZ/integration/test_stage2_profile_executors_postgres.py
git commit -m "feat(userprofiles): add independent planner and mutation executors"
```

November 2 Task11 qualification: source8448ff944cc41102e175e27246dd18b18b614176
adds dormant planner/closed executors, strict connection storage and one reused
staged MembershipWriter DML path. Independent Franklin spec/quality review
approves with zero Critical/Important/Minor findings. Separate overlapping
runs, not one aggregate:39focused pass;529bounded SQLite/policy/facade/writer
controls pass; three new official isolated PostgreSQL controls pass;14existing
PostgreSQL concurrency/account-lock controls pass, all without skips. PG runs
were serial, required-PG/no-Docker with fixture-owned databases and dedicated
basepr13001_wp3_task11_nov2. Ruff/compile/diff pass; complete unfiltered Bandit
88test assertions only, zero runtime/nonassert findings or scan errors, versus
zero-finding runtime baseline. Fulltreequality5355 unchanged baseline and
shard869/5355/fourignored/baseline44/new0 pass. These are bounded qualifications,
not a full-suite or package-release claim. Task13 still owns the transaction
callback, same-time orchestration, rollback mapping, final-touch calculation,
postcommit effects and deferred M1 retry-policy reconciliation.

### Task 12: Fence every evaluations configuration writer

**Files:**
- Create: `tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py`
- Create: `tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py`
- Create: `tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py`
- Modify: `tldw_Server_API/app/core/Evaluations/user_rate_limiter.py:201`
- Create: `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_generations.py`
- Create: `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_process.py`
- Create: `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_boundaries.py`

- [ ] **Step 1: Write generation, cache, and repository-boundary tests**

Test migration/backfill of `reserved_generation` and `applied_generation`, monotonic reservation, one reservation for ordered changes, conditional complete-state write, atomic applied advance, stale-token no-op, default creation, expiry reset, tier upgrade, independent cache instances, reload between reserve/apply, read-failure fail closed, and configuration DML boundary enforcement.

```python
@dataclass(frozen=True)
class ReservedConfigWrite:
    user_id: str
    generation: int
    changes: tuple[EvaluationLimitChange, ...]


@dataclass(frozen=True)
class AppliedConfigWrite:
    generation: int
    config: RateLimitConfig
```

- [ ] **Step 2: Write subprocess lifecycle tests**

Use a child that succeeds, times out, ignores graceful termination, exits with failure, and cannot be confirmed reaped. Assert finite SQLite busy timeout, event-loop responsiveness, soft terminate then hard kill/reap, no late commit, cancellation propagation, sanitized errors, and process-fatal readiness/exit callback on unreaped child.

- [ ] **Step 3: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_generations.py tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_process.py tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_boundaries.py -q
```
Expected: FAIL because generation columns, repository, and subprocess adapter are absent.

- [ ] **Step 4: Implement the repository and killable adapter**

Move `UserTier` and `RateLimitConfig` into `rate_limit_config_models.py` so the repository, subprocess worker, and limiter import one cycle-free contract module. The parent first runs a bounded, killable reservation child that commits the next token. It then runs a separate bounded, killable apply child that reads/merges/writes complete config only while the reservation matches and atomically advances `applied_generation`. A failed reservation or apply consumes at most a token and never reports success. The parent reports success only after child reap and local cache eviction. Cached config is served only after a nonblocking, finite-busy applied-generation read matches the entry; cancellation of that read cannot leave a writer behind. The 60-second TTL is retention only.

- [ ] **Step 5: Route every configuration writer and run tests**

Default row creation, automatic expiry reset, `upgrade_user_tier()`, and Stage 2 use the repository. Tracking and usage tables remain outside this protocol.

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_generations.py tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_process.py tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_boundaries.py tldw_Server_API/tests/Evaluations/unit/test_user_rate_limiter_minute_exact_and_reset.py -q
```
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py tldw_Server_API/app/core/Evaluations/user_rate_limiter.py tldw_Server_API/tests/Evaluations
git commit -m "feat(evaluations): fence rate limit configuration writes"
```

### Task 12 Qualification Checkpoint

Source3b259878d9838228a112de8bb80d2d2b8014daae is independently approved by
Kepler for its frozen4199 base: zero Critical/Important findings and one Minor
warning-evidence limitation. The ledger/expiry details were controller rulings,
not additional requester answers. Separate metadata owns reserved/applied
generations without phantom config; automatic writers recheck current intent;
complete FREE expiry resets and independent generation-validated caches remain
within ADR064's unchanged profile-override authority.

The nine-file source runs110bounded tests without skips,367warnings. Ruff,
compile and diff pass. Unfiltered Bandit reports93B101 assertions plus2B404 and
2B603 low-severity process/import notices, all independently assessed with no
actionable security defect; baseline0, scanerrors0. No zero-findings or pristine-
output claim. Real child timeout/cancellation/ignored-terminate/reap/fatal,
stale-token, atomic snapshot and default/expiry-upgrade race controls are covered.
Full report and review are task-12-report.md and task-12-review.md in the plan's
ignored SDD directory; logs /tmp/task12-final-*.

This checkpoint does not activate the new command pipeline, finishWP3, qualify
newdevb2b7, or claim a broad suite. After source handoff, the controller owns a
qualified current-dev rebase and identity-only ADR number reconciliation before
Task13. Preserve all upstream HTTP/AuthNZ/MCP changes, existing profile quota
authority and per-user evaluations routing. Capture unsuppressed warning details
during that already-required validation rather than rerunning unchanged suites.

### WP3 Current-Dev Integration Checkpoint

The ten-commit WP3 checkpoint was rebased onto authoritative
b2b7d5d2b04256458fe6f33e02a36019e2c46795 with backup
codex/userprofiles-wp3-pre-b2b7. Nine patches replay equally; only the two ADR
index contexts differ. All source objects were unchanged by rebase. Upstream
now owns separate proposed086/087/088 records; our unmerged records move to
089/090, changing only identity/title and current links, with rationale after
the title unchanged. Canonical/published copies match. Upstream records retain
their exact status and bytes; historical checkpoint numbers remain historical.

Separate fresh integrated runs:766SQLite/domain/evaluations/legacy controls
pass with17059warnings;17official serial PG controls pass with174warnings;
216Docs/canonical controls pass with447warnings, including the actual strict
MkDocs build. No skips. The first PG invocation had17setup errors because the
controller percent-escaped a fixture password that its parser does not decode;
correcting that invocation yields the17passes, not a product or fixture edit.
Both logs remain. There is no fresh whole-repository correctness claim.

Warning summaries are retained in /private/tmp/userprofiles-wp3-devb2b7-*.log.
They identify dependency/Python/Pydantic deprecations, existing pytest plugins
configuration, schema-field and dependency-version warnings; none cites a new
Task12 source location. Counts remain explicit, not pristine/harmless claims.
Ruff/compile cover all27changed Python files. Unfiltered Bandit versus exactdev
reports8->319B101 and unchanged2B608 contexts, plus the four independently
assessed low-severity Task12 subprocess/import notices; scanerrors0.

Fresh fulltreequality found one new collector-only signal-error test oracle.
Fixf4f94fcd0087abeb9851908b6105f363a414fd6f adds an actual public-readiness
assertion, preserving the original assertion, real child and cleanup. Its
negative control fails only at the new oracle; the complete process file passes
16tests/44warnings. Fulltreequality then passes5373 with unchanged baseline;
shard870/5373/fourignored/baseline44/new0 passes. Single-file unfiltered Bandit
adds one expected B101 (combined count320), no new nonassert finding/error.
No production, scanner, baseline, timeout, skip or workflow change.

Bounded integration/fix/record review is still required before Task13. Earlier
source approvals carry only identical objects; publication/merge and final
WP3/WP4/WP5 gates remain separate. Task13001.3 stays InProgress.

### Task 13: Implement effect dispatch and transaction-owning command orchestration

**Files:**
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/effects.py`
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/command_service.py`
- Create: `tldw_Server_API/app/core/UserProfiles/pipeline/composition.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/pipeline/contracts.py` (deferred central retry-policy compatibility)
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_command_service.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_effects.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_command_concurrency.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_composition.py`

R1 staging governs these paths: active flat modules and their existing tests
remain compatibility controls until atomic WP4 cutover. The new composition
root/readiness capability is passive and testable; do not wire it into active
startup/adapters yet. Existing schema owners still provision required stores;
runtime handlers/readiness do not ensure tables or initialize cold per-user
evaluations databases. Startup activation moves with the WP4 cutover, not a
feature flag or second active command path. This reconciles the old flat-path
sketch without reducing the final startup/readiness requirement.

Task13 must also close Task9 review M1: preserve the central resolved nonnegative
integer Retry-After value, including86401, instead of clipping results at86400.
No independent retry ceiling or transaction-body retry is introduced.

- [x] **Step 1: Write dispatcher registry and timing tests**

Assert missing/duplicate handlers fail before transaction, required effects run in plan order before commit under timeout, all evaluation changes share one set operation/token, best-effort storage invalidation runs only after confirmed commit, ordinary best-effort failure is sanitized and non-fatal, and cancellation/BaseException is never swallowed.

- [x] **Step 2: Write command state-machine tests with barriers**

Cover stale-first expected mismatch, deterministic plan rejection without write transaction, dry-run accepted/no applied keys, target lock, inner version mismatch, request-order non-touch execution, exact version floor and one final touch, required-effect rollback, commit failure, concurrency conflict, database busy, no post-commit effect after rollback, empty plan preserving version, and cancellation at every boundary. Assert counters for planner rejection, version conflict, concurrency conflict, required-effect failure, rollback code, database busy, commit failure, and best-effort effect failure use only bounded labels.

```python
class _ProfileRollback(RollbackSignal):
    def __init__(self, failure: ProfileCommandResult) -> None:
        super().__init__(failure.error_code)
        self.failure = failure
```

- [ ] **Step 3: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_effects.py tldw_Server_API/tests/UserProfile/test_stage2_command_service.py tldw_Server_API/tests/UserProfile/test_stage2_command_concurrency.py tldw_Server_API/tests/UserProfile/test_stage2_composition.py -q
```
Expected: FAIL because the dormant typed command/effect/composition modules are absent. Existing active facade behavior is not rewritten in this task.
Observed RED and final GREEN evidence are recorded in the Task13 checkpoint below.

- [x] **Step 4: Implement `apply(command)` with rollback outside-context mapping**

The service samples operation time once, performs optional stale read, plans, validates registries/lock set, opens its transaction, locks and unconditionally reads pre-version, rechecks expected version, executes non-touch mutations, computes post candidates and final touch, runs required effects, reads result version, exits/commits, constructs applied keys, then runs best-effort effects. Every known in-transaction failure raises `_ProfileRollback`; the catch that returns its domain failure is outside `async with`.

- [x] **Step 5: Assemble production dependencies and readiness**

`pipeline/composition.py` constructs gateways, registries, clock, metrics sink, and resolved configuration once per composition. Its explicit readiness capability verifies migrations, override tables, handler coverage and existing-store generation readiness before that composition may serve. The WP4 startup cutover invokes it; WP3 does not activate it. Domain modules do not import FastAPI, Chatbooks, endpoint schemas, or audit emitters.

- [ ] **Step 6: Run package verification and commit**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_contracts.py tldw_Server_API/tests/UserProfile/test_stage2_update_policy.py tldw_Server_API/tests/UserProfile/test_stage2_update_planner.py tldw_Server_API/tests/UserProfile/test_stage2_mutation_executors.py tldw_Server_API/tests/UserProfile/test_stage2_effects.py tldw_Server_API/tests/UserProfile/test_stage2_command_service.py tldw_Server_API/tests/UserProfile/test_stage2_command_concurrency.py tldw_Server_API/tests/UserProfile/test_stage2_composition.py tldw_Server_API/tests/Evaluations/unit -q
python -m bandit -r tldw_Server_API/app/core/UserProfiles tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py -f json -o /tmp/bandit_userprofiles_stage2_wp3.json
git diff --check
```
Expected: PASS and no new Bandit findings. Request code review, resolve valid findings, complete Work Package 3, then commit:

```bash
git add tldw_Server_API/app/core/UserProfiles tldw_Server_API/app/core/Evaluations tldw_Server_API/app/services/startup_auth.py tldw_Server_API/tests/UserProfile tldw_Server_API/tests/Evaluations backlog/tasks
git commit -m "feat(userprofiles): add transaction owning update pipeline"
```

### Task 13 Qualification Checkpoint

Source5b5a302024edf8523d2950aa1a389cabb4915a43 adds the dormant typed
transaction-owning service, effects and passive composition, plus existing-store
evaluations routing and eleven-file test/static scope. Central Retry-After M1
is closed: resolved86401 and larger nonnegative integers are not clipped.
One clock, complete membership preparation before version locks, strict supplied
connections, one final floor-based touch, rollback-inside/map-outside and
postcommit-only invalidations remain explicit. Normal profile limits remain
ADR064 local overrides. No active caller/startup migration, flag or bridge.

Independent Chandrasekhar task review approves with zero Critical/Important
findings; unrelated warning debt is Minor and retained. Separate overlapping
runs, not an aggregate:180focusedpass/4048warnings;995compatibilitypass/8298warnings;
94finalboundarypass/410warnings. Final focused/boundary results qualify the last
metadata hardening;995compatibility was collected before that small addition.
No skips or full-repository correctness claim. Report/review are task-13-report.md
and task-13-review.md in this plan's ignored SDD directory; logs/private/tmp/task13-*.

Coordinator official isolated-PG qualification passes4tests/171warnings,exit0
on the exact source. Two prior invocations had4setup errors each (old5432port
unavailable, then wrong default credentials on existing5434cluster). Only the
final privately configured invocation is PG success; both failed logs remain.
Fixtures own UUID databases, credentials are redacted, no container lifecycle
or settings change. These cases qualify the real service, not a positive live
PostgreSQL production-composition/readiness run; that boundary remains explicit
for package review and WP4 activation.

Whole-WP3 touched scope36Python files passes Ruff/compile/diff. Fresh unfiltered
Bandit reports430B101 assertions,3B404/3B603/1B105 LOW assessed process/import/
synthetic-fixture notices and2unchanged MEDIUM B608 contexts from exactdev;
zero scan errors. No new actionable nonassert security defect or suppression.
Quality5378passes unchanged baseline, shard870/5378/fourignored/baseline44/new0.

Warnings remain non-pristine: in addition to retained dependency/Python/pytest
debt, existing evaluations benchmark_cli.py:190 reports an unawaited _evaluate_batch
coroutine and TestDatabaseHelper is not collected because it has an initializer.
These are separate follow-up risks, not silently excluded or declared harmless.
WP3 package review/finalization is still pending; do not start WP4 yet.

### Work Package 3 Completion

**Status: Complete (implementation qualified; not published or merged).**
Tasks9-13 are implemented and individually reviewed. Combined review of f93ec9
found I1: a future override inherited only between membership ordinals was lost.
One fix wave280ba2daad123e10bf8d2edfdf91b551875e6480 returns the existing
same-connection aggregate after each successful membership ordinal, retaining
its maximum before a later removal. Sorted locks, reused DML, request order,
one clock and exactly one final touch remain; shared legacy/bulk writer code
is unchanged. Cost: one aggregate read per typed membership ordinal.

Permanent adjacent add/remove, override-only interleaving and retained-positive
controls require the exact future+1microsecond touch. RED4fail/2pass becomes
GREEN6pass; covering313pass/11225warnings and official serial PG7pass/330warnings
qualify the fix without skips. These overlap earlier runs and are not additive.
Ruff/compile/diff, quality5378 unchanged-baseline and shard870/5378/4ignored/
baseline44/new0 pass. Unfiltered fix Bandit102->121B101 plus identical synthetic
B105/0runtime/errors; no new nonassert findings. Whole-package430B101 plus this
19assertion delta yields449 by preservation, not a newly rerun whole scan.

Lovelace combined review and scoped re-review approve I1 as addressed with no
new Critical/Important finding. Reports wp3-package-review.md and
wp3-fix-wave-review.md in the ignored SDD directory; logs/private/tmp/wp3-fix-wave-*
and/private/tmp/userprofiles-wp3-floor-postgres.log. The positive production-PG
composition gap also has a real official-fixture control:1pass/12warnings,
readyFalse->verify_ready->readyTrue and accepted service dry-run, with no source
change. Initial harness/setup failures remain retained, not green evidence.

Existing warning debt and cross-system limits remain explicit. ProposedADR089/
090 and canonical/published copies retain their rationale; accepted064/085 are
unchanged. No WP4 caller/startup activation, new flag or connection bridge is
introduced. Complete official TASK13001.3 with this evidence before WP4 begins.
Remote CI, human summary, final publication/merge and WP4/WP5 gates remain.

## Work Package 4: Adapter Migration

### WP4 Staging Reconciliation

WP3 is implementation-qualified and officially finalized in TASK-13001.3 at
9dbe68784ae82009ed5e60878f4209f300881bc2; it is not published or merged.
TASK-13001.4 now owns this package. R1's one-active-path constraint governs
the older per-caller migration sequence: Tasks14-15 prepare pure mappings and
compatibility controls without changing live callers. Task16 performs one
atomic five-single-caller plus startup/readiness cutover. There is no flag,
public connection bridge or second active production single-update path.

The existing flat response_mappers.LegacyProfileCommandResult remains unchanged
while old callers and the characterized bulk facade consume it. Task14 extends
that module with separate framework-free adapter-policy decisions/functions;
numeric HTTP presentation and text stay there, never in pipeline domain code.
New tests use unique Stage2 filenames and literal compatibility expectations,
not comparisons that derive expected output from the new mapper itself.

Task15 preserves the actual already-existing bulk caller-owned single anchor;
the old statement that bulk has no anchor is stale, not a reason to add a touch.
It adds only needed characterization/preparation, deferring admin live wiring
to Task16. At that cutover, normalize schema-valid naive profile_version via
normalize_profile_version(..., allow_naive=True) before constructing the
aware-only domain command. Preserve read/query modes and unrelated write routes.

Tasks14-16 and WP5 remain sequential review gates in this isolated branch;
package-qualified commits do not imply a separate published PR per package.
Publication occurs only after actual cutover/removal/release qualification.
Proposed ADR089/090 and accepted ADR064/085 govern; no new architecture decision
or accepted-rationale change is introduced by this staging clarification.

### Task 14: Implement pure caller mappers for the atomic cutover

**Status**: Complete (dormant mapper preparation; live wiring remains Task16)

**Files:**
- Extend compatibly: `tldw_Server_API/app/core/UserProfiles/response_mappers.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_caller_mappers.py`
- Inspect, do not migrate yet: v1/v2 self, admin single, Chatbooks and deprecated email callers and their existing contract/audit tests.

- [x] **Step 1: Write pure mapper matrix tests**

For every domain outcome, assert exact v1 JSON response, v2 nested detail, status, error ordering, retry header metadata, dry-run legacy applied mapping, and empty applied keys for rollback. Assert mappers have no FastAPI imports and return adapter-facing dataclasses.

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_caller_mappers.py -q
```
Expected: new mapper assertions FAIL against `LegacyProfileCommandResult` and endpoint-owned mappings.

- [x] **Step 3: Implement separate public mapper entry points**

```python
def map_v1_self_update(result: ProfileCommandResult) -> LegacyUpdateDecision:
    return _map_legacy_update(result, caller=LegacyCaller.V1_SELF)


def map_v2_self_update(result: ProfileCommandResult) -> V2UpdateDecision:
    return _map_v2_update(result)


def map_admin_single_update(result: ProfileCommandResult) -> LegacyUpdateDecision:
    return _map_legacy_update(result, caller=LegacyCaller.ADMIN_SINGLE)


def map_chatbooks_restore(result: ProfileCommandResult) -> ChatbooksRestoreDecision:
    return ChatbooksRestoreDecision(accepted=result.outcome is ProfileOutcome.SUCCESS)


def map_deprecated_email_update(result: ProfileCommandResult) -> DeprecatedEmailDecision:
    return _map_deprecated_email(result)
```

Keep HTTP numeric constants and response text in this framework-free caller-mapping adapter policy, not in domain modules. Audit remains outside mappers; keep v1 and v2 success audit after successful non-dry-run mapping only at Task16 cutover.

- [x] **Step 4: Record v1/v2 cutover obligations without activating callers**

Defer live route changes to the atomic Task16 commit. There, build `ProfileUpdateCommand` without contract mode, normalize expected-version transport input to UTC, call only `await command_service.apply(command)`, and remove request-owned transaction dependencies. Leave auth/active/verified dependencies and request-level empty-update checks unchanged.

- [x] **Step 5: Run tests and commit**

Run the command from Step 2 and existing self/admin/legacy mapping and audit controls; expected PASS. Run touched-scope lint, compile and unfiltered Bandit with baseline assessment. No PostgreSQL work is needed for pure mapping.

```bash
git add tldw_Server_API/app/core/UserProfiles/response_mappers.py tldw_Server_API/tests/UserProfile/test_stage2_caller_mappers.py
git commit -m "refactor(userprofiles): prepare pure caller mappings"
```

Task14 source f3e5a94c0313cfa3e6f2130a1966eafaa73c56f4 changes exactly the
existing mapper module and one unique test file. Legacy DTO class AST is
unchanged; all five new functions are unused by live callers. Immutable adapter
decisions distinguish legacy JSON, v2 nested detail, plain busy503/exact retry,
global sanitized500, Chatbooks generic rejection and deprecated-email500/header
policy without framework/domain coupling. No redundant caller-mode selector
is introduced for identical v1/admin policy.

RED83fail/1existingDTOpass -> GREEN84pass/390warnings; separate overlapping
compatibility234pass/2703warnings/no skips includes those84 cases. Ruff/format/
compile/diff pass. Unfiltered Bandit with nosec ignored: baseline0, current101
LOW B101 test assertions only, zero runtime findings/scan errors. Full quality
5379 baseline unchanged; shard870/5379/fourignored/baseline44/new0. Goodall
independently approves exact f3e5 source for spec and quality with zero
Critical/Important/Minor findings. Reports/logs task-14-* in the ignored SDD
workspace and /private/tmp retain inherited warning identities and exclusions.
No PG/suite rerun by reviewer, no full-suite/backend/activation qualification.
Task16 still owns UTC transport normalization, one initialized composition,
transaction dependency removal, exact HTTP serialization/audits and all-five
startup cutover. No WP4 completion or publication/merge claim.

Task14 R17 correction is qualified at fc71dc36644284b461798854daffafe1894b4be3.
The original controller note incorrectly assumed v2 dry-run public applied must
be empty. Binding spec203-211/967-970 and unchanged v2 characterization253-299
require accepted keys in order with duplicates, original version and no audit.
One mapper projection now reuses that compatibility decision; canonical domain
applied_keys remains empty for every uncommitted outcome. Existing v2 expected
values and all other mappings/domain/callers/Task15 source remain unchanged.
No public behavior/schema or architecture change is authorized by this fix.

Corrected literal expectations RED2fail/83pass -> covering GREEN118pass/
838warnings, overlapping prior compatibility235pass/2705warnings/no skips.
Ruff/format/compile/diff and unchanged quality5380/shard870 guards pass.
Unfiltered Bandit101->107LOW B101 test assertions, zero runtime/errors. Goodall
scoped re-review marks V2DRY ADDRESSED with zero new Critical/Important/Minor
findings; prior unchanged-content approvals carry, no whole-task restart.
Reports task-14-v2-dry-run-fix-* and matching /private/tmp logs retain evidence.

### Task 15: Prepare admin compatibility and preserve the bulk anchor

**Status**: Complete (characterization only; admin live wiring remains Task16)

**Files:**
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_admin_bulk_characterization.py`
- Inspect/preserve: existing admin service/endpoint, bulk helper/facade and four regression scopes below; live admin migration is Task16.

- [x] **Step 1: Add admin compatibility and bulk anchor tests**

Characterize current admin scope enforcement, successful/dry-run audit metadata, rollback audit refusal, and bulk partial-success/order/shape with exactly one touch only when a profile mutation commits. Prepare any needed pure adapter helpers without switching callers. The new admin `apply(command)`-only assertion belongs to the Task16 atomic cutover, not an intermediate broken checkpoint.

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_admin_profiles_service_update.py tldw_Server_API/tests/UserProfile/test_user_profile_bulk.py tldw_Server_API/tests/UserProfile/test_user_profile_admin_audit.py tldw_Server_API/tests/Admin/test_admin_profiles_endpoint_sanitizers.py -q
```
Expected: a new discriminating characterization may reveal a real gap; do not fabricate RED for behavior already implemented. Baseline bulk already owns its dedicated anchor. Existing tests that are green are preserved controls, not new TDD evidence.

- [x] **Step 3: Prepare admin and preserve bulk for the atomic cutover**

Prepare the exact admin response/audit tuple contract for Task16 live migration. Bulk remains on its characterized facade, uses shared pure policy, opens one transaction per target, routes membership through caller-owned mode, computes one version floor, and performs one final explicit touch after any committed profile change. Change runtime bulk only for a validated gap, never add a second anchor.

- [x] **Step 4: Run tests and commit**

Run the command from Step 2; expected PASS.

```bash
git add tldw_Server_API/tests/UserProfile/test_stage2_admin_bulk_characterization.py
git commit -m "test(userprofiles): characterize admin compatibility and bulk anchor"
```

Task15 source87986bef07cde3cca32e765117344a5e5b1a512a adds only one
14-case characterization file. Runtime and existing bulk anchor are unchanged;
no additional helper or facade redesign was needed. Real guarded SQLite owners
prove exact admin scope/response/preview audit/no-audit failures, duplicate
ordering, mixed bulk one-touch and current accepted value-noop semantics,
invalid scalar-role skips, sorted per-target partial success and persisted
rollback after a real write/touch. Five in-memory negative controls remove
anchor/preview/audit/rollback guarantees and fail discriminating assertions,
then final source without those controls passes.

Baseline four scopes15pass/316warnings; final newfile14pass/3193warnings and
overlapping compatibility127pass/10308warnings/no skips, not an aggregate.
Initial sandbox permission and test-harness assumption failures are retained
separately, not claimed product RED. Ruff/format/compile/diff pass; unfiltered
Bandit47LOW B101 test assertions only, zero other findings/errors. Default
quality5380 baseline unchanged and shard870/5380/fourignored/baseline44/new0.
Carson independently approves exact87986 for spec and quality with zero
Critical/Important/Minor findings. Reports task-15-* and /private/tmp/task15-*
retain warning identities/limits. No PG, full-suite, postcommit audit-delivery
or Task16 activation qualification is inferred. R17's separate v2 mapper
correction must finish before the atomic cutover; this characterization is not
restarted for an unrelated pure mapper projection.

### Task 16: Atomically migrate all five callers and startup readiness

**Status**: Complete (local implementation qualification; publication and release gates outstanding)

November7 qualification supersedes the prior review hold below. Independent
reviewer Mendel approves exact b37a7a97744ab8d5f670e3f65d0f6ab6e10daeee
for Task16 and combined WP4 spec/quality with zero Critical/Important/Minor
findings. Fresh reviewer controls39pass/2926warnings/no skips, full touched
32Python compilation and unfiltered Bandit match current601B101/2B105/1B106/
1B311, zero scan errors; only runtime finding is unchanged LOW lease jitter.
Prior official PostgreSQL8pass is inspected retained evidence, not rerun.
Review report task-16-review.md remains in the ignored SDD workspace. No
latest-dev integration, publication, merge or broad-suite approval follows.

The reviewer could not inspect vanished historical OpenAPI proof files, so
the coordinator regenerated a bounded comparison using the official exporter
and exact git-base overlays for all14 changed runtime modules. Fresh base and
current full schema artifacts are byte-identical:2140paths/3316schemas,
canonical fingerprint49028ea13aabfdf3a0fddb8e2268d17b45f5012e6e90ef6896fe1c53cd908b6f.
Current official export/path-union verification exits0. Base export wrote the
complete schema and fingerprint before exiting2 on a mistaken path-check
argument; identical artifacts plus successful current path check establish
the same path contract, not a clean base invocation. Checked-in fingerprint
f76f17d0... remains non-green at both revisions, not regenerated or waived.
Logs/artifacts /private/tmp/userprofiles-wp4-openapi-* and the in-memory
baseline driver userprofiles-wp4-openapi-recheck.py preserve the full proof.
All earlier warning/lint/format/broad-suite limits remain explicit. WP4 local
completion permits WP5 only after its official task/preflight, while the
single-active-implementer rule still holds. Runtime human summary and later
authoritative-dev integration/remote required gates remain outstanding.

Atomic source5c76ee821f5373d0ad22c15c9f9b750f2a1dbed7 switches all five
callers and explicit API/standalone Chatbooks worker startup to the same verified
pool-bound service. Ordered updates, UTC input normalization, real rollback,
R17 dry-run compatibility, audit/refusal/header boundaries and bulk behavior
remain qualified by separate local controls. Existing startup owner now returns
the actual post-seed canonical pool, not its stale pre-seed local reference.
No runtime flag, request constructor, public connection bridge or request DDL.

The first actual official PostgreSQL adapter control failed during API fixture
startup before its body: readonly readiness queried absent failed_attempts.
A private type/stack-only diagnostic identifies UndefinedTableError at
composition.py130. Earlier service-only fixtures ensured lockout schema after
API startup, masking that missing owner step. R18 requires the existing
AuthnzRateLimitsRepo schema owner at canonical post-seed AuthNZ startup before
composition verification; it does not weaken readiness or invent another DDL
implementation. Follow-up8b8a8e4eba75e980617a0e0c4559c7c61fe9951d adds that
owner call, fixed detached fatal failure/cancellation controls and a sanitized
existing repository failure log. Accepted ADR064/085 and proposed089/090 stand.

Separate overlapping runs, not one aggregate: original full bounded982pass/
23832warnings and lifecycle/e2e99pass/567warnings; R18RED6fail -> focused57pass/
2959warnings, final expanded bounded1098pass/24498warnings/no skips. Actual
original PostgreSQL adapter rerun1pass/13warnings; combined command+adapter
official PostgreSQL controls8pass/384warnings/no skips on exact8b8a source.
Configured existing cluster and official UUID databases only, no lifecycle or
server-setting changes. Logs /private/tmp/userprofiles-wp4-r18-* and task16-*
retain earlier setup/harness failures and warning identities.

Compile/diff/quality5384/shard870 guards pass unchanged baselines. New R18
touched Ruff passes; full Task16 Ruff retains18 existing diagnostics against
19 at base, formatting11 legacy files against16 at base, and the R18 full
format check retains three pre-existing files. These are not clean lint/format
claims. The checked-in OpenAPI fingerprint check is also non-green locally:
checked hash f76f17d0... versus byte-identical base/current actual49028ea1...
(2140paths/3316schemas); generated path check passes. No artifact regeneration
or unrelated formatting cleanup hides this baseline/toolchain limit.

Final whole-WP4 touched-scope security comparison, WP3 record checkpoint
9dbe68784ae82009ed5e60878f4209f300881bc2 through source8b8a, scans all32
changed Python files (25 existed at base). Unfiltered Bandit ignoring nosec
reports base394B101/2B105/1B106/1B311/2B608 and current601B101/2B105/1B106/
1B311, zero scan errors. The sole runtime finding is the unchanged LOW B311
worker lease jitter; no new runtime finding. Both scans exit1 for reported
findings, not clean security scans. Full touched Python compilation exits0.
Evidence: /private/tmp/userprofiles-wp4-final-static.log and matching Bandit
JSON reports. This supplements, not replaces, the per-task security evidence.

Independent Task16/combined WP4 review is not complete. The reviewer hit an
account usage limit before writing any report; no approval is inferred and
author self-review does not substitute. Exact review package and reports remain
in the ignored SDD workspace, ready for an available independent reviewer.
TASK13001.4 remains In Progress; WP5 must not start. This local branch is not
published/merged and has not been rebased onto later authoritative dev576feef,
whose app-scoped service-container/fixture/credential changes need a separate
qualified integration at publication time. Runtime human Change summary is
still outstanding; the verification-only PR3404 waiver does not transfer.

R16 startup ownership: bind one verified composition to its actual initialized
AuthNZ pool after owner migrations, retaining that root on application state.
A read-only pool-bound service accessor never constructs/ensures/opens a
transaction; absent/mismatched/closed/unready capabilities fail closed. Both
standalone Chatbooks Jobs entrypoints explicitly initialize/reuse before
polling, not during restore. No unkeyed global service or six-constructor
rewrite, feature flag, public connection bridge or request fallback. Preserve
worker quiescence and test pool-close policy. Cost if wrong is stale lifecycle/
worker import behavior; require pool identity/repeated startup/closed-pool and
standalone positive/negative controls plus actual backend qualification.

A temporary positive probe at the actual API AuthNZ startup-owner boundary
verifies production composition readyFalse -> verify_ready -> readyTrue with
the same pool; unchanged real v2 TestClient control1pass/170warnings/exit0.
No caller switched, PG executed or permanent regression claimed. Retained
log /private/tmp/userprofiles-wp4-actual-auth-composition-probe.log also contains
an existing optional telemetry PrometheusMetricReader host-keyword TypeError;
not a pristine startup/harmlessness claim. Existing missing-migration refusal
must not be weakened. Detailed inventory is task-16-startup-preflight.md in
the ignored SDD workspace. Proposed089/090 and accepted064/085 rationale stand.

**Files:**
- Modify: `tldw_Server_API/app/api/v2/endpoints/user_profiles.py`
- Modify: `tldw_Server_API/app/services/admin_profiles_service.py`
- Modify: `tldw_Server_API/app/api/v1/endpoints/admin/admin_profiles.py`
- Modify: application startup/composition dependency wiring and its readiness tests, after inspecting the established startup owner.
- Modify: `tldw_Server_API/app/core/Chatbooks/chatbook_service.py:3485`
- Modify: `tldw_Server_API/app/api/v1/endpoints/users.py:549`
- Modify: `tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py`
- Modify: `tldw_Server_API/tests/e2e/test_chatbooks_full_account_media_roundtrip.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_user_profile_legacy_me_update.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_user_profile_deprecations.py`

- [x] **Step 1: Write exact Chatbooks and deprecated adapter tests**

Chatbooks must preserve email-first then sorted-overrides order, remove its outer AuthNZ transaction, count successful restored payloads, and convert every failure to the existing generic `ValidationError` without values. Deprecated email must cover disabled 410 without deprecation headers, request 422, omitted/unchanged 400, normalized success 200 with headers, disappearing target 404, duplicate/concurrency/commit 500, and busy 503 with `Retry-After` only.

- [x] **Step 2: Run tests and verify red**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py tldw_Server_API/tests/UserProfile/test_user_profile_legacy_me_update.py tldw_Server_API/tests/UserProfile/test_user_profile_deprecations.py -q
```
Expected: new assertions FAIL because Chatbooks owns an outer transaction and deprecated email writes SQL directly.

- [x] **Step 3: Migrate all five adapters and startup composition atomically**

Activate the already-qualified composition/readiness at the established startup owner and inject its initialized service into v1 self, v2 self, admin single, Chatbooks and deprecated email together. No direct per-request service/composition construction, request-owned transaction, contract mode or public connection bridge remains on these five callers. Apply Task14/15 exact mappings/audit obligations and UTC transport normalization; leave read/query and unrelated routes intact. Chatbooks calls `ProfileCommandService.apply(command)` directly and maps failure after the service transaction exits. Deprecated email performs the existing no-change check, submits only `identity.email`, has no `Depends(get_db_transaction)`, never issues users SQL, and adds deprecation headers only to a successful response.

- [x] **Step 4: Run adapter and end-to-end tests**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py tldw_Server_API/tests/e2e/test_chatbooks_full_account_media_roundtrip.py tldw_Server_API/tests/UserProfile/test_user_profile_legacy_me_update.py tldw_Server_API/tests/UserProfile/test_user_profile_deprecations.py -q
```
Expected: PASS.

- [x] **Step 5: Run Work Package 4 regression/review gate and commit**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py tldw_Server_API/tests/Admin/test_admin_profiles_endpoint_sanitizers.py -q
python -m bandit -r tldw_Server_API/app/api/v1/endpoints/users.py tldw_Server_API/app/api/v2/endpoints/user_profiles.py tldw_Server_API/app/services/admin_profiles_service.py tldw_Server_API/app/core/Chatbooks/chatbook_service.py -f json -o /tmp/bandit_userprofiles_stage2_wp4.json
git diff --check
```
Expected: PASS and no new Bandit findings. Request code review, resolve valid findings, complete Work Package 4, then commit:

```bash
git add tldw_Server_API/app/api tldw_Server_API/app/services/admin_profiles_service.py tldw_Server_API/app/core/Chatbooks/chatbook_service.py tldw_Server_API/tests backlog/tasks
git commit -m "refactor(userprofiles): complete stage 2 adapter migration"
```

## Work Package 5: Removal and Gates

**Status**: Complete (local implementation qualified; runtime publication and merge gates remain open)

R19 resolves the Task17 self-conflict against the binding bulk-preservation
spec: reject UserProfileUpdateService from single-update callers, not the
retained bulk facade itself. Permit only its actual definition and exact
inventoried bulk call boundary, not the entire mixed admin module. Canonical
typed modules remain under pipeline; remove obsolete flat modules rather than
moving qualified types or adding compatibility exports/connection/mode shims.
Inventory unique direct-service test behavior and port it before deletion.
Actual complete touched Python paths, including tests/startup/workers, govern
security scope; the older example command is not an exclusion list. No new
architecture decision: accepted ADR064/085 and proposed089/090 still govern.
WP4 local completion is bbf442c3c7629d0297c42b7a934205b13dbdc3c4 with scoped
independent approval; latest-dev integration and runtime publication/release
gates remain outstanding. Task17 removal, architecture-gate repairs and the
approved standalone lifetime are qualified at e5d42e5db4, with I5 independently
closed after the actual worker and full affected scope passed. Task18's broader
release gates remain outstanding; M1/M3 minor debt is retained below. Separate
TASK15413's reviewed verification candidate is published and awaiting fresh
required CI. No WP5 completion, release, runtime publication or merge claim.

### Task 17: Remove transitional single-update paths and enforce architecture boundaries

**Status**: Complete (local removal and integrated qualification, not release).
At e5d42e5db41b3f0ff01752c7bc0dd0f218ab6757, Task17.2 ownership fixes are
independently accepted and Hume's focused Task17.3 assessment closes I5.
The exact original collection/worker discriminator passes1/1539deselected,
14warnings/11.62s; complete original affected scope passes1540/noskips/errors,
67546warnings/955.34s, exit0. Final official five-file PG scope passes15,
72warnings/noskips/36.39s. No fixture/budget/baseline relaxation; warnings
remain explicit, not harmless or blanket baseline-attributed. M1 inherited
warning/lint/format debt and M3 completed-task receipt retention remain minor
quality findings for final triage. Task18, final whole-branch review, runtime
human summary, publication/current required CI and verified merge remain open.

Historical removal checkpoint (not the current qualification): source-only
commit8eb7a92dd2f473743eca0fb465461d940dc7d5ee was based on
a8417eebd0fc76736e61e0ec5bf57502d244ea2f and changes exactly28 approved paths.
The original-path affected selection has1434 passing bodies and one unresolved
Chatbooks provider-loop teardown error (exit1,65576 warnings), not a green gate.
Hume completed scoped round2 review; Jason is idle and no source author is
active. Overall Task17 qualification remains incomplete because I5 is open.
Subsequent scanner-only fixes2c95 and134e8db3acce10c138d1a1c47ba935387a2693b3
retain every removal/consumer oracle. Round1 independently closes facade-owner
and execute-alias gaps; scoped round2 accepts captured enclosing import/metric
alias repairs, with no new findings. I1-I4 are addressed, I5 Important and M1
warning/format debt remain. Final two-file control210pass/642warnings;
full affected selection remains non-green from the retained lifetime error.
Official two-file PostgreSQL supplement at8eb has5pass/28warnings/no skips,
not the final release matrix. Read-only paired BASE/current collection controls
and a matched-task trace identify cold standalone startup creating a periodic
provider task later drained after its loop stops. Current-dev ADR021 container
and canonical Provider_Credentials lifetime integration must resolve that
producer/owner boundary; no global-stop or fixture-cleanup weakening is allowed.
The requester approved the focused outer-owned lifetime reconciliation on
November7; the bounded spec is
`Docs/superpowers/specs/2026-11-07-userprofiles-standalone-owner-reconciliation.md`.
Tasks17.1-17.3 below implement and qualify that approval. No lifetime source or
Task18 release claim is made at this checkpoint.
PR3404 separately published exact reviewedba74 oncb70 with220integratedUIpass;
fresh required CI is pending, no merge, no runtime-summary waiver transfer.
The extracted brief, R19 and the post-cutover dependency inventory govern
structural RED before removal, behavior replacement and complete affected
qualification. Controller owns independent review, records and later official
serial PostgreSQL/release gates. No Task18 source or runtime publication yet.

**Files:**
- Retain and narrow: `tldw_Server_API/app/core/UserProfiles/update_service.py` as the bulk-only facade
- Modify: `tldw_Server_API/app/core/UserProfiles/__init__.py`
- Modify: `tldw_Server_API/app/core/UserProfiles/README.md`
- Modify: `tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py`
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_import_boundaries.py`
- Remove or rewrite: tests whose only purpose is direct `UserProfileUpdateService` behavior

- [x] **Step 1: Write structural gates before deletion**

Use AST/import inspection to reject FastAPI in UserProfiles domain modules, `UserProfileUpdateService` in single-update callers (R19's exact bulk-only exception remains), `apply_with_connection`, prepared-result contracts, caller direct profile SQL, unapproved users/membership/evaluations config DML, pool acquisition from connection-aware methods, and unbounded/high-cardinality metric labels.

```python
FORBIDDEN_SINGLE_UPDATE_NAMES = frozenset({
    "UserProfileUpdateService", "apply_with_connection", "PreparedProfileUpdate",
})
DOMAIN_FORBIDDEN_IMPORT_PREFIXES = ("fastapi", "tldw_Server_API.app.api")
```

- [x] **Step 2: Run structural tests and enumerate every remaining dependency**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_import_boundaries.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
```
Expected: FAIL with exact remaining transitional imports/calls, then PASS only after all are migrated or deleted.

- [x] **Step 3: Delete transitional implementation and update module documentation**

Remove obsolete single-update implementations and direct-behavior tests superseded by pure policy, planner, executor, and adapter tests. Retain `update_service.py` and meaningful bulk compatibility tests. Document transaction order, rollback rule, profile-version algorithm, membership writer ownership, current layered quota authority, evaluations fencing, best-effort cache limitation, metrics, and five public adapter boundaries.

- [x] **Step 4: Run imports and compile checks**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_import_boundaries.py tldw_Server_API/tests/UserProfile/test_profile_write_boundaries.py -q
python -m compileall -q tldw_Server_API/app/core/UserProfiles tldw_Server_API/app/core/AuthNZ tldw_Server_API/app/core/Evaluations
```
Expected: PASS with no transitional single-update name or import remaining; the exact R19 bulk-only boundary is intentional.

- [x] **Step 5: Commit**

```bash
git add -A tldw_Server_API/app/core/UserProfiles tldw_Server_API/tests/UserProfile
git commit -m "refactor(userprofiles): remove transitional update pipeline"
```

- [x] **Step 6: Resolve retained integrated-lifetime qualification blocker**

I5 is addressed by Tasks17.1-17.3, not waived by observed BASE provenance
or passing test bodies alone. Reconcile current-dev owner interfaces and the approved
focused lifetime design through Tasks17.1-17.3; preserve borrowed/shared app
resources, canonical module identity and live-loop cleanup. Require the actual
worker collection-context discriminator and original complete affected
selection to pass after the remedy, with independent review. Do not stop shared
globals, clear task tracking or weaken fixture drain guarantees to hide it.

### Task 17.1: Integrate Current-Dev Owner Interfaces

**Status**: Complete (compatibility only; I5 remains open). Source
5374689bc8d50c457916bcd40a12865e0a70ae2a independently Sagan approved with
no new C/I/M findings. All32 patches replayed (31equal, one contextual change)
and two explicit compatibility commits;825 upstream physical paths, ten combined
paths and two extra consumer/control paths are reconciled with no unexplained
object/type/mode loss. Final394 scoped tests and separate6 official PG tests
pass, with6272/37 warnings retained. Whole605-file compile passes; inherited
Ruff/format/security debt is differential, not a clean scan or broad-suite claim.
**Stage goal**: bring the unpublished runtime branch
onto verified devcb70f0c5d134ac585c70fc30b5a99bf0ced98562 without losing either
side's reviewed behavior. No ownership remedy is mixed into this stage.

**Files**: resolve `tldw_Server_API/app/services/startup_auth_runtime.py` and
`tests/Services/test_startup_auth_runtime.py`; reconcile canonical provider
imports/stubs and the physical repository inventory; port only the upstream
single-lock rollback fault in `tests/UserProfile/test_user_profile_updates.py`
to the real typed final-touch owner. All test paths are under tldw_Server_API.
Read `/private/tmp/userprofiles-wp5-currentdev-owner-preflight.md` first.

**Interfaces**: preserve current-dev `initialize_auth_runtime_services(...) ->
None` and `app.state.services`, then publish the verified profile capability
from the canonical post-seed pool. Do not restore AuthRuntimeHandles, captured
pool handles or deleted test reset helpers. Existing provider aliases must
resolve to the canonical Provider_Credentials implementation. Preserve exact
set-state account locks, existing bulk behavior and both upstream lock tests.

- [x] Record clean pre-integration HEAD and replay only this branch's commits
  from b2b7d5d2b04256458fe6f33e02a36019e2c46795 onto the supplied dev object.
  No remote push, shared tracking-ref mutation or unrelated worktree change.
- [x] Resolve the two predicted textual conflicts by retaining the current-dev
  no-handles API and adding only verified capability publication. Inspect any
  unexpected conflict before widening scope. Preserve all ADR index entries
  and Proposed089/090 status; no collision exists at the supplied dev object.
- [x] Run the specific startup/container/structural/account-lock controls.
  First demonstrate the stale upstream fault-injection failure, then port its
  target while keeping the exact non-200/persisted-unlocked assertions.
- [x] Record range-diff/context differences and whole-tree object/type/mode
  preservation, complete touched Python Ruff/compile/Bandit and unchanged
  quality/shard ratchets. Current-dev text merge is not lifetime qualification.
- [x] Commit only necessary compatibility source/tests; hand off exact source
  and preservation evidence for bounded independent integration review.

### Task 17.2: Implement The Approved Outer Owned Lifetime

**Status**: Complete at e5d42e5db4 after Epicurus scoped review. Initial source
737844 plus one five-file fix addresses actual partial-native cleanup and
interleaved foreign-provider reuse; final196bounded controls pass. The new test
format/evidence discrepancy is corrected; no new Critical/Important finding.
Complete cumulative17file scans retain2inherited Ruff/8inheritedformat files,
540B101+2B105 test findings and0runtime/security scan errors. No clean whole
scan claim. R24 places the new test in the unchanged startup shard.
**Stage goal**: make actual standalone startup and
cleanup share one explicit owner while polling functions only borrow readiness.

**Files**: create focused
`tldw_Server_API/app/services/standalone_profile_runtime.py`; modify
`core/UserProfiles/pipeline/composition.py`, `services/startup_auth.py`, both
`services/core_jobs_worker.py` and `core/Chatbooks/services/jobs_worker.py`,
and narrowly necessary creation/cleanup plumbing in `core/AuthNZ/database.py`
and canonical `core/Provider_Credentials/llm_provider_overrides.py`. Those
abbreviated paths are under tldw_Server_API/app. Tests belong at existing
startup/composition/Chatbooks/provider ownership boundaries plus a focused
`tests/Services/test_startup_standalone_profile_runtime.py` under tldw_Server_API
(R24 filename reconciliation; test bodies unchanged, existing CI glob covers it).
Add `tests/AuthNZ/integration/test_stage2_standalone_profile_owner_postgres.py`
for real cold/borrowed/partial-start pool ownership using official fixtures;
source implementer writes/compiles it, coordinator executes PostgreSQL serially.

**Interfaces**: `standalone_profile_runtime()` is a Services async context
manager yielding the verified ProfilePipelineComposition. Add a read-only
`require_initialized_profile_pipeline(pool)` composition lookup returning that
root, and reuse it in the existing service lookup. Pollers read the canonical
container pool and require its published root; no getter-driven cold startup.
Both standalone process entrypoints wrap their polling lifetime in the context.
Existing zero-argument getters and legacy provider APIs retain their contract;
internal typed ownership handles/identity checks may bridge actual creation to
its matching cleanup. Internal fields are implementation choices within this
one review unit, not new public APIs or another service registry.

- [x] Write failing success/failure/cancellation and borrowed-owner controls,
  including a real periodic provider task, partial startup, a replaced pool/
  task/container, and no-job-acquisition-before-readiness for both pollers.
- [x] Implement the focused context and actual creation/ownership plumbing.
  Never infer cleanup authority just from missing profile state, stop shared
  globals, change fixture drain semantics or silently clear a failed task.
- [x] Keep cold startup schema work with the AuthNZ owner and verified profile
  publication after post-seed reacquisition; requests/pollers do not repair DDL.
  Preserve actual ASGI lifecycle ordering and canonical provider alias identity.
- [x] Run owner-focused and adjacent provider/startup/container/worker controls
  within normal bounds. Compare complete touched-scope Bandit contexts and
  unchanged lint/quality/shard policy; no unapproved test skips or timeouts.
- [x] Commit owned source/tests and request independent spec/quality review.
  No Task17/I5 closure or release claim until Task17.3's actual gates pass.

### Task 17.3: Qualify The Integrated Lifetime And Close I5

**Status**: Complete at exact e5d42e5db4, Hume independently accepts I5 closure
with0newfindings and retained M1/M3 minor debt. Raw logs/JUnit and exact runner
inputs: /private/tmp/userprofiles-wp5-worker-e5d42e5db4.log and
/private/tmp/userprofiles-wp5-affected-e5d42e5db4.log; full1540cases have
0failures/errors/skips. No duplicate isolated run substitutes for this proof.
**Stage goal**: prove the actual failing lifecycle is
resolved without weakening ownership or losing public behavior.

- [x] Run the exact original affected path-list collection with only the
  live-worker item selected, using a fresh supported native lock directory.
  Then run the same complete selection without -k; preserve all prior failed
  logs and report actual skips/warnings/exit codes. Isolated passes are not a
  substitute, and observed baseline inheritance is not a waiver.
- [x] Qualify startup/body failure, cancellation, real live-loop task drain,
  both CLI entrypoints, borrowed/shared-owner survival and stale-owner cleanup.
  Preserve current-dev lock regressions, root/container identity and no-request
  DDL boundaries. Coordinator owns official isolated PostgreSQL execution;
  workers do not provision/run PG or duplicate broad suites.
- [x] Have the independent reviewer assess I5 on exact integrated source and
  this evidence. Complete Task17 only with no unresolved Important finding.
  Task18 privacy/full backend/OpenAPI/security and final whole-branch review,
  human runtime summary, publication/current required CI and verified merge
  remain mandatory and are not inferred from this local qualification.

### Task 18: Run cross-backend, privacy, OpenAPI, and security release gates

**Status**: Complete (local release qualification at `3efb0f7f82`; not a publication or merge claim).
Coordinator owns final official serial backend/public exporter qualification,
task/parent finalization and external publication/merge gates. Source implementer
must not duplicate those broad runs or mark tracking Done. No new ADR is needed
for release tests or bounded receipt pruning; ADR021 and the approved Nov7
ownership design remain binding, accepted064/085 and Proposed089/090 unchanged.

**Files:**
- Create: `tldw_Server_API/tests/UserProfile/test_stage2_privacy.py`
- Modify: `tldw_Server_API/tests/UserProfile/test_stage2_caller_characterization.py`
- Modify: relevant OpenAPI snapshot/contract tests discovered by `rg -n "openapi" tldw_Server_API/tests`
- Modify narrowly: `tldw_Server_API/app/core/Provider_Credentials/llm_provider_overrides.py`
  and its existing provider/Services ownership controls for retained M3 below
- Modify: Work Package 5 Backlog child and `TASK-13001`

- [x] **Step 0: Resolve retained new lifetime-quality finding M3**

Prune completed successful/consumed demand-task receipts during the standalone
owner's lifetime rather than retaining every completed task until process exit.
Use focused deterministic RED/GREEN controls. Preserve pending work and observable
failure/cleanup evidence, conflict detection, newer-owner identity and final live-
loop drainage. No general manager, history cap, timeout/epoch/global reset, new
policy or failure-tracker clearing. This bounded correction implements the
existing ownership design; M1's inherited broad warning/format debt remains
visible for final triage rather than unrelated cleanup churn.

- [x] **Step 1: Add end-to-end privacy and metric-label tests**

Inject a unique email, username, synthetic secret, and absolute database path through unique conflict, database busy, membership failure, effect timeout, commit failure, and unexpected gateway failure. Capture lower-layer through adapter logs/results and assert none of those values appears. Assert metrics contain stable bounded labels only.

- [x] **Step 2: Run all focused SQLite suites**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile tldw_Server_API/tests/AuthNZ/unit tldw_Server_API/tests/AuthNZ_SQLite tldw_Server_API/tests/Evaluations/unit tldw_Server_API/tests/Chatbooks/test_chatbooks_full_account_import_restore.py tldw_Server_API/tests/Admin/test_admin_profiles_endpoint_sanitizers.py -q
```
Expected: PASS.

- [x] **Step 3: Run PostgreSQL integration gates**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/AuthNZ_Postgres/test_user_profile_version_locking_pg.py tldw_Server_API/tests/AuthNZ_Postgres/test_profile_update_pool_capacity_pg.py tldw_Server_API/tests/AuthNZ_Postgres/test_admin_lock_in_request_transaction_pg.py tldw_Server_API/tests/AuthNZ_Postgres/test_membership_writer_concurrency_pg.py tldw_Server_API/tests/AuthNZ_Postgres/test_membership_scope_delete_concurrency_pg.py tldw_Server_API/tests/AuthNZ_Postgres/test_orgs_teams_pg.py tldw_Server_API/tests/AuthNZ/integration/test_authnz_orgs_teams_repo_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_registration_role_membership_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_stage2_profile_executors_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_stage2_profile_command_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_stage2_profile_adapter_cutover_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_stage2_standalone_profile_owner_postgres.py tldw_Server_API/tests/DB_Management/test_chacha_per_call_handles_postgres.py -q
```
Expected: PASS against PostgreSQL. A local environment skip is recorded but does not satisfy the merge gate; required CI checks must pass.

- [x] **Step 4: Compare public OpenAPI and exact caller fixtures**

Regenerate the application OpenAPI through the existing project test helper and compare the v1/v2/admin/deprecated operations and response schemas. Run the full characterization table and verify only the approved non-200 rollback correction differs from legacy runtime behavior.

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/UserProfile/test_stage2_caller_characterization.py tldw_Server_API/tests/UserProfile/test_user_profile_v2_contract.py tldw_Server_API/tests/UserProfile/test_user_profile_deprecations.py -q
```
Expected: PASS with exact status/body/header/audit fixtures.

- [x] **Step 5: Run final static and security gates**

Run:
```bash
source .venv/bin/activate
python -m compileall -q tldw_Server_API/app
python -m bandit -r tldw_Server_API/app/core/UserProfiles tldw_Server_API/app/core/AuthNZ/profile_version.py tldw_Server_API/app/core/AuthNZ/membership_writer.py tldw_Server_API/app/core/AuthNZ/database.py tldw_Server_API/app/core/Evaluations/rate_limit_config_repo.py tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py tldw_Server_API/app/api/v1/endpoints/users.py tldw_Server_API/app/api/v2/endpoints/user_profiles.py tldw_Server_API/app/services/admin_profiles_service.py -f json -o /tmp/bandit_userprofiles_stage2_final.json
git diff --check
```
Expected: zero compile failures, no new Bandit findings, and clean diff check.

- [x] **Step 6: Review, finalize tracking, and commit**

Request a final independent review focused on rollback/commit ordering, total lock order, generation fencing, privacy, contract drift, and missing writer paths. Resolve every valid issue and repeat affected gates. Complete the Work Package 5 Backlog child and `TASK-13001` with verification evidence, CI links, known cross-system limitation, touched files, and final summary.

#### November 7 Release And Final-Review Checkpoint

Source `2e3aff52f8` adds actual lower-layer privacy/metric controls and prunes
completed consumed demand receipts; independent review accepts M3 and reports
no new findings. The test-only endpoint consumer port `9b48256b1d` restores
actual fixture/container/root readiness before HTTP without an outer transaction
bridge or changed response oracles. Its independent bounded review passes.
The complete original six-path mixed-backend release selection at that head
passes 3932 cases, no failures/errors/skips, with 82974 warnings. Earlier failed
consumer runs remain retained as RED evidence, not hidden or called harmless.

Actual complete-archive OpenAPI comparison at `2e3aff52f8` versus exact dev
`cb70f0c5d1` has equal schemas, paths, generated union and six relevant HTTP
operations/20 transitive references. Both official committed-fingerprint checks
fail with the same drift; this is not a green fingerprint gate or regenerated
artifact. Later fixes do not change public schemas/adapters, but the comparison
is not claimed to have been rerun at their heads.

The final independent whole-branch review at `9b48256b1d` found three Important
gaps: legacy nondefault evaluations stores were not upgraded before readiness,
pretransaction reads bypassed the acquisition budget, and volatile membership
preconditions could precede the locked version conflict. One remediation wave
produced `ffeb98f481` and `c5ef45e13d`: owner-phase existing-store migration with
path/data/absence guards, bounded command-owned reads, and ascending user locks
before version comparison and volatile validation. It also formats the eight
new files distinguished from inherited M1 debt. R27-R29 implement existing
upgrade, busy-response and conflict-precedence requirements; no new ADR,
accepted rationale, public API or timeout policy was introduced.

At exact `c5ef45e13d`, the official serial 13-file PostgreSQL matrix passes
71 cases with 1684 warnings and no failures/errors/skips, including 12 exhausted-
pool combinations and two direct-writer removal races. Complete application and
99-path changed-Python compiles pass. Ruff has 19 inherited findings and zero
added contexts; 26 formatter files remain. Raw Bandit has 1875 findings
(1851 B101 plus 24 nonassert) and zero errors; the fix adds no nonassert contexts.
These are explicit non-pristine scan results, not zero-finding claims.

The single scoped final re-review accepts I1-I3 and the new-file formatting but
finds Important NB1: early membership-user locking bypasses the executor's closed
error translation. Authorization/busy errors can become generic 500 responses.
The actual expanded 17-path release run confirms it: 4207 passed, two failed,
87962 warnings, 1666.12 seconds; JUnit 4209 cases, two failures, zero errors/skips.
Both unchanged optional-actor cases require 403 and observe 500. No assertion,
skip, fixture drain, policy or gate was relaxed. NB1 blocks source approval and
local completion; inherited M1 remains separately nonblocking, not waived.

The one-final-wave cap is reached. A single human question requests direction
for one bounded NB1 follow-up or a hold; it is unanswered at this checkpoint.
No new source actor or second wave was started. Evidence index and raw paths:
the plan SDD `final-review.md`, `final-fix-report.md`, `final-fix-review.md` and
`final-fix-qualification.md`; `/private/tmp/userprofiles-wp5-release-pg-c5ef45e13d.*`
and `/private/tmp/userprofiles-wp5-final-fix-release-c5ef45e13d.*`.

WP5/TASK-13001.5 stays In Progress, AC5-6 and final summary open. The planning
parent remains historically Done, not a claim of runtime release. Runtime is
unpublished and still based on supplied `cb70`, not latest `7a020d`; authoritative
dev integration, human runtime Change summary, current required CI and verified
merge remain mandatory. PR3404's summary waiver never transfers. Existing root
httpx2 collection, frontend/WebSocket and committed-fingerprint limits remain
explicit; no broad-repository green claim or unrelated repair hides them.

#### November 8 Final Local Qualification

The requester explicitly approved the bounded NB1 follow-up, verification and
scoped review. Source `3efb0f7f82cbe880534a50cbcf0b039cdae852d9` restores the
existing executor translation around early context/user locking. Missing actor
authorization again maps to 403; native busy/locked and SQLSTATE 55P03 map to
503 with the existing retry metadata. Cancellation/control-flow identity,
rollback, lock ordering and version-before-volatile-validation behavior remain.
The original optional-actor file is byte-identical; no assertion was weakened.

TDD preserves original two-case 403 RED and six new busy-mapping failures,
followed by 12 targeted and 173 full focused passes. These overlap and are not
an aggregate. Independent Einstein NB1 re-review explicitly accepts exact
`3efb0f7f82`, no new Critical/Important/Minor findings. Earlier I1-I3 and M3
remain accepted; inherited M1 is nonblocking, explicit and not waived.

Final coordinator verification on the stable committed source:

- Expanded 17-path mixed-backend release scope: **4219 passed, 89058 warnings,
  2108.72 seconds**, exit 0. Parsed JUnit has 4219 cases, zero failures/errors/
  skips, both original optional-actor cases, all ten new early-lock cases and
  the actual Chatbooks worker. This contains the original six- and eight-path
  scopes plus affected startup/provider/worker controls, without exclusions.
- Serial official isolated PostgreSQL 13-file matrix: **71 passed, 1706 warnings,
  365.12 seconds**, no failures/errors/skips, including 12 exhaustion and two
  direct-writer races. Dedicated fixture databases, required-PG/no-Docker;
  no concurrent coordinator PG suite or service/container lifecycle changes.
- Full application and complete 99-path changed-Python compiles pass. Ruff
  remains 19 inherited findings with zero added contexts; 26 formatter files
  remain. Unfiltered Bandit has 1893 findings (1869 B101 plus 24 nonassert),
  zero errors. The two-path NB1 differential adds only 18 test assertions,
  no nonassert context. Controlled existing process/fixture notices were
  reviewed; raw lint/format/Bandit exits are not presented as clean scans.
- Full-tree quality enforcement passes the unchanged baseline; shard guard
  checks 871 shards/5404 files/four ignored/baseline 44, zero new uncovered.
- Fresh official OpenAPI export from the complete exact `3efb` Git archive
  matches the qualified `cb70` baseline: full schema, paths, generated union,
  six HTTP operations/20 transitive references, 2140 paths/3316 schemas/hash
  `49028ea1`. Both official committed-fingerprint checks still exit 1 against
  `f76f17d0`; identical drift remains explicit, not regenerated or waived.

Raw results: `/private/tmp/userprofiles-wp5-final-fix-release-3efb0f7f82.*`,
`/private/tmp/userprofiles-wp5-release-pg-3efb0f7f82.*`, complete static and
OpenAPI artifacts with the same head prefix, and the SDD `nb1-review.md` /
`nb1-qualification.md`. Historical non-green runs remain preserved.

TASK-13001.5 is locally Done, matching WP3/WP4's local completion boundary;
the parent planning task remains historically Done. This does not publish or
merge runtime, accept proposed ADR089/090, or waive inherited M1, prior
frontend/WebSocket and fingerprint limits. A fresh bare project-wide attempt
collected 88919 cases/12 collection skips and ran 840 passing cases before the
coordinator interrupted it, exit 2, 11650 warnings, 318.30 seconds. This is not a
full-suite pass. The historical httpx2 collection-block note is not current
evidence: this head's Workspaces test imports standard httpx.Response and its
working blob matches HEAD. No dependency was installed or assertion changed.
Runtime still needs qualified latest-dev
integration, the human-written runtime Change summary, publication, fresh
required CI and verified merge. The PR3404-only waiver does not transfer.
Separate PR3404 is published at reviewed `b012da2993` on dev4765 with fresh CI
pending; its earlier head's successful checks do not qualify that candidate.

```bash
git add tldw_Server_API Docs/superpowers backlog/tasks
git commit -m "test(userprofiles): enforce stage 2 release gates"
```

## Final Acceptance Checklist

This checklist covers the locally qualified implementation and reviewed
differential security policy, not pristine raw scans, latest-dev integration,
remote CI or release. The retained limits above remain binding.

- [x] All five callers use only `ProfileCommandService.apply(command)`.
- [x] Chatbooks owns no outer AuthNZ transaction and no connection bridge exists.
- [x] No single-update runtime module imports or invokes `UserProfileUpdateService`.
- [x] Commands/plans are frozen, typed, ordered, and transport-neutral.
- [x] Every non-empty successful apply has exactly one final user anchor touch and strict version advance.
- [x] Every profile-visible AuthNZ users creator/writer initializes or advances the anchor in the same transaction.
- [x] Every production org/team membership writer follows the total-order protocol and explicit anchor ownership.
- [x] Account lock/unlock is exact, idempotent, connection-bound set mutation.
- [x] Required evaluations state is generation-fenced, bounded, killable, and applied-generation cache aware.
- [x] Rollback, busy, conflict, required-effect, commit, and cancellation paths cannot report success or emit success audit.
- [x] Public status/body/header/OpenAPI contracts are unchanged except the approved non-200 rollback correction.
- [x] Privacy tests prove no submitted value, identity string, secret, raw exception, or absolute path leaks below or above the command service.
- [x] SQLite and PostgreSQL gates, structural boundaries, compile checks, Bandit, and final independent review pass.

## November 28 Current-Dev Integration

This release pass uses TASK-13001.5. It does not reopen WP1/WP2 or change the
verification-only closeout. The original local source `729228d74a` is preserved;
the separate runtime branch replays its 45 commits on `6ced097df2`.

**ADR check:** No new decision is needed to preserve upstream email-change and
account-lock behavior. ADR-104 and the existing accepted Stage 2 dependencies
remain binding. The two Stage 2 proposals are now ADR-107 and ADR-108. Both
remain Proposed, with source and published mirrors in agreement. Old 089/090
references in dated evidence describe their identifiers at those checkpoints.

- [x] Pin GitHub dev, replay WP3-WP5, and resolve the textual conflicts.
- [x] Port upstream security behavior to the typed command. Test refusals and
  the fresh lock on the owned write connection before implementation. Preserve
  recovery history, confirmed-commit notices, and the Chatbooks exclusion.
- [x] Check changed paths against both inputs; reconcile the proposed ADR
  identities and any current-dev test consumers without weakening assertions.
- [x] Run the Task 18 backend, privacy, contract, OpenAPI, security and quality
  checks and obtain independent review of the integrated source.
- [x] Qualify the branch for one runtime draft. The human-written Change
  summary and fresh hosted checks still gate any later merge.

The focused RED run reproduced five missing guards or refusals in the mechanical
replay. The typed authorization now runs after the locked version check and
before writes. The DB-owned self-email writer retains the recovery address;
the command returns a repr-hidden notice receipt only after confirmed commit.
The earlier focused suite passed 346 tests with one failing single-user fixture
that switched mode after its pool had been published. Initializing that fixture
in single-user mode passes. Both real typed admin cases and both one-slot
PostgreSQL controls pass; five PostgreSQL endpoint controls pass separately.

### Current-Dev Release Evidence

The final runtime tree `9cb2630b0d` is based on GitHub dev `75cdce7a29`.
The original local `729228d74a` is unchanged. Upstream identity checks run on
the owned write connection, with recovery history and notification only
after confirmed commit. The deprecated PUT reuses its resolved quota
snapshot, so a duplicate lookup cannot mask the password refusal or fresh
account-lock response. Chatbooks excludes archive profile email and retains
real rollback and cancellation coverage. Its standalone worker owns runtime
startup in Services; the Core poller only borrows readiness.

- PostgreSQL: all 122 planned cases passed with the required real fixture,
  no failures, errors, or skips.
- Mixed backend: the original 4,800-case run recorded 4,164 passes, one
  stale ownership assertion, and an inherited local pytest-benchmark
  reporter abort. The reporter sees a string parameter named
  `benchmark` as a plugin fixture; it aborts on exact dev too. All 635
  unreported cases were then run: 32 in the affected test file without
  that plugin's local instrumentation, and 603 with normal settings.
  The only intervening source change, `e905405804`, updates the static
  ownership test. Rerun: all 138 ownership/import tests and the endpoint
  monkeypatch guard passed. Inventory and JUnit reconciliation covers all
  4,800 original cases plus the extra guard with zero unresolved results
  or skips. This is not a clean single-command mixed run.
- The official live OpenAPI export and committed path union match exact dev:
  2,158 paths and 3,349 schemas. The checked-in fingerprint still fails
  identically on both trees. The supplemental docs run had 212 passes and
  two published-refresh failures, both reproduced on dev with the same
  `Media_Ingest_Jobs_API.md` hashes. No artifacts were regenerated.
- Application and 101 touched Python files compile. Canonical task IDs,
  test-quality, and shard coverage pass. Ruff adds no findings to the
  inherited 20. Touched Bandit ran without scan errors: 2,012 total, including
  1,977 assertions. The only changed non-assertion contexts are low findings
  on refusal text and the fixed interpreter/arguments of the shell-free
  legacy launcher; independent review found no injection issue. These
  diagnostics were not suppressed.

Independent reviewers approved the exact runtime tree and the test-only
ownership correction for draft publication after local qualification, not
for merge. The harness and inherited docs issues are recorded, not fixed or
waived. Hosted CI and the human-written Change summary remain pending.
