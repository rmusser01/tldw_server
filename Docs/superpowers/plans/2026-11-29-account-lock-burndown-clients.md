# Account Lock Burn-down, PR B: Clients and Tests (TASK-15699, TASK-15700, TASK-15684, TASK-NEW-1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Saved as `Docs/superpowers/plans/2026-11-29-account-lock-burndown-clients.md` (the branch's first commit), with the rulings of the pre-flight scan of 2026-12-01 applied in place; "Pre-flight (2026-12-01)" below lists them.

**Goal:** Session and API-key times carry their zone, admin-ui shows and undoes the account lock, the eleven account-lock WebUI minors are closed, the PostgreSQL lock fixture's first-run failure is investigated and settled, and `tests/AuthNZ_SQLite` runs at least 30 percent faster.

**Architecture:**
- Server: one annotated type built on `parse_iso_utc` gives the session and API-key schemas aware UTC times.
- Clients: admin-ui's users list gets a Locked badge and an Unlock action through its privileged-action dialog; the shared UI and the web app get the minors where the research found them.
- Tests: the PostgreSQL fixture is investigated first (20 fresh-process runs with stack logging, then a decision rule); the AuthNZ SQLite suite is profiled first with the CI job's own command, then sped up in its conftest only.

**Tech Stack:** FastAPI, pydantic v2, pytest; TypeScript, React, Next.js, antd 6, vitest and Testing Library (shared UI, web app, admin-ui).

**Spec:** on `dev`, `backlog/tasks/task-15699 - Show-and-undo-the-account-lock-in-admin-ui.md`, `task-15700 - Account-lock-WebUI-minors.md`, `task-15684 - PostgreSQL-AuthNZ-tests-the-app-s-background-pollers-can-recreate-the-pool-under-a-running-test.md`; the speed-up task this PR files (`TASK-NEW-1`); `Docs/ADR/104-account-security-lock.md`. Binding: `/Users/macbook-dev/.cache/t13950-ledgers/2026-11-29-lock-burndown/plan/decisions.md`, `review-1.md` and `review-1-rulings.md` beside it. Research: `../research/`. Line numbers are hints only.

**Order with the other plan.** This is PR B of two; it relies on nothing PR A (`2026-11-29-account-lock-burndown-server.md`: MFA, the rest of the background pause, the Jobs int owner) ships. PR A is merged (#3981, `35f50512d5`). Task 5 edits PR A's version of the link page, whose code step keeps focus in the code field; in `ActiveSessionsSettings.tsx` PR A changed only the take-back notice's text.

**Tasks 6 and 7 may drop out.** Both are investigation first with an open outcome; the coordinator may rule either out of this PR, and the rest does not depend on them.

## Decisions that do not hold

- **TASK-15700 criterion 4, "the sessions list is fetched once per load".** The page fetches it once already; concurrent identical GETs on the direct runtime already share one request (`bgRequest`'s `inFlightGetRequests`, `apps/packages/ui/src/services/background-proxy.ts`); the other fetches are the new-sign-in banner (`apps/tldw-frontend/components/notifications/NewSignInBanner.tsx`) and the notification subscription (`apps/packages/ui/src/entries/shared/notification-subscription.ts`), on their own schedule by design. A shared promise in `listAuthSessions` would merge nothing more and is not keyed by account (review S5). Built instead: a test that the page asks once per load, and the criterion amended with this evidence (coordinator ruling).

## Pre-flight (2026-12-01)

A reviewer checked this plan against the code two days after it was written, with PR A merged: 2 blockers, 9 to fix, 12 notes. All are taken and applied in place above and below.

- **Task 6 (blocker).** The fault was caught in a kept log during PR A's verification, so the plan's twenty runs to reproduce it, its decision rule and its `DISABLE_HEAVY_STARTUP` change are replaced: name the caller with one traced run, stop the app's provider-override refresh service in the fixture, then twenty fresh-process runs as proof.
- **Task 5, focus on the refusal (blocker).** PR A's code step keeps focus in the code field and a test pins it; the refusal takes focus only while the code field is not on screen.
- **Task 5, Sign in after a failed navigation.** The link is spent by then, so the second press only navigates.
- **Task 5, the session line.** A token without `exp` keeps its line.
- **Task 4, Restore names.** The prefix is added only when another listed key has the same name; a rule for every named key would have renamed ten existing lookups for no gain.
- **Task 4.** The motion reset and the double-call test are written so their red runs fail on an assertion.
- **Task 1.** The PostgreSQL test's `rows` is a dict; both test modules need `import re`; the file lists are found by whole words and include the admin routes.
- **Base and landing.** Branch from `origin/dev` with PR A in it; land by arming for the merge queue.

## Behaviour changes

- Session and API-key times (`/auth/sessions`, `/users/sessions`, `/users/api-keys` and the admin routes that share those schemas) end in `Z`.
- admin-ui: a Locked badge and an Unlock action in the users list.
- WebUI: the 423 after a token refresh ends the session; focus moves to refusals; Sign in recovers after a failed navigation; a repeated `token` parameter leaves the address bar; no session line for an expired token; the reset page clears its fields, offers the account email to a password manager, shows the rules on a bare 400 and ties its errors to their fields; Active sessions hides an emptied keys section, names same-name keys apart, leaves out an empty address line, points 401 and 403 at signing in again and uses `h2` under the settings layout's `h1`; Server Admin formats the lock time; the link connection checks again before it writes; the Sentry scrub redacts a `token` key, in all three Sentry configs.
- Tests: the PostgreSQL lock fixture prints the pool's state when its schema check fails and `isolated_test_environment` stops the app's provider-override refresh service for the test (it replaced the pool under running tests); `tests/AuthNZ_SQLite` builds its schema from a template and hashes passwords cheaply, if the profile qualifies those levers.

## Global Constraints

- **Base and order.** Work on the one checkout after PR A's work. Branch `feat/account-lock-burndown-clients` from `origin/dev` (`35f50512d5` or later, which holds PR A), never from the checkout's earlier HEAD; record the base commit in the PR body. `WT=/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/account-lock-webui`. The first commit adds this file. One PR against `dev`. Never `git stash`, never `--no-verify`. Landing: check `gh variable get MERGE_QUEUE`; when it is `on`, arm the PR once the review is clean (`gh pr merge <n> --auto --merge`), never merge directly, never `--admin`, and disarm before pushing more work.
- **The checkout is shared** (another session's runs and edits can move it). Every implementer brief carries this procedure:
  1. Before each task, `git status --short` is empty and `git rev-parse --abbrev-ref HEAD` is `feat/account-lock-burndown-clients`; if not, stop and report.
  2. To compare a failure with the base: commit the work in progress (`wip: <task>`), record `git rev-parse HEAD`, `git checkout --detach <base>`, run the one test, `git checkout feat/account-lock-burndown-clients`, confirm HEAD is the recorded commit and `git status --short` is empty, then fold the wip commit into the task's commit (`git reset --soft HEAD~1` before committing).
  3. Never do step 2, a cold run, a profile or a long suite while another session is running tests in this tree; ask the coordinator first.
- **Setup:** `admin-ui` has no `node_modules` in this checkout. Install once, under the disk guard: `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/alb-bun" -- bun install --frozen-lockfile --cwd "$WT/admin-ui"`; report `NOT RUN (disk guard)` if it refuses. Then record the base result of every frontend gate below (error counts and failing files: on `dev` the design-system check already fails, some web test files fail and the shared-UI type-check has errors in Watchlists files); a gate passes when it adds nothing to its base.
- **Re-verify every cited line at branch time**; cite by name when a line moved. App paths are under `tldw_Server_API/app/`, test paths under `tldw_Server_API/tests/`, unless they start with `apps/` or `admin-ui/`.
- **Python tests run one pytest process at a time** through `run_py <id> <files...>`: `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/alb-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/alb-<id>" -q -rfEs <files...>`. The guard refuses under 100 GiB free; never work around it. Remove `$TMPDIR/alb-<id>` afterwards. `tests/lint` runs carry `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`. The shell refuses compound commands that contain git: run a `git grep` alone first and paste its file list. A command the shell calls too complex goes into a zsh script under `$TMPDIR` written with the Write tool.
- **Frontend tests run one vitest process at a time:** `ui_test <files...>` = `(cd "$WT/apps/packages/ui" && bunx vitest run <files...> --maxWorkers=2)`; `web_test <files...>` = `(cd "$WT/apps/tldw-frontend" && bunx vitest run <files...> --maxWorkers=2)`; `admin_test <files...>` = `(cd "$WT/admin-ui" && bunx vitest run <files...> --maxWorkers=2)`.
- **Frontend gates:** `(cd "$WT/apps/packages/ui" && bun run typecheck)`, `(cd "$WT/apps/tldw-frontend" && bun run typecheck --incremental false)`, `(cd "$WT/apps/tldw-frontend" && bunx tsc --project tsconfig.strict.json)`, `(cd "$WT/admin-ui" && bun run typecheck)`; `(cd "$WT/apps/tldw-frontend" && bun run lint)`, `bun run lint:ui` there (never add suppressions), `node scripts/check-shared-hooks.mjs`, `bun scripts/check-ui-import-cycles.mjs`; `(cd "$WT/admin-ui" && bun run lint)`; `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`; `(cd "$WT/apps/extension" && bun run check:i18n:dupes)`; `(cd "$WT/apps/packages/ui" && bun run verify:openapi)`. New shared-UI strings go into `apps/packages/ui/src/assets/locale/en/settings.json` with the English fallback in every `t()` call; web route files (`apps/tldw-frontend/routes/*`) and admin-ui use plain English, and web route files import `TldwAuth` and `TldwApiClient` only dynamically.
- **New English text** is the text this plan gives, in plain short sentences. No `…` character; existing strings write three dots.
- **PostgreSQL** runs set `TLDW_TEST_POSTGRES_REQUIRED=1`; a skipped PostgreSQL test is reported, never counted as passed.
- **CI on a pull request to `dev` runs syntax and static checks only (ADR-106).** The local runs are the evidence; the PR body lists each with its pass and skip counts.
- **Shards.** No new test file. `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py` at setup (record `new_uncovered`) and before the PR; it must not grow.
- **The AuthNZ coverage job's workflow and its 45-minute limit are not changed.** This PR adds 1 test to `tests/AuthNZ_SQLite` (Task 1).
- **Gates:** the endpoint monkeypatch ratchet (no new test patches a name on an endpoint module); ruff on a task's Python files before and after (no new finding); test-quality triage `--enforce`; the OpenAPI check `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` (Task 1 changes the `SessionResponse` example and regenerates the fingerprint with `--fingerprint apps/packages/api-types/openapi.fingerprint.json`); `git diff --check`; the docs mirror (`bash Helper_Scripts/refresh_docs_published.sh` with its `Docs/Published` diff in the same commit as an edit under `Docs/ADR`, `Docs/API-related` or `Docs/User_Guides`).
- **No migration**, no new dependency, no new setting or environment variable in app code.
- **Each task** ends with tests that fail before its change and pass after (guards are marked), then a commit citing its TASK id and ending with the executing session's `Co-Authored-By` trailer.
- **Backlog:** only `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task ...`. This PR files `TASK-NEW-1` (PR A filed TASK-15900, TASK-15901 and TASK-15902); the coordinator picks an explicit free id right before the push. Stage with `git add -A backlog/tasks`.
- **Before merge:** the ADR-004 Change summary is waived for this PR (owner, 2026-11-29: the waiver extends to both account-lock burn-down PRs); record it in the PR body as a full "## Change summary" section saying so. A clean-subagent `/superpowers:requesting-code-review` on the local range before the PR is opened, its outcome posted on the PR; arm it for the merge queue only when clean.

## Review Focus

1. **Older stored times** (SQLite `"YYYY-MM-DD HH:MM:SS"`, fractional seconds) and a key never used (`last_used_at` null): each time gets the zone, a null stays null. Task 1 `test_utc_datetime_reads_space_separated_and_fractional_times` and the key assertions of `test_session_and_api_key_times_carry_a_zone_designator`.
2. **Another account signed in while a request was being retried** after a token refresh: the 423 that follows signs nobody else out. Task 3 `leaves another account's session alone when a retry answers 423`.
3. **An unreadable lock time** on a Server Admin row: the table still renders and shows the raw value. Task 3 `shows an unreadable lock time as it is`.
4. **A reset link whose email claim is missing or not an address:** no account field, the page still works. Task 5 `shows no account field when the link has no readable address`.
5. **Two tabs connect at once from mailed links:** the second does not overwrite the first's connection. Task 5 `writes nothing when a connection appeared while the address was resolved`.

---

### Task 1: Session and API-key times carry their zone (TASK-15700 criterion 9)

Model: standard (sonnet).

**Files:**
- Modify: `tldw_Server_API/app/core/Utils/iso_datetime.py`, `tldw_Server_API/app/api/v1/schemas/auth_schemas.py` (`SessionResponse`: `created_at`, `last_activity`, `expires_at`, and its `json_schema_extra` example), `tldw_Server_API/app/api/v1/schemas/api_key_schemas.py` (`APIKeyMetadata`: `created_at`, `expires_at`, `last_used_at`, `suspended_at`), `apps/packages/api-types/openapi.fingerprint.json`
- Test: `tldw_Server_API/tests/Utils/test_iso_datetime.py`, `tldw_Server_API/tests/AuthNZ_SQLite/test_sessions_api_sqlite.py`, `tldw_Server_API/tests/AuthNZ/integration/test_sessions_api_postgres.py`

**Interfaces:**
- Produces: `UtcDatetime = Annotated[datetime, AfterValidator(parse_iso_utc)]` in `iso_datetime.py`; the fields above become `UtcDatetime` (`UtcDatetime | None` where optional). Pydantic serializes an aware UTC value with `Z`. The `SessionResponse` example's three times end in `Z` (`"2025-01-14T10:00:00Z"` and so on), which changes the OpenAPI fingerprint; regenerate it. The admin routes that use these schemas (`admin_sessions_mfa.py`, `admin_api_keys.py`) get the zone too. The WebUI's read-as-UTC rule (`ActiveSessionsSettings.tsx` `ZONE_DESIGNATOR`) stays for older servers. A naive value is taken as UTC, as `parse_iso_utc` documents.

- [ ] **Step 1: Write the failing tests.**

```python
# test_iso_datetime.py
@pytest.mark.parametrize("value", ["2026-11-29 08:02:58", "2026-11-29T08:02:58.123456", "2026-11-29T08:02:58+00:00"])
def test_utc_datetime_reads_space_separated_and_fractional_times(value):
    parsed = TypeAdapter(UtcDatetime).validate_python(value)
    assert parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)
    assert TypeAdapter(UtcDatetime).dump_json(parsed).decode().endswith('Z"')

# test_sessions_api_sqlite.py
ZONE = re.compile(r"(Z|[+-]\d{2}:\d{2})$")
async def test_session_and_api_key_times_carry_a_zone_designator(alice_sessions):
    client, A = alice_sessions.client, alice_sessions.A
    api_key_for(client, A)
    rows = client.get("/api/v1/auth/sessions", headers=bearer(A)).json()
    assert all(ZONE.search(r[f]) for r in rows for f in ("created_at", "last_activity", "expires_at"))
    keys = client.get("/api/v1/users/api-keys", headers=bearer(A)).json()
    assert keys and all(ZONE.search(k["created_at"]) and k["last_used_at"] is None for k in keys)
```

  `test_sessions_api_postgres.py::test_sessions_api_postgres`: `rows` is a dict keyed by id there, so after it `assert all(ZONE.search(r[f]) for r in rows.values() for f in ("created_at", "last_activity", "expires_at"))` (no new test function). Both modules gain `import re` and the `ZONE` line. The new test in `test_iso_datetime.py` carries `@pytest.mark.unit` like its neighbours.
- [ ] **Step 2: Run, expect FAIL.** `run_py t1 tldw_Server_API/tests/Utils/test_iso_datetime.py tldw_Server_API/tests/AuthNZ_SQLite/test_sessions_api_sqlite.py`.
- [ ] **Step 3: Implement** as in Interfaces, then regenerate the fingerprint and run the `--check` (passes; `paths.d.ts` unchanged).
- [ ] **Step 4: Run, expect PASS.** The command of Step 2; `TLDW_TEST_POSTGRES_REQUIRED=1 run_py t1pg tldw_Server_API/tests/AuthNZ/integration/test_sessions_api_postgres.py`; `run_py t1b <files>` with the files from `git grep -l -w -e SessionResponse -e APIKeyMetadata -e APIKeyCreateResponse -- tldw_Server_API/tests` and `git grep -l -E "/admin/users/[^\"']*/(sessions|api-keys|virtual-keys)|/users/api-keys|/auth/sessions|/users/sessions" -- tldw_Server_API/tests` (each alone; whole words, so `MeetingSessionResponse` and the like are left out, and the admin routes that share the schemas are in), without `tests/e2e` (it needs a live server); ruff.
- [ ] **Step 5: Commit** `fix(authnz): session and API-key times carry a UTC zone designator (TASK-15700)`.

### Task 2: admin-ui shows and undoes the lock (TASK-15699)

Model: standard (sonnet). Needs the admin-ui install of Setup.

**Files:**
- Modify: `admin-ui/types/index.ts` (`User`), `admin-ui/lib/api-client.ts` (after `resetUserPassword`), `admin-ui/app/users/page.tsx` (status cell, row actions, a handler beside `handleToggleActive`; `info` from `useToast`; the `LockOpen` icon from `lucide-react`)
- Test: `admin-ui/app/users/__tests__/page.test.tsx`

**Interfaces:**
- Produces: `User.security_locked_at?: string | null` (the page loads through `api.getUsers`, which calls `getUsersPage` and `normalizePagedResponse`, so the field survives); `securityUnlockUser: (userId: string, data: { reason: string; admin_password?: string | null }) => requestJson<{ unlocked: boolean }>(`/admin/users/${userId}/security-unlock`, { method: 'POST', body: JSON.stringify(data) })`.
- The list: `<Badge variant="destructive" className="ml-1">Locked</Badge>` in the status cell when `security_locked_at` is set; an `AccessibleIconButton` labelled "Unlock account" only then. `handleSecurityUnlock(user)`: `promptPrivilegedAction({ title: 'Unlock Account', message: \`Unlock ${user.username || user.email}? API keys created in the 7 days before the lock stay suspended until the user restores them. Reauthentication is required.\`, confirmText: 'Unlock', requirePassword: requirePasswordReauth })`, then `api.securityUnlockUser(String(user.id), { reason, admin_password })`; `unlocked: true` → `success('Account unlocked', \`${name} can sign in again.\`)` and `loadUsers()`; `unlocked: false` → `info('Not locked', 'This account was not locked.')` and `loadUsers()`; an error → `showError('Unlock failed', message)`. The detail page is not changed.

- [ ] **Step 1: Write the failing tests.** The mocks gain `securityUnlockUser: vi.fn()` and `info: toastInfoMock` (`vi.hoisted`). A locked user `makeUser({ id: 4, uuid: 'user-4', username: 'Dana', email: 'dana@example.com', role: 'user', security_locked_at: '2026-11-28T10:00:00Z' })` joins the `getUsers` answer in these tests: `it('shows Locked and Unlock only on a locked account')` (Dana's row has both, Bob's neither); `it('unlocks a locked account through the privileged-action dialog')` (`privilegedActionMock` called with `objectContaining({ title: 'Unlock Account', confirmText: 'Unlock' })`; `securityUnlockUser` called with `('4', { reason: 'Customer requested this change', admin_password: 'AdminPass123!' })`; `toastSuccessMock` with `'Account unlocked'`; `getUsers` called twice); `it('says the account was not locked when the server answers unlocked: false')` (`toastInfoMock` with `('Not locked', 'This account was not locked.')`); `it('sends nothing when the dialog is cancelled')` (`privilegedActionMock.mockResolvedValueOnce(null)`).
- [ ] **Step 2: Run, expect FAIL.** `admin_test app/users/__tests__/page.test.tsx`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** `admin_test app/users`; `(cd "$WT/admin-ui" && bun run typecheck && bun run lint && bun run test:a11y)`, each adding nothing to its base.
- [ ] **Step 5: Commit** `feat(admin-ui): the users list shows locked accounts and unlocks them (TASK-15699)`.

### Task 3: Shared UI minors, part 1: the 423 after a refresh, Server Admin, `verify:openapi` (TASK-15700 criteria 1, 5, 10)

Model: standard (sonnet).

**Files:**
- Modify: `apps/packages/ui/src/services/background-proxy.ts` (`createDirectRuntime`'s `onAccountLocked`), `apps/packages/ui/src/components/Option/Admin/ServerAdminPage.tsx` (the Locked badge's screen-reader text), `apps/extension/scripts/verify-openapi-client-paths.mjs`
- Test: `apps/packages/ui/src/services/__tests__/background-proxy.web-refresh.test.ts`, `apps/packages/ui/src/services/tldw/__tests__/request-core.account-locked.test.ts`, `apps/packages/ui/src/components/Option/Admin/__tests__/ServerAdminPage.security-unlock.test.tsx`

**Interfaces:**
- Criterion 1: `onAccountLocked` resolves the config as `getConfig` does now (`resolveCurrentServicePromptConfig(storage, servicePromptConfig)` for a service-prompt target, else `resolveDirectConfig(storage)`, which applies the refresh-rotation overlay through `resolveEffectiveTldwConfig`), returns unless it is set and `deriveScopedUserId` of it equals that of `originalConfig`, then calls `hasInvalidatedRefreshSession` and `invalidateRefreshSessionIfCurrent(storage, current, assertCurrent)` with it, and `noteAccountLocked()` when it invalidated. A config captured before a refresh keys to the old tokens and never matched.
- Criterion 5: the sr-only text uses `formatAdminDateTime(record.security_locked_at)` from `./admin-format`, or the raw value when `Date.parse` gives NaN (`Intl.DateTimeFormat.format` throws on an invalid date). The lock time carries a zone on both backends (SQLite stores `now.isoformat()` with `+00:00`; PostgreSQL columns are `timestamptz`).
- Criterion 10: the script builds `require` with `createRequire(guardFile)` (after `guardFile` is defined), so `@tldw/api-types` and `typescript` resolve from `apps/packages/ui`, which lists both.

- [ ] **Step 1: Write the failing tests.** `background-proxy.web-refresh.test.ts`, in `describe("account_locked")`: `it("signs the session out when the retry after a token refresh answers 423")` (`fetchMock` answers the first request 401, `/api/v1/auth/refresh` 200 `{ access_token: <a JWT for user 42 with another claim>, refresh_token: "rotated-refresh" }`, the retry 423 `lockedBody`; `bgRequest` rejects `{ status: 423 }`; `accountLockedNotice()` is `"locked"`; `currentConfig()` has no `accessToken`); `it("leaves another account's session alone when a retry answers 423")` (a guard: after the refresh, the retry's fetch first stores another account's config, user 43 with other tokens and no rotation record, in `mocks.store.tldwConfig`, as a second tab's sign-in would, then answers 423; the notice is not set and user 43's tokens stay). `request-core.account-locked.test.ts`: `it("does not tell the runtime in hosted mode")` (`vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")`; `getTldwDeploymentMode` reads `process.env` at call time; a 423 `lockedBody`: `fetchFn` called once, the answer `{ ok: false, status: 423 }`, `onAccountLocked` not called; `vi.unstubAllEnvs()` in `finally`; a guard). `ServerAdminPage.security-unlock.test.tsx`: `it("formats the lock time in the Locked badge's screen-reader text")` (`since ${formatAdminDateTime("2026-11-28T10:00:00Z")}`, without `T10:00:00Z`); `it("shows an unreadable lock time as it is")` (`"garbage"` → "since garbage", the table renders); `it.each([[404, "User not found", "User not found"], [422, "Reason must be at least 8 characters", "Reason must be at least 8 characters"], [500, "Request failed: 500 (POST /api/v1/admin/users/22/security-unlock)", "Request failed: 500"]])("keeps a %i refusal in the dialog")` (the shown text, the reason kept, one request, no reload; coverage tests that pass before).
- [ ] **Step 2: Run, expect FAIL.** `ui_test src/services/__tests__/background-proxy.web-refresh.test.ts src/services/tldw/__tests__/request-core.account-locked.test.ts src/components/Option/Admin/__tests__/ServerAdminPage.security-unlock.test.tsx`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2; `(cd "$WT/apps/packages/ui" && bun run verify:openapi)`; `(cd "$WT/apps/extension" && bunx vitest run tests/unit/verify-openapi-client-paths.test.ts --maxWorkers=2)`; the shared-UI type-check and design-system gates (nothing added).
- [ ] **Step 5: Commit** `fix(webui): a 423 after a token refresh ends the session, Server Admin formats the lock time, verify:openapi resolves from the shared UI (TASK-15700)`.

### Task 4: Shared UI minors, part 2: Active sessions and test hygiene (TASK-15700 criteria 4 and 8)

Model: standard (sonnet).

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Settings/SuspendedApiKeys.tsx`, `AccountLockControl.tsx`, `ActiveSessionsSettings.tsx` (the title `h1` becomes `h2`), `apps/packages/ui/src/assets/locale/en/settings.json`
- Test: `apps/packages/ui/src/components/Option/Settings/__tests__/{SuspendedApiKeys,AccountLockControl,ActiveSessionsSettings}.test.tsx`, `apps/packages/ui/src/services/__tests__/background-proxy.web-refresh.test.ts` (warnings only)

**Interfaces:**
- Criterion 4: `SuspendedApiKeys` renders only its status line (no section, heading or intro) when `keys` is empty and `status` is set; its heading becomes `h3` (the page title is now `h2`). The Restore name is `t("settings:activeSessions.keyRestoreAriaPrefixed", { name, prefix, defaultValue: \`Restore ${name}, key ${prefix}\` })` when another listed key has the same name and the key has a prefix (locale "Restore {name}, key {prefix}"), else the existing `keyRestoreAria`, so a key with a name of its own keeps its Restore name. `AccountLockControl` leaves out the `lockConfirm4` item when `sentTo` is empty, and a 401 or 403 that is not `interactive_session_required` shows `t("settings:activeSessions.lockSignInAgain", "Your sign-in has ended. Sign in again, then lock the account.")` (locale key `lockSignInAgain`). `ActiveSessionsSettings`'s title is an `h2` (the settings layout renders the page's `h1`, `SettingsOptionLayout.tsx`). `listAuthSessions` is not changed (Decisions that do not hold).
- Criterion 8: the double-call tests reach the ref guards (`pendingRef`, `resetPendingRef`); the Cancel test fails when the dialog stays open; confirm spies are restored in `afterEach`; the web-refresh tests print no warnings.

- [ ] **Step 1: Write the failing tests.**
  - `SuspendedApiKeys.test.tsx`: `it("hides the section heading once the last key is restored")` ("Suspended API keys" gone, "Restored <name>. It works again." shown); `it("names keys that share a name apart by their prefix")` (two keys "ci" with prefixes `tldw_ab` and `tldw_cd` → "Restore ci, key tldw_ab" and "Restore ci, key tldw_cd"); `it("sends one restore when Restore is clicked twice")`: `unsuspendApiKey` never resolves; both clicks inside one `act(() => { button.click(); button.click() })`, so `busy` has not disabled the button before the second; called once. Prove it red once by deleting the `pendingRef` check, then restore it.
  - `AccountLockControl.test.tsx`: `it("leaves out the unlock-link line when no address is listed")` (`sent_to: []`); `it.each([401, 403])("asks to sign in again when the lock request answers %i")`; the double-call test becomes `void onOk?.(); void onOk?.(); expect(lock).toHaveBeenCalledTimes(1)` (`lock` never resolves there, so an awaited second call would hang the red run) with no `waitFor` and no `confirm.mockRestore()` (prove red by deleting the `pendingRef` check); `afterEach` adds `vi.restoreAllMocks()`; `Cancel locks nothing` asserts `await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())` with antd motion off for the file (`ConfigProvider.config({ theme: { token: { motion: false } } })` in `beforeAll`, reset in `afterAll` with `ConfigProvider.config({ theme: {} })`: antd 6 ignores a falsy theme); prove it red once by making Cancel not close (an `onCancel` returning a pending promise) and revert.
  - `ActiveSessionsSettings.test.tsx`: `it("titles the page with an h2 under the settings layout's h1")` (level-2 heading "Active sessions", no level-1 heading in the component; the two existing assertions on `{ level: 1, name: "Active sessions" }` become level 2); `it("asks for the sessions list once when the page loads")` (guard: `listAuthSessions` called once after "Safari on iOS" shows); `it("sends one reset-link request when the button is clicked twice")` (taken-back landing; `getCurrentUser` never resolves; both clicks in one `act`; called once; red once without `resetPendingRef`).
- [ ] **Step 2: Run, expect FAIL.** `ui_test src/components/Option/Settings/__tests__`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: The web-refresh warnings.** `ui_test src/services/__tests__/background-proxy.web-refresh.test.ts 2>&1 | tee "$TMPDIR/alb-webrefresh.log"`; fix each warning where it starts in the test setup; where product code warns on purpose in a tested path, the test spies `console.warn` and asserts that call. Never silence warnings globally. Rerun: no warning line.
- [ ] **Step 5: Run, expect PASS.** The command of Step 2; `ui_test src/services/__tests__/background-proxy.web-refresh.test.ts src/routes/__tests__/option-settings-sessions-route.test.ts src/i18n/__tests__`; `web_test __tests__/pages/settings-sessions-route.test.tsx __tests__/components/new-sign-in-banner.test.tsx`; the type-check, lint, design-system and i18n gates (nothing added).
- [ ] **Step 6: Commit** `fix(webui): Active sessions minors and test hygiene from the PR 3b reviews (TASK-15700)`.

### Task 5: Web app minors (TASK-15700 criteria 2, 3, 6, 7, 11)

Model: standard (sonnet).

**Files:**
- Modify: `apps/tldw-frontend/components/auth/EmailLinkForm.tsx`, `apps/tldw-frontend/routes/auth-magic-link.tsx`, `apps/tldw-frontend/routes/use-link-token.ts`, `apps/tldw-frontend/routes/auth-reset-password.tsx`, `apps/tldw-frontend/routes/link-connection.ts`, `apps/tldw-frontend/lib/sentry-scrub.ts`, `apps/tldw-frontend/sentry.server.config.ts`, `apps/tldw-frontend/sentry.edge.config.ts`
- Test: `apps/tldw-frontend/__tests__/pages/auth-magic-link.test.tsx`, `__tests__/hooks/use-link-token.test.tsx`, `__tests__/pages/auth-reset-password.test.tsx`, `__tests__/hooks/link-connection.test.ts`, `__tests__/sentry-scrub.test.ts`

**Interfaces:**
- Criterion 2: the link page's refusal `<p role="alert">` and `EmailLinkForm`'s error after a refused send get `tabIndex={-1}`. The refusal takes focus when it appears and the code field is not on screen (that is, unless `codeAsked && refusal.retry`); while the code field shows, PR A's effect keeps focus in the field. The form's error takes focus after a refused send (the empty-field error keeps focus on the field). After a successful redemption the page remembers it (a ref): a rejected `router.replace` (caught with `try`/`await`, not `.catch()` on the return value) sets `busy.current = false` and `pending` false, and the next press of Sign in only navigates again and does not redeem the spent link. `useLinkToken` calls `router.replace(path, undefined, { shallow: true })` whenever the query has a `token` key, an array included, and returns `token: null` for an array. `sessionLine` gives no line when the stored access token has a numeric `exp` (seconds) and `exp * 1000 <= Date.now()`; a token without `exp` keeps its line.
- Criteria 3 and 11: after a successful reset both password fields are cleared before `router.replace`; when the token's unverified `email` claim is a string matching `EMAIL_SHAPE` of at most 254 characters, a read-only field labelled "Account email" (`name="username"`, `type="email"`, `autoComplete="username"`) shows it above the password fields (the reset token carries `email`, and sign-in accepts an email as the login name); a 400 with no detail shows `Choose a different password. ${RULES}`; the mismatch error marks the confirm field and the length error the new-password field with `aria-invalid` and `aria-describedby` pointing at the error's id (`React.useId()`), as `EmailLinkForm` does.
- Criterion 6: `linkConnection` reads `tldwClient.getConfig()` again right before `updateConfig(target)` and returns `undefined` without writing when a connection exists by then.
- Criterion 7: `scrubTokens` replaces any value under the key `token` with `"[redacted]"` (other keys, `access_token` included, keep their values and are scrubbed as strings); the server and edge configs pass `beforeSend`, `beforeSendTransaction` and `beforeBreadcrumb: scrubTokens`, as the client config does (neither loads in any build today; the scrub is there if one ever does).

- [ ] **Step 1: Write the failing tests.** `auth-magic-link.test.tsx`: `it("moves focus to the refusal")` (a refusal outside the code step: 400 expired); PR A's `drops the code field when the link itself is refused` gains `expect(screen.getByRole("alert")).toHaveFocus()`; `it("moves focus to the new-link form's error after a refused send")` (400 expired, then `requestMagicLink` rejects `{ status: 500 }`: "Could not send the link. Try again in a minute.", looked up by its text because two alerts are then on the page, has focus); `it("enables Sign in again when the page cannot navigate after signing in")` (`routerMock.replace.mockImplementation` rejects only for "/", since the first `replace` is `useLinkToken`'s, and is reset at the test's end; a second click calls `routerMock.replace` again and leaves `verifyMagicLink` at one call); `it("shows no session line when this browser's token has expired")` (stored access token `{ sub: "8", username: "bob", exp: 1 }`). `use-link-token.test.tsx`: `it("removes a repeated token parameter from the address bar and returns no token")`. `auth-reset-password.test.tsx`: `it("clears both password fields after the password is set")`; `it("offers the link's account email to a password manager")` (a token built with the `b64`/`link` helper copied from `auth-magic-link.test.tsx`, claim `email: "alice@example.com"`: "Account email" has that value, `autocomplete="username"`, read-only); `it("shows no account field when the link has no readable address")` (token "tok"); `it("shows the password rules when a 400 has no detail")`; `it.each([["mismatch", "Confirm new password"], ["length", "New password"]])("ties the %s error to its field")`. `link-connection.test.ts`: `it("writes nothing when a connection appeared while the address was resolved")` (`getConfig` resolves null, then a config; `updateConfig` not called; resolves undefined). `sentry-scrub.test.ts`: `it("redacts a value stored under a token key")` (`{ query: { token: "abc" }, access_token: "keep" }` → `{ query: { token: "[redacted]" }, access_token: "keep" }`); `it.each(["../sentry.server.config", "../sentry.edge.config"])("the %s passes the scrub to Sentry")`.
- [ ] **Step 2: Run, expect FAIL.** `web_test __tests__/pages/auth-magic-link.test.tsx __tests__/hooks/use-link-token.test.tsx __tests__/pages/auth-reset-password.test.tsx __tests__/hooks/link-connection.test.ts __tests__/sentry-scrub.test.ts`.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run, expect PASS.** The command of Step 2 plus `web_test __tests__/pages/auth-links-never-connected.test.tsx`; the web type-check, strict tsconfig and lint gates (nothing added).
- [ ] **Step 5: Commit** `fix(webui): account-lock minors on the link, reset and connection pages and in the Sentry scrub (TASK-15700)`.

### Task 6: The PostgreSQL lock fixture's first-run failure (TASK-15684)

Model: standard (sonnet). Investigation first; may drop out by coordinator ruling.

**Files:**
- Modify: `tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py` (`lock_db`'s assertion); by the decision rule, `tldw_Server_API/tests/AuthNZ/conftest.py` (`isolated_test_environment`)
- Not committed: `$TMPDIR/alb-trace/pool_trace.py`

**Interfaces:**
- `lock_db` keeps its namespace; its assertion becomes `assert await ensure_authnz_core_tables_pg(pool), f"core tables not ensured: pool.pool={pool.pool!r} pool._loop={getattr(pool, '_loop', None)!r} running loop={asyncio.get_running_loop()!r} registered={app_services().db_pool is pool}"` (False: another caller replaced the process pool).
- The change (pre-flight B1; the trigger was caught in a kept log, `research/task15684-f4-pg-first-test-setup.log` in the plan's ledger folder): in `isolated_test_environment`, right after `with TestClient(_app) as client:`, `client.portal.call(shutdown_llm_provider_override_recovery)` (`app/core/Provider_Credentials/llm_provider_overrides.py`), with a comment naming TASK-15684. The app's 5-second provider-override refresh service asks for the AuthNZ pool on the app's loop, which closes the pool a fixture or test holds on the test loop; the first test of a process is exposed because the first OpenAPI build stretches startup onto the service's second tick. `DISABLE_HEAVY_STARTUP` is not part of this: deferred heavy startup had finished 6 seconds before the pool was replaced.

- [ ] **Step 1: The trace plugin.** `$TMPDIR/alb-trace/pool_trace.py`, a pytest plugin whose `pytest_configure` wraps `tldw_Server_API.app.core.AuthNZ.database._get_db_pool_locked` (log when `app_services().db_pool` is set and its `_loop` is not the running loop) and `DatabasePool.close`, each logging `"POOLTRACE <event> loop=<id> task=<name>\n" + "".join(traceback.format_stack())` at WARNING. Apply the new assertion.
- [ ] **Step 2: Name the caller.** One run of `test_account_lock_postgres.py` with the trace plugin and `TLDW_LLM_PROVIDER_OVERRIDE_REFRESH_INTERVAL_SECONDS=0.2` exported before pytest starts (the interval is read at import; minimum 0.1). Expected: failures across the module and a `POOLTRACE` recreate stack through `refresh_llm_provider_overrides` and `get_db_pool`, task `llm-provider-overrides-refresh-service`. If the stack names another caller, stop that caller the same way and record it.
- [ ] **Step 3: Fix and prove.** Apply the change of Interfaces. Rerun with the 0.2 interval: green. Then 20 fresh-process runs of the file at the default interval, one at a time (`pgcold-<n>`), all passing: criterion 3. No `docker restart`: the container is shared, and what matters is a fresh pytest process (the first OpenAPI build), not a fresh database. Because `isolated_test_environment` changed, Task 8's `full-b` runs every file under `tests/AuthNZ/integration` and `tests/AuthNZ_Postgres`. Amend criterion 1 to name the trigger (the provider-override refresh service calling `get_db_pool()` on the app's loop every 5 seconds) and criterion 3 to say "20 consecutive fresh-process runs" (`--remove-ac` and `--ac`; the list renumbers, check the result).
- [ ] **Step 4: Commit** `test(authnz): PostgreSQL AuthNZ tests stop the app's provider-override refresh, which replaced the pool under them (TASK-15684)`. Stage `backlog/tasks` if criteria were amended.

### Task 7: `tests/AuthNZ_SQLite` at least 30 percent faster (TASK-NEW-1)

Model: standard (sonnet). Profile first; may drop out by coordinator ruling. The CI workflow and its 45-minute limit are not changed.

**Files:**
- Modify: `tldw_Server_API/tests/AuthNZ_SQLite/conftest.py` only (plus a module-level opt-out where a test needs a fresh build)
- Not committed: `$TMPDIR/alb-prof/authnz_profile.py`, `$TMPDIR/alb-prof/job.zsh`

**Interfaces:**
- The measurement uses the CI job's command and environment (`.github/workflows/coverage-required.yml`, "AuthNZ coverage floor"): `job.zsh` runs, under the disk guard, `env PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TEST_MODE=true DISABLE_HEAVY_STARTUP=1 <venv python> -m pytest -p no:cacheprovider --basetemp "$TMPDIR/alb-<id>" -q --disable-warnings -p pytest_cov -p pytest_asyncio.plugin -p timeout --timeout=120 tldw_Server_API/tests/AuthNZ_SQLite --cov=tldw_Server_API/app/core/AuthNZ --cov=tldw_Server_API/app/core/Provider_Credentials --cov=tldw_Server_API.app.core.Usage.llm_budget_guard --cov=tldw_Server_API.app.core.Usage.llm_budget_middleware --cov=tldw_Server_API.app.services.authnz_scheduler --cov-report=term --cov-fail-under=35`, with `-p authnz_profile --durations=50` added for the profile (and `$TMPDIR/alb-prof` on `PYTHONPATH`).
- Template lever (only if migration replay dominates): a session-scoped fixture builds the template once under a fixed clean environment (`pytest.MonkeyPatch.context()` with `AUTH_MODE=multi_user`, `DATABASE_URL=sqlite:///<template under tmp_path_factory>`, a synthetic `JWT_SECRET_KEY`; `asyncio.run` of `reset_settings()`, `DatabasePool()` then `initialize()`, which runs `_create_sqlite_schema`, then `close()`; `reset_settings()` again). An autouse function fixture wraps `DatabasePool._create_sqlite_schema` with `monkeypatch.setattr`: when the pool's SQLite file does not exist, copy the template there with `sqlite3`'s backup API, then call the original. Never built from a test's own database. Skipped for modules whose file name contains `migration` and for modules that set `AUTHNZ_FRESH_SCHEMA = True` (the precedent is `USE_SHARED_JOBS_POSTGRES`). Tests that call `ensure_authnz_tables` or `apply_authnz_migrations` on their own path still build their own databases.
- Hashing lever (only if hashing is at least a tenth of the time): `pytest_configure` in the conftest sets `ARGON2_TIME_COST=1` and `ARGON2_MEMORY_COST=8` (the minimum for parallelism 1) in `os.environ` at session start, so `get_password_service()`'s process singleton and every later `PasswordService()` use the same parameters (mixed parameters would make sign-ins rehash and write). Tests only, never the workflow.

- [ ] **Step 1: Profile.** `authnz_profile.py` wraps `migrations.apply_authnz_migrations`, `PasswordService.hash_password` and `PasswordService.verify_password` with timers and prints each one's call count and total seconds at session end. Run `job.zsh` with the profile twice (`prof-before-1`, `prof-before-2`); use the second (warm) run's wall time W, migration seconds M and hashing seconds H.
- [ ] **Step 2: The decision rule.** Migration replay dominates when M is the largest timed cost and at least W/3: build the template lever. Hashing qualifies when H is at least W/10: build the hashing lever. Neither: stop and report the profile to the coordinator (another lever is a new decision).
- [ ] **Step 3: Implement** the levers that qualified. `run_py prof-check tldw_Server_API/tests/AuthNZ_SQLite`; a test that fails because of a lever gets the opt-out or is fixed in the test; no test is skipped or deleted.
- [ ] **Step 4: Measure.** `job.zsh` with the profile as `prof-after`, same machine, nothing else heavy running. Report W before and after and the percentage. Below 30 percent: report it, keep the levers that helped, and record the shortfall in TASK-NEW-1.
- [ ] **Step 5: Commit** `test(authnz): the SQLite AuthNZ suite builds its schema once and hashes passwords cheaply (TASK-NEW-1)`, naming only the levers built.

### Task 8: Records, Backlog, full verification and the pull request

Model: standard (sonnet), run by the coordinator.

**Files:** `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `CHANGELOG.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `Docs/Published/...`, `backlog/tasks/`.

- [ ] **Step 1: Backlog.** `task create "tests/AuthNZ_SQLite runs at least 30 percent faster" --id TASK-NEW-1 -l authnz,tests -d "The required AuthNZ coverage job (coverage-required.yml, authnz-coverage, 45 minutes) took 15 to 41 minutes in its last twelve runs. The limit stays; the directory's tests get faster: a migrated template database when the migration replay dominates, cheaper Argon2 settings in tests when hashing is at least a tenth of the time, measured with the job's own command." --ac "tests/AuthNZ_SQLite runs at least 30 percent faster locally with the job's command, measured before (warm) and after on the same machine" --ac "Migration tests still build their own databases"` (skip if Task 7 dropped out). Amend TASK-15700 criterion 4 with `--remove-ac` and `--ac`: "Active sessions: an emptied suspended-keys section hides its heading; keys with the same name get distinguishable Restore names; an empty sent_to list is not rendered; a 401 or 403 from the lock request points at signing in again; the page asks for the sessions list once per load (concurrent identical requests already share one through bgRequest, and the new-sign-in banner and the notification subscription fetch on their own schedule by design); the page has one h1".
- [ ] **Step 2: ADR 104.** Header "Related task" adds TASK-15700, TASK-NEW-1 if filed. The WebUI section's Server Admin bullet: "(owner decision, 2026-11-28; the standalone `admin-ui/` is TASK-15699)" becomes "(owner decision, 2026-11-28); admin-ui's users list does the same (TASK-15699)". Known limits: delete "`admin-ui/` shows nothing about a lock (TASK-15699)."; add "Session and API-key times are read as UTC and sent with `Z`; on PostgreSQL that holds while the database session's time zone is UTC (the pool sets none, and session expiry already depends on it: `expires_at` is stored as naive UTC and compared with `CURRENT_TIMESTAMP`)." Consequences: the follow-ups sentence drops TASK-15684 when Task 6 closed it, and TASK-15699.
- [ ] **Step 3: Other docs.** The design doc: a section "Changes from the burn-down clients plan (2026-11-29)" before "Left to the builder" (the zone type, admin-ui, the minors and the amended criterion 4, the fixture and the speed-up outcomes). `CHANGELOG.md` `[Unreleased]`, no new subsection: Added "admin-ui shows locked accounts and unlocks them (TASK-15699)."; Changed "Session and API-key times end in Z (TASK-15700)."; Fixed "Account-lock WebUI minors (TASK-15700)." The API guide's "List Active Sessions": add "Times are UTC and end in `Z`." Then `bash Helper_Scripts/refresh_docs_published.sh`; `git status --short Docs/Published` shows the ADR and the API guide.
- [ ] **Step 4: Full verification**, one process at a time, under the shared-checkout procedure; compare any failure with the base first; keep the logs until the PR body is written.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `TLDW_TEST_POSTGRES_REQUIRED=1 run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_session_cap_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_sessions_api_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_magic_link_flow_integration.py tldw_Server_API/tests/AuthNZ/integration/test_auth_integration_flow_extended.py` (and, when Task 6 changed `isolated_test_environment`, every file under `tests/AuthNZ/integration` and `tests/AuthNZ_Postgres`)
  - `run_py full-c tldw_Server_API/tests/AuthNZ/unit tldw_Server_API/tests/AuthNZ_Unit tldw_Server_API/tests/Admin tldw_Server_API/tests/Utils`
  - `run_py full-d <files>`, the files from `git grep -l -w -e SessionResponse -e APIKeyMetadata -e APIKeyCreateResponse -- tldw_Server_API/tests` and `git grep -l -E "/admin/users/[^\"']*/(sessions|api-keys|virtual-keys)|/users/api-keys|/auth/sessions|/users/sessions" -- tldw_Server_API/tests` (each alone; whole words, so `MeetingSessionResponse` and the like are left out, and the admin routes that share the schemas are in), without `tests/e2e` (it needs a live server) and from `git grep -l -e iso_datetime -- tldw_Server_API/tests`, minus the directories above
  - `run_py full-e tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `ui_test src/services src/utils src/components/Option/Settings src/components/Option/Admin src/components/Layouts src/routes src/design-system src/i18n src/entries`; `web_test __tests__ lib/__tests__`; `(cd "$WT/apps/tldw-frontend" && bunx vitest run -c vitest.extension.config.ts __tests__/extension --maxWorkers=2)`; `admin_test`; `(cd "$WT/apps/extension" && bunx vitest run tests/unit/verify-openapi-client-paths.test.ts --maxWorkers=2)`
  - Every frontend gate of Global Constraints, compared with its recorded base.
  - Triage `--enforce`; the OpenAPI `--check`; the shard check; `git diff --check origin/dev...HEAD`; ruff on every Python file the PR touches; bandit on touched app files if installed, else record the skip.
  - Task 6's runs and Task 7's before and after are part of the evidence.
- [ ] **Step 5: Close the tasks.** TASK-15699, TASK-15700, and TASK-15684 and TASK-NEW-1 when their tasks ran: `task edit <id> --check-ac ...` for every criterion that holds, the DoD items that hold, `--final-summary` (what changed, the test proving each criterion, run counts, the measurement or the shortfall), `--status Done`. A dropped task stays open with a note saying why. Commit `docs(authnz): ADR 104 and the guides record the zone designator and the admin-ui unlock; close TASK-15699, TASK-15700` (adding the other ids closed).
- [ ] **Step 6: Review before the PR.** A clean-subagent `/superpowers:requesting-code-review` on `origin/dev...HEAD`; fix what it finds (each fix its own commit with a TASK id) and rerun the affected Step 4 runs.
- [ ] **Step 7: PR.** Push; open against `dev`; arm it for the merge queue once the review outcome is posted. Body: Behaviour changes; the amended criteria and why; "CI on dev runs static checks only (ADR-106); the tests below were run locally" with every run's counts and skips; Task 6's 20 runs and outcome (and why there were no restarts); Task 7's before and after; what was not run (a clean-install `verify:openapi`, the live checks in Not verified); the frontend gates against their base; the shard check; bandit; that PR A came first; the Change summary from the owner. Post the review outcome on the PR.

## Changes during execution (2026-12-01)

- **Built by the coordinating session**, task by task with tests first, because the subagent models were over their weekly limit; the tasks and the whole range were reviewed by reviewers with no part in building them.
- **Task 7 is not in this pull request.** It is filed as `TASK-NEW-1` and gets a pull request of its own: its template-database lever changes how every AuthNZ SQLite test builds its schema, and its before and after need four full coverage runs on a machine that runs nothing else. Task 8's Backlog step files the task without closing it.
- **Task 6.** The traced run named the caller the pre-flight inferred: task `llm-provider-overrides-refresh-service`. After the review the fixture does a second thing: it puts back the healthy override store that never expires. Startup had turned its expiry back on, so a later read could still start a recovery that asks for the pool on the app's loop. A test in `test_isolated_database_teardown.py` pins both. The first series of fresh-process runs was stopped at 8 of 8 passed when the fixture changed; the 20 runs of criterion 3 are on the final fixture. Task 8's PostgreSQL run covers every file that uses the fixture (it is used far beyond `tests/AuthNZ/integration`, and `tests/AuthNZ_Postgres` does not use it).
- **Task 5.** The session line goes only when the stored access token has expired and the refresh token is missing or expired too: an access token lasts 30 minutes, a session 7 days. An empty address in the form that mails a link moves the keyboard into the field. The Sentry scrub also covers a token in a JSON string, in a list of pairs and in other letter cases.
- **Task 4.** The status line of the suspended-keys section stays the same element when the heading goes (a status element swapped for a new one is not announced by every screen reader). The web-refresh tests collect the two expected diagnostics in one place, by their exact first argument, and fail on any other console output.
- **Task 3.** `onAccountLocked` does not read the stored connection again, as its Interfaces line says. It remembers the config `getConfig` last handed the request (the rotated one after a refresh) and ends that session only while its tokens are still the stored ones. Reading the connection again and comparing the user would have signed out a newer sign-in of the same account when a 423 arrived late; the review before the push found that.
- **The review before the push** also changed: the lock request's 401 and 403 message (a 403 is not always an ended sign-in), the admin console's success text (an unlocked account can still be deactivated), the key audit log's time (it carries its zone too), and records.
- **Task 2.** A fifth test covers a failed unlock.
- **Task 1.** PostgreSQL sent the times without a zone too (its columns are `TIMESTAMP`), not only SQLite.

## What this pull request does not do

- Build the suite speed-up of Task 7 (see "Changes during execution").
- Change the AuthNZ coverage job's 45-minute limit or its workflow.
- Add a shared in-flight promise to `listAuthSessions`, or cache the sessions list.
- Remove the WebUI's read-as-UTC rule.
- Change the admin-ui user detail page.
- Restart the shared test PostgreSQL container.
- MFA, the background pause and the Jobs int owner: PR A.

## Not verified

1. **PostgreSQL timestamps read as UTC.** `sessions` and `api_keys` columns are `TIMESTAMP` without zone, filled with `CURRENT_TIMESTAMP` in the database session's time zone; Task 1 labels them UTC. Settle with `SHOW TimeZone` on the AuthNZ pool's connection (local container and a deployment); if it is not UTC, the label is as wrong as the WebUI's assumption was, and the ADR limit says so.
2. Whether `TypeAdapter(UtcDatetime)` accepts the space-separated SQLite time. Settled by Task 1's first run.
3. Whether antd 6's static `Modal.confirm` honours `ConfigProvider.config({ theme: { token: { motion: false } } })` in jsdom, so the Cancel test can see the dialog leave. Settled by Task 4's red check; if not, assert the close another way that the red check proves.
4. Settled by the pre-flight: `lucide-react` 0.468.0 (admin-ui's locked version) exports `LockOpen`.
5. The source of the web-refresh test warnings (Task 4 Step 4).
6. A clean-install `bun run verify:openapi` in `apps/packages/ui` is not reproduced (disk rule); Task 3 shows the script resolves from the shared UI package.
7. Task 6's trigger is settled except for the caller's name, which Step 2 settles; one run of the lock file takes 4 to 6 minutes.
8. Task 7's profile numbers; whether building the template through `DatabasePool().initialize()` in a session fixture under `asyncio.run` leaves no global state behind (the pool is closed and settings reset after it); whether `pytest_configure` sets the Argon2 variables before anything creates the password-service singleton.

## Self-review

Run once over the written plan; what it changed is listed under each check.

- **Spec coverage.** TASK-15699: Task 2. TASK-15700: criteria 1, 5, 10 Task 3; 4 and 8 Task 4; 2, 3, 6, 7, 11 Task 5; 9 Task 1. TASK-15684: Task 6 (criterion 3 is the 20 passing runs). TASK-NEW-1: Task 7. Records and the criterion-4 amendment: Task 8. No gap found.
- **Step scan.** Changed: Task 3's other-account test had the refresh answer a token for user 43; `refreshAuth` passes the expected user (`expectedUserId`) to `refreshAuthDirect`, so that refresh may fail before any 423 and the test could pass without reaching `onAccountLocked`. It now stores the other account's config just before the 423, and is marked a guard (it passes before the change too).
- **Type consistency.** `UtcDatetime` is the same in Task 1 and Review Focus 1; `securityUnlockUser` and `security_locked_at` match between Task 2's Interfaces and tests; the locale keys `keyRestoreAriaPrefixed` and `lockSignInAgain` match between Task 4's Interfaces and tests. No mismatch found.
- **Review Focus.** Five lines, each with its test in the owning task (Tasks 1, 3, 3, 5, 5).
- **Gates.** Every frontend gate is compared with its recorded base, since several fail on `dev` already; admin-ui's install is a Setup step under the disk guard.
- **Proportion.** Test code only for the zone tests; the rest as names with assertions; no function body.
