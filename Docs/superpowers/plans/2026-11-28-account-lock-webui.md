# Account Lock WebUI and Admin UI (PR 3b) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Save as: `Docs/superpowers/plans/2026-11-28-account-lock-webui.md` (the branch's first commit).

**Goal:** A user can lock their own account from the Active sessions page, come back by clicking the mailed link, restore suspended API keys and set a new password, all in the WebUI; every browser of a locked account is signed out with a notice that says what to do; an administrator sees locked accounts and unlocks them.

**Architecture:**
- No API change. The `/auth/magic-link` page decodes the link token's claims for display only (`email`, `purpose`, `restore_email`): it names the account before the button and picks the after-unlock notice from them. The server stays the only judge of the token.
- Client state: a locked-account notice in `session-identity.ts` beside the session-replaced notice; `auth-errors.ts` classifies 423 `account_locked`; `request-core.ts` calls a new optional runtime hook on a 423 `account_locked`, and the web direct runtime implements it with the existing refresh-session invalidation, so the shell signs the browser out through the path it already uses for a dead refresh token.
- Web pages (`apps/tldw-frontend`): real `/auth/magic-link` (redeem on click) and `/auth/reset-password` pages, public routes in `_app.tsx`, served with `Referrer-Policy: no-referrer`; browser Sentry events lose `token=` values in the builds that load Sentry; the sign-in page gets the locked panel, "Send me a new link" and "Forgot password?" through one small shared form.
- Shared UI (`apps/packages/ui`, also in the extension): the Active sessions page gets the lock control, the suspended API keys section and a one-time after-unlock notice carried in `sessionStorage`; the Server Admin users table gets a Locked badge and an Unlock action on the existing reason-and-password dialog.
- Server, one line: the lock mail's token line names the Settings field.

**Tech Stack:** TypeScript, Next.js pages router, React, antd, the design-system primitives, vitest and Testing Library; one jinja2 mail template and pytest.

**Spec:** `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` sections 2, 3, "Changes from the PR 3 plan (2026-11-26)" (wins over section 3) and "Left to the builder"; `Docs/ADR/104-account-security-lock.md` (whole file, "Known limits" in particular).

## Behaviour changes

- The "Your account was locked" mail says to copy the token into the "Magic link token" field in Settings (WebUI or extension) instead of "where the page asks for it".
- `/auth/magic-link?token=...` is a real page in self-hosted mode. Before the button it says which address the link signs in to and, for an unlock or take-back link, what pressing it will do; it says when this browser is signed in to another account. It removes the token from the address bar on load, signs in only when the button is pressed, and lands on `/settings/sessions` (with a one-time notice after an unlock link) or on `/`. A refused link offers "Send me a new link" where a new link can help.
- `/auth/reset-password?token=...` is a real page in self-hosted mode: the password rules, the new password twice, then the sign-in page with a success line. The sign-in page has "Forgot password?".
- Both pages, and every other `/auth/*` path, are served with `Referrer-Policy: no-referrer`.
- In webpack builds started with `NEXT_PUBLIC_SENTRY_DSN` set (`dev:webpack`, `compile`, `compile:prod`, `compile:dev`), the only builds that load Sentry, browser Sentry events replace `token=` values with `token=[redacted]`.
- In hosted mode (`NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE=hosted`) both pages still render today's placeholders.
- A 423 `account_locked` at sign-in shows "This account is locked" with "Send me a new link". The Settings and onboarding connection forms show a locked sentence instead of "Login failed. See Health & diagnostics ...".
- A 423 `account_locked` on any signed-in request through the shared client ends this browser's session once (no refresh, no retry) and the sign-in page shows the locked notice.
- The Active sessions page (multi-user mode, browser session only) offers "Lock account" or says in one line why it cannot; lists API keys the lock suspended with "Restore"; and once, right after an unlock link, says what happened with "Email me a link to set a new password". It makes up to two more requests when it loads: lock availability and the API-key list.
- The Server Admin users table shows a "Locked" badge and an "Unlock" action on locked accounts.
- Lock, "Send me a new link" and forgot-password requests wait up to 60 seconds for the server (it sends the mail before it answers).

## Owner decisions

Recorded by the owner; the plan builds them.

- 2026-11-26 (Q4): suspended keys are restored from the Active sessions page through `POST /users/api-keys/{key_id}/unsuspend`; there is no new API-keys page.
- 2026-11-26 (Q3): lock is offered only when the link can be opened (multi-user, `EMAIL_PROVIDER=smtp`, `PUBLIC_WEB_BASE_URL`, verified email).
- 2026-11-26 (option A): the link to the previous address takes the account back and voids the password; the owner then sets a password through forgot-password.
- 2026-11-26 (Q6): no MFA step on unlock (TASK-15680).
- 2026-11-27: the Change summary of this PR is waived.
- 2026-11-28: **setting a password from the WebUI is built.** Task 4 (a real `/auth/reset-password` page and "Forgot password?" on the sign-in page) and the "Email me a link to set a new password" button in Task 6. Why it was asked: no WebUI code calls `forgot-password`, `reset-password` or `change-password` (the only reset is the administrator's, `apps/packages/ui/src/services/tldw/domains/admin.ts:75-101`), and every reset mail links to `/auth/reset-password` (`email_service.py:997-1003`), a placeholder until now; so forgot-password did not work for anyone from the WebUI, and after a take-back only an administrator or an API call could give the account a password. No change-password form.
- 2026-11-28: **unlock is added only to `ServerAdminPage.tsx`** (at `/admin/server`), and Task 8 files the follow-up `TASK-15699` for the standalone `admin-ui/` app (`admin-ui/app/users/page.tsx`, with its own `usePrivilegedActionDialog`), which shows nothing about a lock. The design asks for "the admin Unlock dialog" without naming an app (design, "Changes from the PR 3 plan", first bullet).

## Decisions the owner should see

No question is open.

**Hosted distribution (settled, not blocking).** The private overlay repository was read on 2026-11-28 (read-only, by the coordinator):
- It pins this repository as a submodule and keeps its own frontend pages, including its own `pages/_app.tsx`, `pages/login.tsx`, `pages/auth/magic-link.tsx` and `pages/auth/reset-password.tsx`. The public pages this PR makes real are never served to hosted users, so keeping the placeholders in hosted mode here changes nothing for them.
- It carries a patch stack on this repository's shared UI. Its patches touch seven files this plan also changes: `apps/packages/ui/src/services/tldw/request-core.ts`, `TldwAuth.ts`, `TldwApiClient.ts`, `services/background-proxy.ts`, `services/tldw/domains/admin.ts`, `routes/route-metadata.ts` and `apps/tldw-frontend/pages/_app.tsx`. Its next intake of this repository past this PR needs those patches rebased (Global Constraints keeps this PR's edits there small and local).
- Its own magic-link page redeems the link when the page loads and does not name the account, and nothing in it handles a 423 `account_locked`. Those are the overlay's to fix at its next intake; nothing in this PR.

**Decisions the plan makes (not blocking):**

- **The after-unlock notice comes from the link's own claims, not from a server answer.** On success the page reads the claims it already decoded: `purpose === "account_unlock"` means an unlock link, and `restore_email === true` means a take-back link. Both are minted only by `send_lock_mail` (`core/AuthNZ/account_lock.py:551-556`, `additional_claims={"purpose": UNLOCK_PURPOSE, "restore_email": is_previous}`), which every lock mail and every resent unlock link (`resend_unlock_link`, `:419-434`, from `magic-link/request` and `forgot-password` on a locked account) goes through. `restore_email` is on every unlock link, `false` for the current address and `true` for the previous one, so the page tests `=== true`, as the server does (`take_back_address`, `:178`; `redeem_unlock`, `:391`). Plain sign-in links carry neither claim (`request_magic_link` mints them without `additional_claims`, `EP:3065-3069`). The server pins these claims in `tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py:347-348` and `:357-358`. Costs, stated plainly:
  - The WebUI now depends on two claim names of the link token. A rename on the server silently turns every unlock landing into an ordinary sign-in landing (no notice), with nothing failing.
  - The page cannot tell "this link unlocked the account" from "the account was already unlocked when the link was redeemed" (an administrator or another link got there first: `redeem_unlock` returns False through `clear_lock`, `:307-308`, and the sign-in proceeds). The notice is worded so it holds either way: whichever unlock ran ended every session and token from before it (`_clear_once` step 4 `_revoke_sessions`, `:265`, and step 7 `credentials_valid_after`, `:273-275`) and suspended the recent keys (steps 3 and 6, `:264`, `:268`). What does not hold in that case is "every other session was signed out": sessions signed in after the earlier unlock stay live, so the notice says "Sessions and sign-ins from before the unlock no longer work; the list below shows the sessions signed in since."
  - A take-back link redeemed after the address was already restored shows the take-back notice. Its statements still hold in two of three cases: the address the link was sent to is the account's email (the route refuses the sign-in otherwise, `magic_link_email_current`, `EP:3354-3355`), and the password set before a take-back no longer works because some take-back ran (`_take_address_back`, `:245-255`). It does not hold in one case: after a completed take-back the owner set a new password and the account was locked again; a second take-back link then unlocks plainly (`second_link`, `:393-401`), the owner's new password still works, and the notice wrongly says the old one does not. The next password sign-in shows it works; nothing is lost.
  - Alternative: the server says what it did (a `MagicLinkTokenResponse` subclass with `account_unlocked` and `password_reset_required`, computed in the route); cost: about eight Python tests (one on PostgreSQL), a schema change and an OpenAPI regeneration.
- **The page names the account before the button** (the review's blocker). Anyone can request a link for their own address and send it to someone else; one press would sign the victim into the sender's account, where everything the victim then uploads is the sender's. The decoded `email` claim is shown above the button; nothing else uses the decoded claims except the landing choice above.
- **Redeem on click, not on load** (requester decision, marked for the owner). Mail scanners that open links and run their scripts would otherwise spend the single-use link and unlock the account, or with a take-back link void the password and leave a session in the scanner, before the owner reads the mail. Cost: one click. Alternative: redeem on load; cost as said.
- **The token leaves the address bar and the session history entry on load** (`router.replace(path, undefined, { shallow: true })`), not only after a sign-in. It stays in the browser's history list and in access logs (Known limits). Cost: reloading the page loses the token; the page says to open the mail link again (the link is still unspent).
- **`Referrer-Policy: no-referrer` on `/auth/*`.** `next.config.mjs` sets `strict-origin-when-cross-origin` for every path (`:117-121`), so every same-origin request the page makes (its `/_next/static` chunks, and in quickstart mode the proxied `/api/*` calls) would carry the full URL, token included. A `<meta name="referrer">` tag as well is declined: the app is served by Next's own server (`output: 'standalone'`), which sends the header with the first response, before any subresource loads.
- **The Sentry scrub goes only where Sentry loads: the browser config, in webpack builds.** `next.config.mjs:266-280` wraps the config with `withSentryConfig` only when `NEXT_PUBLIC_SENTRY_DSN` is set. The installed `@sentry/nextjs` (9.47.1, in the main checkout's `apps/tldw-frontend/node_modules`) injects `sentry.client.config.ts` into the client entries only through its webpack config (`build/cjs/config/webpack.js:328-329`, `:414-450`, `:542-547`) and warns that Turbopack does not load that file (`:334`). The webpack scripts are `dev:webpack` and `compile`, `compile:prod`, `compile:dev` (`package.json:10`, `:15-17`; the CI UX gates also run `bun run dev -- --webpack`, `.github/workflows/frontend-ux-gates.yml:80`). The default `dev` (`package.json:9`, Next 16 defaults to Turbopack), `build`, `build:prod` (`package.json:12-13`, `--bundler=turbopack`, `scripts/build-with-profile.mjs:35`) and the WebUI image (`Dockerfiles/Dockerfile.webui:52`, `build:prod`, no DSN among its build arguments `:31-42`) load no Sentry client: the app has no `instrumentation-client.ts`. `sentry.server.config.ts` and `sentry.edge.config.ts` load in no build: nothing imports them, there is no `instrumentation.ts`, and the webpack config does not inject them. So the scrub goes into `sentry.client.config.ts` only; the server and edge configs are left alone (Known limits).
- **Moving the token to the URL fragment** (`#token=`) would keep it out of access logs and Referer entirely, but changes what every mail carries and what every older mail still holds; not in this PR.
- **The two auth pages are public routes in the shell** (`_app.tsx`: no layout, no first-run gate, no redirect to `/login`). Without it a signed-out multi-user browser, which is exactly the browser the lock just signed out, is sent to `/login` before the page renders. No viable alternative.
- **The magic-link page does not gate on the browser's own auth mode.** A browser that never connected (the mail opened on a phone) is seeded as `single-user` by `extension/shims/runtime-bootstrap.ts` (`seedTldwConfigFromEnv`), even against a multi-user server. The page always offers the button; a single-user server answers 400 "Magic link sign-in is only available in multi-user mode", and the page says the server does not use emailed links.
- **The after-unlock notice travels in `sessionStorage`, not in the URL.** A query parameter could be put in any link and would replay on reload. The magic-link page writes `sessionStorage["tldw:unlock-landing"] = '{"kind":"unlocked","at":<epoch ms>}'` or `'{"kind":"taken_back","at":<epoch ms>}'`; the sessions page reads it once, ignores it when it is older than five minutes (a tab closed before the landing and later restored brings `sessionStorage` back), removes it and shows the notice. `/login?password_reset=done` stays a query parameter: anyone can craft it, and the worst it does is show "Your password was changed".
- **A failed API-key list hides the suspended-keys section, silently, on every failure.** A 403 comes from every unverified account (`users.py:825-826`, `:260-264`), which cannot have been locked (lock needs `is_verified`, `account_lock.py:522`). For other failures the review offers no evidence that a line helps, and a suspended key does not work, so leaving it unlisted until the next visit loses nothing. Cost: right after an unlock, a failed list looks like "no suspended keys".
- **A lost lock answer is checked once.** When the lock request ends without an HTTP answer (network error, timeout) or with a 5xx, the page calls `GET /api/v1/auth/sessions` once: a locked account's token gets 423 there (pinned by `test_account_lock_endpoint_sqlite.py:58-59`, `:148`). On 423 it follows the locked path; otherwise it says "Could not lock the account. Try again." and promises nothing.
- **An administrator sees one more line in the lock confirmation.** The component reads `role` from the access token it already holds (`useCanonicalConnectionConfig().config.accessToken`, decoded for display only; `create_access_token` writes `role`, `jwt_service.py:205-213`); no request. The line says that if the mail cannot reach them, only an administrator with rights over the account, or the server console (`reset_admin_password`, ADR-104 "Other behaviour"), can unlock it.
- **The take-back notice mentions an authenticator code the owner never set up** (ADR-104 Known limits: an intruder can enrol MFA before the lock; the WebUI has no MFA page; TASK-15680), worded so an owner with their own authenticator reads that nothing changes for them.
- **After locking, this browser signs itself out with `tldwAuth.logout()`** (one refused request) so tokens, the refresh timer and per-user stores are cleared the usual way, then opens `/login` (web) or `/settings/tldw` (extension).
- **The Active sessions page loads lock availability and the API-key list once each** (multi-user mode, a browser session, this page only). Alternative: load keys only after an unlock; cost: suspended keys are invisible on later visits.
- **No "Revoke" for a suspended key the owner does not recognise.** A suspended key does not work, so the page says to leave it. Alternative: add Revoke (`DELETE /api/v1/users/api-keys/{key_id}` exists); cost: one more destructive control and its tests; the design does not ask for it.
- **The extension's background worker gets no 423 handling.** Its refresh path (`entries/background.ts`, `terminalMarkerPublications`) has its own marker publication; mirroring it is more risk than this PR needs. Known limit.
- **The web-only `apiClient` (`apps/tldw-frontend/lib/api.ts`, used by notifications, VN, connectors and characters) gets no 423 handling.** The session ends at the next shared-client request (the shell re-checks on focus, `online` and every config change, `_app.tsx:397-401`). Known limit.
- **Unlock is added only to `ServerAdminPage.tsx`** (owner decision, 2026-11-28).
- **The older web auth path is left alone.** `apps/tldw-frontend/lib/auth.ts` (the old `authService`, which maps a 423 to "contact an administrator") is imported only by `__tests__/auth.logout.test.ts` and `__tests__/auth.mode.test.ts`; no page uses it. Nothing in the frontend reads a `token` query parameter today, and there is no self-service forgot-password, reset-password or change-password form.

## Global Constraints

- Base branch `dev`; the work happens in a new git worktree on branch `feat/account-lock-webui` created from `origin/dev` after the follow-up pull request (TASK-15678, TASK-15681) has merged. The plan file itself is the branch's first commit.
- CI on a pull request to `dev` runs only syntax and static checks (ADR-106, 2026-11-28): no test suite, no coverage, no browser tests. The local runs are the test evidence and the PR body must say so.
- `WT=/Users/macbook-dev/Documents/GitHub/tldw_server/.claude/worktrees/account-lock-webui`. Every command below runs from `$WT` unless it says `cd`.
- Python, one pytest process at a time: `run_py <id> <files...>` means `zsh ~/.cache/claude-tools/disk_guard.zsh "$TMPDIR/alw-<id>" -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest -p no:cacheprovider --basetemp "$TMPDIR/alw-<id>" -q -rfEs <files...>`. Always add `--ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py` when running `tldw_Server_API/tests/lint`. Remove `$TMPDIR/alw-<id>` when the run ends. The guard refuses under 100 GiB free; never work around it.
- Frontend, one vitest process at a time:
  - `ui_test <files...>` means `(cd "$WT/apps/packages/ui" && bunx vitest run <files...> --maxWorkers=2)`.
  - `web_test <files...>` means `(cd "$WT/apps/tldw-frontend" && bunx vitest run <files...> --maxWorkers=2)`.
  - Type-check: `(cd "$WT/apps/packages/ui" && bun run typecheck)` and `(cd "$WT/apps/tldw-frontend" && bun run typecheck --incremental false)`; the `error TS` count stays 0 for each: Setup Step 5 recorded 0 for the shared UI (`$TMPDIR/alw-tsc-ui-base.txt`) and 0 for the web app (`$TMPDIR/alw-tsc-web-base.txt`). `(cd "$WT/apps/tldw-frontend" && bunx tsc --project tsconfig.strict.json)` passes.
  - Lint: `(cd "$WT/apps/tldw-frontend" && bun run lint)` (WebUI, `eslint .`) and `(cd "$WT/apps/tldw-frontend" && bun run lint:ui)` (shared UI, with the frozen suppressions file `eslint-suppressions.packages-ui.json`; never add suppressions); `(cd "$WT/apps/tldw-frontend" && node scripts/check-shared-hooks.mjs)`; `(cd "$WT/apps/tldw-frontend" && bun scripts/check-ui-import-cycles.mjs)`.
  - Design system: `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`. New shared UI uses `Alert` and `Badge` from `@/components/ui/primitives` and `EmptyState`/`LoadingState` from `@/components/ui/feedback`, never antd `Alert`, `Badge`, `Empty`, `Result`, `Spin` or `Tag`.
  - i18n: `(cd "$WT/apps/extension" && bun run check:i18n:dupes)` and `ui_test src/i18n/__tests__`. English only: new shared-UI strings go into `apps/packages/ui/src/assets/locale/en/settings.json` and every `t()` call carries the English fallback, as #3635 did, except the two locked-notice constants Task 1 adds to `session-identity.ts`, which follow the precedent of `SESSION_REPLACED_MESSAGE` beside them (`session-identity.ts:6-7`, plain English rendered only by the web sign-in page, `routes/login.tsx:86`). Web-only pages use plain English strings, as `routes/login.tsx` does.
  - Client paths against the spec: `(cd "$WT/apps/packages/ui" && bun run verify:openapi)`. Every path this plan calls is already in `apps/packages/api-types/paths.d.ts` (`:246`, `:342-343`, `:347`, `:350-351`, `:360`, `:1783`, `:1787`).
- Web route files (`apps/tldw-frontend/routes/*`) are rendered on the server too (`pages/login.tsx` re-exports without `ssr: false`): import `TldwAuth` and `TldwApiClient` dynamically inside handlers and effects, as `routes/login.tsx:53`, `:150` do. Static imports only of modules with no browser access at load (`deployment-mode`, `session-identity`, `auth-errors`, `utils/media-navigation-scope`, the web `EmailLinkForm`, the web `useLinkToken` hook in `routes/use-link-token.ts`).
- PostgreSQL: this PR changes no SQL and no route, so it adds no PostgreSQL test; the full verification still runs the lock file on PostgreSQL against the local Docker container the AuthNZ fixture provides (`tldw_Server_API/tests/AuthNZ/conftest.py`), and a skipped PostgreSQL test is reported, never counted as passed.
- Gates to run before the PR: `Helper_Scripts/ci/test_quality_triage.py --enforce`; the OpenAPI check `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/export_openapi_schema.py --check apps/packages/api-types/openapi.fingerprint.json --check-paths apps/packages/api-types/paths.d.ts` (it must pass unchanged: no API change); `Helper_Scripts/ci/check_shard_coverage.py` (this plan adds no Python test file, so it must pass unchanged); `git diff --check`; the function-size and endpoint-monkeypatch ratchets under `tldw_Server_API/tests/lint`.
- Backlog tasks are created and edited only with `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task ...`. `TASK-15698`, the task this PR closes, was created in Setup Step 6; Task 8 Step 8 creates the `admin-ui/` follow-up with the explicit id `TASK-15699`. Stage with `git add -A backlog/tasks`.
- Seven files this plan changes are also patched by the private hosted overlay, whose next intake of this repository must rebase those patches: `apps/packages/ui/src/services/tldw/request-core.ts`, `apps/packages/ui/src/services/tldw/TldwAuth.ts`, `apps/packages/ui/src/services/tldw/TldwApiClient.ts`, `apps/packages/ui/src/services/background-proxy.ts`, `apps/packages/ui/src/services/tldw/domains/admin.ts`, `apps/packages/ui/src/routes/route-metadata.ts` and `apps/tldw-frontend/pages/_app.tsx`. Keep the edits there small and local: add, do not move, reformat or rename surrounding code.
- No `git stash`, no `--no-verify`, no new dependency, no trailing whitespace in any committed file (a pre-commit hook rejects it, and that includes this plan).
- The "Change summary" section of the PR body is waived by the owner for this PR (2026-11-27).
- Every refusal a user can see names what to do next; no message reveals whether an address belongs to an account (the server's generic answers are shown as they are).
- No request is added to the load of `/notes` or `/chat`: `apps/tldw-frontend/e2e/ux-regression/baselines/request-budget.json` fails in both directions. The new calls are on the sessions page and on the auth pages only; the 423 hook makes no request.
- Shared components, hooks and routes never import `@/services/background-proxy` (ESLint rule): they call functions in `services/` modules (`auth-sessions.ts`, `TldwAuth.ts`, `domains/admin.ts`).
- Decoded token claims are for display and for choosing the landing only; nothing is allowed or refused on them.
- Re-verify every cited line at branch time. Anchors were read at `644109ac2d`; cite by name when a line moved. Line numbers are at `644109ac2d`, before any task; in a file an earlier task changed, find the anchor by the name given next to it. `EP` means `tldw_Server_API/app/api/v1/endpoints/auth.py`.
- Each of Tasks 1 to 8 ends with a commit whose message cites `TASK-15698` and ends with the `Co-Authored-By` trailer from the executing session's attribution reminder (second `-m`). Setup's plan commit predates the task id (Setup's Backlog commit names it), and Task 9 commits only the Backlog close (Step 15), with the same citation and trailer.

## Review Focus

1. **The link opened in a signed-out multi-user browser** (the browser the lock just signed out): the shell's gate in `_app.tsx` sends every non-public route to `/login`, so the page would never render. Expected: the page renders and nothing navigates. Pinned in Task 3: `renders %s for a signed-out multi-user browser without sending it to /login` (both auth routes).
2. **A mail scanner or link preview that loads the page and runs its scripts, and the token in transit.** Expected: no redemption, the token gone from the address bar, no Referer carrying it, and no browser Sentry event carrying it where this build loads Sentry. Pinned in Task 3: `does not redeem on load and removes the token from the address bar`, `serves /auth pages with Referrer-Policy no-referrer after the global rule`, `replaces token values in every string of an event`.
3. **A link for someone else's account** (one press would sign the victim into the sender's account). Expected: the page names the address before the button and says when this browser is signed in to another account. Pinned in Task 3: `shows the address the link signs in to before the button`, `shows no address when the link has none it can read`, `says when this browser is signed in to another account`.
4. **A locked tab with several requests in flight.** Expected: one sign-out, no refresh attempt, no retry, no loop. Pinned in Task 1: `signs a locked session out without refreshing or retrying when two requests answer 423` and `sends nothing for a request after the sign-out`.
5. **A slow or lost lock answer.** Lock, "Send me a new link" and forgot-password send the mail before they answer, with a 15-second SMTP connection timeout per recipient, longer than the 10-second default (`utils/request-timeout.ts:93-95`; an explicit timeout wins, `:48`). Expected: the client waits up to 60 seconds, and when the lock answer is lost anyway, it checks once and follows the locked path. Pinned in Task 2 (`requestMagicLink ... waits up to 60 s`), Task 4 (`requestPasswordReset ... waits up to 60 s`) and Task 5 (`lockAccount posts with a 60 s timeout`, `confirms a lock whose answer was lost`, `says only that the lock failed when the check finds no lock`).

## Files

Create:
- `apps/tldw-frontend/components/auth/EmailLinkForm.tsx`
- `apps/tldw-frontend/routes/auth-magic-link.tsx`, `apps/tldw-frontend/routes/auth-reset-password.tsx`, `apps/tldw-frontend/routes/use-link-token.ts`
- `apps/tldw-frontend/lib/sentry-scrub.ts`
- `apps/packages/ui/src/components/Option/Settings/AccountLockControl.tsx`, `SuspendedApiKeys.tsx`
- Tests: `apps/packages/ui/src/services/tldw/__tests__/request-core.account-locked.test.ts`, `TldwAuth.email-links.test.ts`; `apps/tldw-frontend/__tests__/pages/auth-magic-link.test.tsx`, `auth-reset-password.test.tsx`, `apps/tldw-frontend/__tests__/next-config-auth-referrer.test.ts`, `apps/tldw-frontend/__tests__/sentry-scrub.test.ts`, `apps/tldw-frontend/__tests__/hooks/use-link-token.test.tsx`; `apps/packages/ui/src/components/Option/Settings/__tests__/AccountLockControl.test.tsx`, `SuspendedApiKeys.test.tsx`; `apps/packages/ui/src/components/Option/Admin/__tests__/ServerAdminPage.security-unlock.test.tsx`

Modify (server): `tldw_Server_API/app/core/AuthNZ/email_service.py` (two template lines); test `tldw_Server_API/tests/AuthNZ/unit/test_email_service.py`.

Modify (client): `apps/packages/ui/src/services/tldw/session-identity.ts`, `services/auth-errors.ts`, `services/auth-sessions.ts`, `services/tldw/request-core.ts`, `services/background-proxy.ts`, `services/tldw/TldwAuth.ts`, `services/tldw/TldwApiClient.ts`, `services/tldw/domains/admin.ts`, `utils/media-navigation-scope.ts`, `routes/route-metadata.ts`, `components/Option/Settings/ActiveSessionsSettings.tsx`, `components/Option/Admin/ServerAdminPage.tsx`, `assets/locale/en/settings.json`; `apps/tldw-frontend/pages/_app.tsx`, `next.config.mjs`, `sentry.client.config.ts`, `routes/login.tsx`, `pages/auth/magic-link.tsx`, `pages/auth/reset-password.tsx`; tests `services/tldw/__tests__/session-identity.test.ts`, `TldwAuth.session-identity.test.ts`, `services/__tests__/auth-errors.test.ts`, `background-proxy.web-refresh.test.ts`, `auth-sessions.test.ts`, `components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`, `apps/tldw-frontend/__tests__/pages/login-page.test.tsx`, `__tests__/app/app-layout.test.tsx`, `__tests__/navigation/hosted-placeholder-pages.test.tsx`, `e2e/workflows/hosted-placeholder-routes.spec.ts`.

Modify (records, Task 8): `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md` (not mirrored), `Docs/API-related/AuthNZ-API-Guide.md`, `Docs/User_Guides/WebUI/Start_Account_Settings.md`, `CHANGELOG.md`, the `Docs/Published` mirror, `backlog/tasks/`.

---

### Setup: branch, plan commit, Backlog task, baselines

- [ ] **Step 1: Precondition.** `git -C /Users/macbook-dev/Documents/GitHub/tldw_server fetch origin dev && git -C /Users/macbook-dev/Documents/GitHub/tldw_server log origin/dev --oneline -200 | grep -c "TASK-15681"` prints at least 1. If not, stop.
- [ ] **Step 2: Worktree.** `git -C /Users/macbook-dev/Documents/GitHub/tldw_server worktree add .claude/worktrees/account-lock-webui -b feat/account-lock-webui origin/dev`. Work only there.
- [ ] **Step 3: Plan commit.** `cp /Users/macbook-dev/.cache/t13950-ledgers/2026-11-26-account-lock/plans/2026-11-28-account-lock-webui.md "$WT/Docs/superpowers/plans/"`; `git add` the plan, then `git diff --cached --check` clean; commit `docs(plan): account lock WebUI and admin UI (PR 3b)`.
- [ ] **Step 4: Frontend dependencies.** `(cd "$WT/apps" && bun install --frozen-lockfile)`. The worktree has no `node_modules`; remove the worktree (and with it the install) when the PR has merged.
- [ ] **Step 5: Type-check baselines.** `(cd "$WT/apps/packages/ui" && bun run typecheck) > "$TMPDIR/alw-tsc-ui-base.txt" 2>&1; (cd "$WT/apps/tldw-frontend" && bun run typecheck --incremental false) > "$TMPDIR/alw-tsc-web-base.txt" 2>&1`; `grep -c "error TS"` of each. Recorded: 0 for the shared UI (`$TMPDIR/alw-tsc-ui-base.txt`) and 0 for the web app (`$TMPDIR/alw-tsc-web-base.txt`); Global Constraints and Task 8 Step 7 compare against these, so the count stays 0.
- [ ] **Step 6: Backlog.** `task create "WebUI and admin UI for the account lock (PR 3b)" --id TASK-15698 -l authnz,webui,security -d "The WebUI half of ADR-104: redeem unlock links by a click, react to account_locked, lock from Active sessions, restore suspended keys, set a password from the reset link, admin unlock." --ac "/auth/magic-link names the address the link signs in to (and what an unlock or take-back link does) before the button, says when this browser is signed in to another account, removes the token from the address bar on load, redeems only on a click, and lands on Active sessions with a one-time notice after an unlock link or on / otherwise; a refused link offers Send me a new link" --ac "/auth/* pages are served with Referrer-Policy no-referrer, and the browser Sentry config (loaded by webpack builds with NEXT_PUBLIC_SENTRY_DSN) replaces token= values" --ac "A 423 account_locked at sign-in shows the locked panel with Send me a new link; the Settings and onboarding forms show a locked sentence" --ac "A 423 account_locked on a signed-in WebUI request ends the session once, with no refresh and no retry, and the sign-in page shows the locked notice" --ac "Active sessions offers Lock account where available, with a confirmation that states what happens and where the link goes, says why not otherwise, and confirms a lock whose answer was lost" --ac "Active sessions lists suspended API keys with Restore and shows the after-unlock notice once" --ac "/auth/reset-password sets a new password from the mailed link and the sign-in page has Forgot password" --ac "The Server Admin users table shows Locked and an Unlock action on the step-up dialog" --ac "ADR 104, the design, the API guide, the WebUI user guide and CHANGELOG describe the WebUI; the Docs/Published mirror is refreshed" --ac "A live walk-through on a local multi-user server with SMTP passes every step; screenshots are in the PR"`. Commit `chore(backlog): TASK-15698 account lock WebUI`.

### Task 1: A locked account ends this browser's session and says why (client state)

**Files:**
- Modify: `apps/packages/ui/src/services/tldw/session-identity.ts` (append the locked notice; move `errorCode` here)
- Modify: `apps/packages/ui/src/services/auth-sessions.ts:43-53` (`errorCode` becomes a re-export)
- Modify: `apps/packages/ui/src/services/auth-errors.ts:3-7` (kind), `:36-57` (`classifyAuthError`), `:81-127` (mapper)
- Modify: `apps/packages/ui/src/services/tldw/request-core.ts:112-133` (`TldwRequestRuntime`), `:1045-1053` (the refresh-failure result), `:1209` (the `if (!resp.ok)` branch of `performTldwRequest`, after the body is read)
- Modify: `apps/packages/ui/src/services/background-proxy.ts:699-705` (`refreshAuthDirect` catch), `:724-775` (`createDirectRuntime`)
- Modify: `apps/packages/ui/src/services/tldw/TldwAuth.ts:252` (`publishLogin`)
- Modify: `apps/packages/ui/src/assets/locale/en/settings.json` (`tldw.login.accountLocked` near `:2827`, `onboarding.errors.accountLocked` near `:2702`)
- Test: `services/tldw/__tests__/session-identity.test.ts`, `services/__tests__/auth-errors.test.ts`, create `services/tldw/__tests__/request-core.account-locked.test.ts`, `services/__tests__/background-proxy.web-refresh.test.ts`, `services/tldw/__tests__/TldwAuth.session-identity.test.ts`, `services/__tests__/auth-sessions.test.ts` (unchanged; must still pass through the re-export)

**Interfaces:**
- Produces (in `session-identity.ts`, a leaf module, so `auth-errors.ts`, `auth-sessions.ts`, `request-core.ts` and `background-proxy.ts` can import it without a cycle):
  - `errorCode(error: unknown): string | undefined`, moved unchanged from `auth-sessions.ts:43-53`; `auth-sessions.ts` keeps `export { errorCode } from "@/services/tldw/session-identity"`, so `sign-in-alert.ts:1` needs no change.
  - `ACCOUNT_LOCKED_CODE = "account_locked"`; `type AccountLockedNotice = "locked" | "mail-failed"`
  - `isAccountLockedError(error: unknown): boolean`: `status === 423 && errorCode(error) === ACCOUNT_LOCKED_CODE`.
  - `noteAccountLocked(notice: AccountLockedNotice = "locked"): void`: writes `localStorage["tldw:account-locked"]`; the value is the notice string itself (`"locked"` or `"mail-failed"`, no JSON); `"mail-failed"` always writes, `"locked"` writes only when the key is empty; storage errors are swallowed.
  - `accountLockedNotice(): AccountLockedNotice | null`; `clearAccountLockedNotice(): void`.
  - `ACCOUNT_LOCKED_MESSAGE = 'This account is locked, and every session was signed out. To unlock it, open the link in the "Your account was locked" email. If the link has expired or did not arrive, send a new one.'`
  - `ACCOUNT_LOCKED_MAIL_FAILED_MESSAGE = "This account is locked, but the unlock email could not be sent. Send a new link to the account's email address."`
- Produces: `TldwRequestRuntime.onAccountLocked?: () => Promise<void>`.

**Decisions:**
- The request-core branch: inside `if (!resp.ok) {` after `data` is read, before the error message is built: when `resp.status === 423 && !shouldSkipAuth && !hostedMode && cfg?.authMode === "multi-user" && data?.detail?.code === ACCOUNT_LOCKED_CODE && runtime.onAccountLocked`, `await runtime.onAccountLocked().catch(() => undefined)` (a failure of the hook is dropped because the request still returns its 423 result, and the shell's next check gets a 423 of its own, which calls the hook again and signs the browser out), then fall through to today's `{ ok: false, status: 423, ... }` result. It must not: refresh (the refresh branch at `:1025-1032` stays 401-only and runs earlier), retry, or navigate (navigation stays with the shell, which pushes `/login` once per generation on `tldw:config-updated`). Sign-in requests send `noAuth` and are skipped. A comment at the branch says that it assumes a 423 `account_locked` names the caller: `POST /api/v1/admin/impersonate/{user_id}/token` answers it about another user (`admin_impersonation.py:100`), and no shared-UI code calls that route today; a future caller must send `noAuth` or handle it.
- The direct runtime's hook: `if (!originalConfig || await hasInvalidatedRefreshSession(storage, originalConfig)) return; if (await invalidateRefreshSessionIfCurrent(storage, originalConfig, assertCurrent)) noteAccountLocked()`. `invalidateRefreshSessionIfCurrent` is what a dead refresh token already uses (`:701`): it writes an immutable marker and dispatches `tldw:config-updated` with `refreshSessionInvalidated: true` and no `authorityChanged` (`single-user-credential.ts:253-259`), so `watchChatAccountChanges` does not abort the request and config resolution then drops the tokens (`:591-594`). Two 423s that land together can each write the same marker and dispatch the event; the write is idempotent and the shell's refresh is generation-guarded, so the result is one sign-out and one navigation. No single-flight map. A request started after the sign-out has no token and request-core answers it with 401 "Not authenticated" before any fetch (`request-core.ts:637-645`).
- `refreshAuthDirect` catch: a sibling of the `status === 401` branch for `isAccountLockedError(error)` with the same invalidation and `noteAccountLocked()` (a 401 followed by a refresh that answers 423). `TldwAuth.performTokenRefresh` needs no change: its bgRequest is not `noAuth`, so the request-core branch covers it.
- The refresh-failure result (`request-core.ts:1045-1053`) gains `data: (refreshError as { details?: unknown } | null)?.details`. Today it carries no body, so a request whose access token had expired and whose refresh answered 423 rejects without `details`, `isAccountLockedError` is false for it, and the lock control (Task 5) would say "Try again" while the refresh catch has already signed the browser out. `createTokenRefreshError` already puts the sanitized body in `details` (`auth-refresh-error.ts:17`).
- `publishLogin` clears the locked notice next to `clearSessionReplacedNotice()`; `logout()` does not (the lock flow writes the notice after its own `logout()`).
- Mapper: `classifyAuthError` returns kind `"accountLocked"` first when `isAccountLockedError(error)`. Settings text: `This account is locked. Open the link in the "Your account was locked" email, or choose Magic link and send a new one.` Onboarding text: `This account is locked. Open the link in the "Your account was locked" email, or send yourself a new magic link.`

- [ ] **Step 1: Write the failing tests.**

```ts
// session-identity.test.ts
afterEach(() => vi.restoreAllMocks())
it("remembers a lock, lets mail-failed win, and clears", () => {
  noteAccountLocked()
  expect(accountLockedNotice()).toBe("locked")
  noteAccountLocked("mail-failed")
  noteAccountLocked()
  expect(accountLockedNotice()).toBe("mail-failed")
  clearAccountLockedNotice()
  expect(accountLockedNotice()).toBeNull()
})
it("survives storage that throws", () => {
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked") })
  expect(() => noteAccountLocked()).not.toThrow()
})
it.each([
  [{ status: 423, details: { detail: { code: "account_locked" } } }, true],
  [{ status: 423, detail: { code: "account_locked" } }, true],
  [{ status: 423, errorCode: "account_locked" }, true],
  [{ status: 401, details: { detail: { code: "account_locked" } } }, false],
  [{ status: 423, details: { detail: { code: "lock_unavailable" } } }, false],
  [new Error("Locked"), false]
])("isAccountLockedError(%j) is %s", (error, expected) => expect(isAccountLockedError(error)).toBe(expected))

// auth-errors.test.ts
const t = ((_k: string, fallback: string) => fallback) as never
const locked = { status: 423, details: { detail: { code: "account_locked", message: "m" } } }
it("maps a 423 account_locked to the locked sentence on both surfaces", () => {
  expect(mapMultiUserLoginErrorMessage(t, locked, "settings")).toBe(
    'This account is locked. Open the link in the "Your account was locked" email, or choose Magic link and send a new one.')
  expect(mapMultiUserLoginErrorMessage(t, locked, "onboarding")).toBe(
    'This account is locked. Open the link in the "Your account was locked" email, or send yourself a new magic link.')
})
// guard: passes before Task 1; kept because it pins the code, not the status, as what selects the locked sentence
it("keeps a 423 without the code generic", () => {
  expect(mapMultiUserLoginErrorMessage(t, { status: 423, message: "Locked" }, "settings"))
    .toBe("Login failed. See Health & diagnostics for server details. (Locked)")
})

// request-core.account-locked.test.ts (setup as request-core.refresh-timeout.test.ts: tldwRequest + jsonResponse)
const signedIn = { serverUrl: "http://127.0.0.1:8000", authMode: "multi-user", accessToken: "a", refreshToken: "r" }
const lockedBody = { detail: { code: "account_locked", message: "m" } }
it("tells the runtime once and does not refresh or retry a 423 account_locked", async () => {
  const onAccountLocked = vi.fn(async () => {}), refreshAuth = vi.fn(async () => {})
  const fetchFn = vi.fn(async () => jsonResponse(lockedBody, 423))
  const res = await tldwRequest({ path: "/api/v1/notes/", method: "GET" },
    { getConfig: async () => signedIn, fetchFn, refreshAuth, onAccountLocked })
  expect(res).toMatchObject({ ok: false, status: 423 })
  expect(onAccountLocked).toHaveBeenCalledTimes(1)
  expect(refreshAuth).not.toHaveBeenCalled()
  expect(fetchFn).toHaveBeenCalledTimes(1)
})
// guards: pass before Task 1 (nothing calls onAccountLocked yet); kept because they pin the trigger to the code
// (not the status), and keep noAuth sign-in requests and single-user connections out of it
it.each([
  ["another 423 code", 423, { detail: { code: "lock_unavailable" } }, signedIn, {}],
  ["a 401", 401, lockedBody, { ...signedIn, refreshToken: undefined }, {}],
  ["a noAuth sign-in request", 423, lockedBody, signedIn, { noAuth: true }],
  ["a single-user connection", 423, lockedBody, { serverUrl: signedIn.serverUrl, authMode: "single-user", apiKey: "k" }, {}]
])("does not tell the runtime for %s", async (_name, status, body, config, extra) => {
  const onAccountLocked = vi.fn(async () => {})
  await tldwRequest({ path: "/api/v1/notes/", method: "GET", ...extra },
    { getConfig: async () => config, fetchFn: vi.fn(async () => jsonResponse(body, status)), onAccountLocked })
  expect(onAccountLocked).not.toHaveBeenCalled()
})

// background-proxy.web-refresh.test.ts (models: "invalidates only the current session after an actual refresh401",
// :472-488, and "records session_replaced when the web refresh returns it", :490-506; two different paths,
// because identical GETs coalesce)
it("signs a locked session out without refreshing or retrying when two requests answer 423", async () => {
  // store a multi-user config; fetchMock answers every call 423 lockedBody
  await Promise.all(["/api/v1/notes/a", "/api/v1/notes/b"].map((path) =>
    expect(bgRequest({ path, method: "GET" })).rejects.toMatchObject({ status: 423 })))
  expect(await resolveDirectBrowserConfig(createSafeStorage({ area: "local" }))).not.toHaveProperty("accessToken")
  expect(accountLockedNotice()).toBe("locked")
  expect(fetchMock.mock.calls.map(([u]) => String(u)).filter((u) => u.includes("/auth/refresh"))).toEqual([])
  expect(fetchMock).toHaveBeenCalledTimes(2)
})
it("sends nothing for a request after the sign-out", async () => {
  // one request to "/api/v1/notes/a" answers 423 as above and is awaited; then:
  const events: Event[] = []
  window.addEventListener("tldw:config-updated", (event) => events.push(event))
  await expect(bgRequest({ path: "/api/v1/notes/c", method: "GET" })).rejects.toMatchObject({ status: 401 })
  expect(fetchMock).toHaveBeenCalledTimes(1)
  expect(events).toEqual([])
})
it("records account_locked when the web refresh answers 423", async () => {
  // the request answers 401, /api/v1/auth/refresh answers 423 lockedBody
  await expect(bgRequest({ path: "/api/v1/notes/a", method: "GET" })).rejects.toMatchObject({
    status: 423, details: { detail: { code: "account_locked" } } })
  expect(accountLockedNotice()).toBe("locked")
  expect(await resolveDirectBrowserConfig(createSafeStorage({ area: "local" }))).not.toHaveProperty("accessToken")
})

// TldwAuth.session-identity.test.ts (model: its session-replaced clearing test)
it("a successful magic-link sign-in clears the account-locked notice", async () => {
  noteAccountLocked("mail-failed")
  await auth.verifyMagicLink("synthetic-token")
  expect(accountLockedNotice()).toBeNull()
})
```

- [ ] **Step 2: Run, expect FAIL.** `ui_test src/services/tldw/__tests__/session-identity.test.ts src/services/__tests__/auth-errors.test.ts src/services/tldw/__tests__/request-core.account-locked.test.ts src/services/__tests__/background-proxy.web-refresh.test.ts src/services/tldw/__tests__/TldwAuth.session-identity.test.ts`. Expected: `session-identity.test.ts` and `TldwAuth.session-identity.test.ts` fail on the missing new names (an import or "is not a function" error); `auth-errors.test.ts` and `request-core.account-locked.test.ts` import no new name and fail on assertions (the locked sentence; `onAccountLocked` not called); the web-refresh tests fail because the tokens stay; the guards (`keeps a 423 without the code generic` and the four `does not tell the runtime` cases) pass.
- [ ] **Step 3: Implement** the signatures, branch, comment, hook, catch branch, refresh-failure `data`, clear call and locale keys above.
- [ ] **Step 4: Run, expect PASS**, plus the neighbours: `ui_test src/services/tldw/__tests__ src/services/__tests__/background-proxy.web-refresh.test.ts src/services/__tests__/background-proxy.test.ts src/services/__tests__/auth-errors.test.ts src/services/__tests__/auth-sessions.test.ts src/services/__tests__/sign-in-alert.test.ts src/entries/__tests__/background.auth-target.test.ts`.
- [ ] **Step 5: Commit** `feat(ui): a locked account ends this browser's session and says why (TASK-15698)`.

### Task 2: The sign-in page explains a locked account and sends a new link

**Files:**
- Create: `apps/tldw-frontend/components/auth/EmailLinkForm.tsx`
- Modify: `apps/tldw-frontend/routes/login.tsx:34-135` (`SelfHostLogin`)
- Modify: `apps/packages/ui/src/services/auth-errors.ts` (two exports)
- Modify: `apps/packages/ui/src/services/tldw/TldwAuth.ts:188-205` (`requestMagicLink`)
- Test: `apps/tldw-frontend/__tests__/pages/login-page.test.tsx` (its `@/services/auth-errors` mock at `:23-25` becomes a partial mock); create `apps/packages/ui/src/services/tldw/__tests__/TldwAuth.email-links.test.ts` (setup copied from `TldwAuth.target.test.ts:4-70`: the hoisted mocks and the `beforeEach` that seeds `getConfig`; without it `requestMagicLink` throws "tldw server not configured", `TldwAuth.ts:193-194`)

**Interfaces:**
- Consumes: Task 1's `isAccountLockedError`, `accountLockedNotice`, `ACCOUNT_LOCKED_MESSAGE`, `ACCOUNT_LOCKED_MAIL_FAILED_MESSAGE`.
- Produces (in `auth-errors.ts`): `isServerUnreachableError(error: unknown): boolean` (`classifyAuthError(error).kind === "serverUnreachable"`); `serverDetail(error: unknown): string` (the server's `detail` when it is a string, read from `error.details.detail`, else `""`; bgRequest messages end with ` (METHOD /path)`, `background-proxy.ts:1004`, so pages match this, never the message). Tasks 3 and 4 use both.
- Produces: `export const EMAIL_LINK_TIMEOUT_MS = 60_000` in `TldwAuth.ts`; `requestMagicLink(email: string, expected?: AuthConnectionAttempt): Promise<string>`, which now passes `timeoutMs: EMAIL_LINK_TIMEOUT_MS` and returns the server's `message` (`""` when absent). Its callers (`tldw.tsx:855`, `OnboardingConnectForm.tsx:577`) ignore the value and need no change.
- Produces: `export function EmailLinkForm(props: { emailLabel: string; submitLabel: string; send: (email: string) => Promise<string>; initialEmail?: string }): JSX.Element`. Tasks 3 and 4 use it.

**Decisions:**
- `EmailLinkForm`: one `type="email"` input and one button; a ref guard allows one request at a time. Refusals use fixed copy only, never the raw server text:
  - empty input: "Enter the email address of the account." (`aria-invalid` on the input, `aria-describedby` to the line), no call;
  - success: a `role="status"` line with the returned text, or "If the account exists, a link has been sent." when it is empty;
  - 422 (pydantic `EmailStr`, `auth_schemas.py:185-187`, `EP:1263-1266`, refuses what the browser accepts, such as `a@b`): "Enter a valid email address.";
  - 400 whose `serverDetail` contains "only available in multi-user mode": "This server does not use emailed links. Sign in with your API key in Settings.";
  - other 400: "Could not send the link. Check the address and try again.";
  - a message containing "server not configured" (thrown before any request, `TldwAuth.ts:193-194`), checked before the next line because `classifyAuthError` counts it as unreachable (`auth-errors.ts:52-54`): "This browser is not connected to a tldw server yet. Connect it in Settings, then try again.";
  - `isServerUnreachableError`: "Could not reach the server. Check your connection and try again.";
  - anything else: "Could not send the link. Try again in a minute."
  Errors render with `role="alert"`. Tailwind classes as `routes/login.tsx` uses.
- Sign-in page: a 423 `account_locked` (`isAccountLockedError(err)`) sets `locked = "locked"` instead of an error line. `locked` starts from `accountLockedNotice()` (a read, like `hasSessionReplacedNotice`). When set, a `role="alert"` panel shows `ACCOUNT_LOCKED_MESSAGE` (or the mail-failed text) and `<EmailLinkForm emailLabel="Email address of the account" submitLabel="Send me a new link" send={...} initialEmail={...} />`, where `send` dynamically imports `tldwAuth` and calls `requestMagicLink(email)`, and `initialEmail` is the typed username when it matches `/^[^\s@]+@[^\s@]+$/` (sign-in accepts an address as username, `fetch_user_by_login_identifier`, `EP:1712`), otherwise empty. The locked panel replaces the session-replaced line when both apply. Password sign-in answers 423 only after the password was verified (`EP:1851-1865`), so the panel never tells a stranger that an account is locked.

- [ ] **Step 1: Write the failing tests.**

```ts
// login-page.test.tsx: authMock gains requestMagicLink; routerMock gains query: {};
// vi.mock("@/services/auth-errors", async (orig) => ({ ...(await orig()),
//   mapMultiUserLoginErrorMessage: () => "Login failed. Check your credentials." }))
const lockedError = () => Object.assign(new Error("Locked (POST /api/v1/auth/login)"),
  { status: 423, details: { detail: { code: "account_locked", message: "m" } } })
it("shows the locked panel with the typed email and sends a new link", async () => {
  authMock.login.mockRejectedValue(lockedError())
  authMock.requestMagicLink.mockResolvedValue("If the account exists, a sign-in link has been sent")
  // sign in as "alice@example.com"
  expect(await screen.findByRole("alert")).toHaveTextContent("This account is locked")
  expect(screen.getByLabelText("Email address of the account")).toHaveValue("alice@example.com")
  fireEvent.click(screen.getByRole("button", { name: "Send me a new link" }))
  expect(await screen.findByText("If the account exists, a sign-in link has been sent")).toBeInTheDocument()
  expect(authMock.requestMagicLink).toHaveBeenCalledWith("alice@example.com")
})
it("asks for the address when the typed username is not an email", async () => {
  // username "alice" -> the field is empty; clicking Send shows "Enter the email address of the account."
  expect(screen.getByLabelText("Email address of the account")).toHaveAttribute("aria-invalid", "true")
  expect(authMock.requestMagicLink).not.toHaveBeenCalled()
})
it("shows the stored locked notice before any sign-in", async () => {
  localStorage.setItem("tldw:account-locked", "locked")
  expect(await screen.findByRole("alert")).toHaveTextContent("To unlock it, open the link")
})
it("says when the unlock email could not be sent", async () => {
  localStorage.setItem("tldw:account-locked", "mail-failed")
  expect(await screen.findByRole("alert")).toHaveTextContent("the unlock email could not be sent")
})
it("sends one request when Send me a new link is clicked twice", async () => {
  // requestMagicLink returns a pending promise; two clicks -> toHaveBeenCalledTimes(1)
})
it("says the server is unreachable when the new-link request fails to connect", async () => {
  authMock.requestMagicLink.mockRejectedValue(new Error("Failed to fetch"))
  expect(await screen.findByText("Could not reach the server. Check your connection and try again.")).toBeInTheDocument()
})
it("asks for a valid address when the server answers 422", async () => {
  authMock.requestMagicLink.mockRejectedValue(Object.assign(new Error("Unprocessable (POST /x)"), { status: 422 }))
  expect(await screen.findByText("Enter a valid email address.")).toBeInTheDocument()
})

// TldwAuth.email-links.test.ts
it("requestMagicLink returns the server's message and waits up to 60 s for the mail", async () => {
  mocks.bgRequest.mockResolvedValue({ message: "If the account exists, a sign-in link has been sent", details: null })
  await expect(new TldwAuthService().requestMagicLink("alice@example.com")).resolves.toBe(
    "If the account exists, a sign-in link has been sent")
  expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({
    path: "/api/v1/auth/magic-link/request", method: "POST", body: { email: "alice@example.com" },
    noAuth: true, timeoutMs: 60_000 }))
})
```

- [ ] **Step 2: Run, expect FAIL.** `web_test __tests__/pages/login-page.test.tsx`, then `ui_test src/services/tldw/__tests__/TldwAuth.email-links.test.ts`.
- [ ] **Step 3: Implement** the two `auth-errors.ts` exports, `EmailLinkForm`, the login changes and the `requestMagicLink` return value and timeout.
- [ ] **Step 4: Run, expect PASS:** the Step 2 files plus `ui_test src/services/__tests__/auth-errors.test.ts src/services/tldw/__tests__/TldwAuth.target.test.ts src/components/Option/Settings/__tests__/tldw.auth-target.test.tsx src/components/Option/Onboarding/__tests__`.
- [ ] **Step 5: Commit** `feat(web): the sign-in page explains a locked account and sends a new link (TASK-15698)`.

### Task 3: `/auth/magic-link` names the account and redeems on a click; the token stays out of Referer and Sentry

**Files:**
- Create: `apps/tldw-frontend/routes/auth-magic-link.tsx`, `apps/tldw-frontend/routes/use-link-token.ts`, `apps/tldw-frontend/lib/sentry-scrub.ts`
- Modify: `apps/tldw-frontend/pages/auth/magic-link.tsx` (becomes `export { default } from "@web/routes/auth-magic-link"`, as `pages/login.tsx` does)
- Modify: `apps/tldw-frontend/pages/_app.tsx:276` (`isPublicAuthRoute`)
- Modify: `apps/tldw-frontend/next.config.mjs:103-138` (`headers()`: a second rule after the global one)
- Modify: `apps/tldw-frontend/sentry.client.config.ts` (its `Sentry.init` gains the scrub hooks; the server and edge configs are not touched, no build loads them)
- Modify: `apps/packages/ui/src/utils/media-navigation-scope.ts:65-82` (`export` on `decodeJwtPayload`; its `atob` result, Latin-1, is decoded as UTF-8 at `:75`)
- Modify: `apps/packages/ui/src/services/tldw/session-identity.ts` (the unlock landing)
- Modify: `apps/packages/ui/src/routes/route-metadata.ts:1588-1596` (`/auth/magic-link`: `requiresH1: true`, drop `h1ExceptionReason`)
- Modify: `tldw_Server_API/app/core/AuthNZ/email_service.py:257` (html) and `:280` (text) of `EMAIL_TEMPLATES["account_locked"]`
- Test: create `apps/tldw-frontend/__tests__/pages/auth-magic-link.test.tsx`, `__tests__/hooks/use-link-token.test.tsx`, `__tests__/next-config-auth-referrer.test.ts` (loader as `__tests__/next-config-quickstart-health.test.ts:6-13`), `__tests__/sentry-scrub.test.ts`; extend `__tests__/app/app-layout.test.tsx` (model: `skips OptionLayout for /login but keeps ServerReadinessGate mounted`, `:853`), `apps/packages/ui/src/services/tldw/__tests__/session-identity.test.ts`, `tldw_Server_API/tests/AuthNZ/unit/test_email_service.py` (`TestEmailTemplates`, `:40`); modify `__tests__/navigation/hosted-placeholder-pages.test.tsx`, `e2e/workflows/hosted-placeholder-routes.spec.ts`; run `__tests__/smoke/route-heading-governance.metadata.test.ts`

**Interfaces:**
- Consumes: `tldwAuth.verifyMagicLink(token)`; Task 2's `EmailLinkForm`, `requestMagicLink`, `serverDetail`, `isServerUnreachableError`; Task 1's `isAccountLockedError`.
- Produces (in `session-identity.ts`): `UNLOCK_LANDING_KEY = "tldw:unlock-landing"`; `UNLOCK_LANDING_MAX_AGE_MS = 5 * 60_000`; `type UnlockLanding = "unlocked" | "taken_back"`; `noteUnlockLanding(kind: UnlockLanding, now = Date.now()): void` (writes `sessionStorage[UNLOCK_LANDING_KEY] = JSON.stringify({ kind, at: now })`, that is `{"kind":"unlocked","at":<epoch ms>}` or `{"kind":"taken_back","at":<epoch ms>}`); `readUnlockLanding(now = Date.now()): UnlockLanding | null` (parses; accepts only those two kinds with a numeric `at` no older than `UNLOCK_LANDING_MAX_AGE_MS`; never throws; does not remove); `clearUnlockLanding(): void`. Every storage access is in `try/catch`. Task 6 reads it.
- Produces: `export function useLinkToken(path: string): { ready: boolean; token: string | null }` in `apps/tldw-frontend/routes/use-link-token.ts`, beside the two route files that use it. Until `router.isReady` it returns `{ ready: false, token: null }`. Once the router is ready it reads `router.query.token` once (a ref keeps it from being read again), keeps it in state when it is a non-empty string, and sets `ready: true` in the same update, so a page never sees `ready` without its token. When it read a token it calls `router.replace(path, undefined, { shallow: true })` once; without one, `token` is `null` and nothing is replaced. Task 4 uses it.
- Produces: `export const decodeJwtPayload` in `utils/media-navigation-scope.ts` (same contract; the payload bytes are decoded as UTF-8 with `new TextDecoder().decode(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)))`, so a non-ASCII address shows as written; ASCII payloads, which its other callers read, decode as before).
- Produces: `scrubTokens<T>(value: T): T` in `apps/tldw-frontend/lib/sentry-scrub.ts`: returns a copy in which every string, at any depth of plain objects and arrays, has each `token=` value replaced by `token=[redacted]` (pattern `/(\btoken=)[^&#"\\\s]*/g`, so a bare leading `token=` such as a `query_string` is caught too); other values are kept; a `WeakMap` from original to copy keeps circular data (console breadcrumbs can hold it) from looping or throwing; the input is never mutated.

**Decisions:**
- `_app.tsx`: `const PUBLIC_AUTH_ROUTES = new Set(["/login", "/auth/magic-link", "/auth/reset-password"])`; `const isPublicAuthRoute = PUBLIC_AUTH_ROUTES.has(routePath)`. That gives these pages what `/login` has: no redirect, no layout, no first-run gate, no Buddy host, readiness gate kept mounted, as for `/login`.
- `next.config.mjs`, after the `'/:path*'` rule: `{ source: '/auth/:path*', headers: [{ key: 'Referrer-Policy', value: 'no-referrer' }] }`. Next lets the last matching rule win for the same key.
- Sentry: `sentry.client.config.ts` passes `beforeSend: scrubTokens, beforeSendTransaction: scrubTokens, beforeBreadcrumb: scrubTokens` to `Sentry.init` (`@sentry/nextjs` `^9.27.0`, `package.json:85`). It is the only Sentry config any build loads, and only webpack builds with `NEXT_PUBLIC_SENTRY_DSN` set load it ("Decisions the owner should see").
- The route file's default export renders `<HostedOnlyRoutePlaceholder>` with today's title, description and `plannedPath` when `isHostedTldwDeployment()` is true, otherwise `<MagicLinkLanding />` (an inner component in the same file, so hooks are never conditional). `<Head><title>Sign in with a link | tldw</title></Head>` only in the self-hosted branch.
- `MagicLinkLanding`, on load: `const { ready, token } = useLinkToken("/auth/magic-link")` (which removes the token from the address bar), and decode the token with `decodeJwtPayload`. Read the local config (dynamic import of `TldwApiClient`) only for the browser-session line.
- Above the button, exactly one line (`email` is the decoded `email` claim when it is a non-empty string). When `email` is missing, the neutral line, whatever the other claims say; otherwise, by `purpose`:
  - take-back (`purpose === "account_unlock"` and `restore_email === true`): "This link makes {email} the account's email address again, replaces the password with one nobody knows, unlocks the account and signs you in. If this is not your address, close this page."
  - unlock (`purpose === "account_unlock"`): "This link unlocks the account with the address {email} and signs you in. If this is not your address, close this page."
  - no `purpose` claim: "This link signs in to {email}. If this is not your address, close this page."
  - any other `purpose` (an administrator's step-up link carries `purpose: "admin_reauth"`, `jwt_service.py:395`, and the server refuses it with 400, `EP:3205-3209`): the neutral line.
  - The neutral line: "This link does not say which account it is for. Continue only if you asked for it."
- The browser-session line, when the local config holds a multi-user access token: compare its decoded `sub` with the link's `user_id` claim (as a string). Equal: "This browser is already signed in to this account." Otherwise: "This browser is signed in to {the access token's `username`, else "another account"}. Continuing signs it in to the account of this link instead."
- h1 "Sign in with your emailed link"; button "Sign in" ("Signing in..." while pending), one request at a time. On success: for an unlock link (`purpose === "account_unlock"`), `noteUnlockLanding(restore_email === true ? "taken_back" : "unlocked")` and `router.replace("/settings/sessions")`; otherwise `router.replace("/")`.
- No token (`ready` and `token` is `null`): "This page needs the link from your email. Open the link in the email again; if it has expired, send yourself a new one." and the form, no button.
- Refusals by status and `serverDetail(error)`, each `role="alert"`, followed by the form (label "Your email address", button "Send me a new link") unless it says otherwise:
  - 400 whose detail contains "expired": "This link has expired. Send yourself a new one."
  - 400 "Magic link sign-in is only available in multi-user mode": "This server does not use emailed sign-in links. Sign in with your API key in Settings." with a link to `/settings/tldw`, no form.
  - Any other 400: "This link cannot be used. It may have been used already, or it was sent to an address this account no longer has. Send yourself a new one."
  - 423 `account_locked`: "This link cannot unlock the account. Use the newest \"Your account was locked\" email, or send yourself a new link." (a plain link made before the lock, `EP:3243-3244`; a take-back link to the current address whose window closed, or whose window closed between the check and the redemption, `account_lock.py:396-400`, the link already spent by `consume_magic_link` at `EP:3259-3263`; or a take-back that gave up, `:345-349`. A take-back link to an address the account no longer has is refused with 400 before it is spent, `magic_link_email_allowed`, `:360-368`, at `EP:3241-3242`).
  - 401: "This account cannot sign in. Ask an administrator." no form. 403: "This link cannot be used to sign in on this server. Ask an administrator." no form.
  - 503: "Sign-in by link is unavailable right now. Try again in a minute; if this link no longer works, send yourself a new one." The button stays.
  - Other 5xx: "The server could not finish signing you in. Try again, or send yourself a new link." The button stays.
  - "tldw server not configured" (thrown before any request, `TldwAuth.ts:211-213`), checked before the network line because `classifyAuthError` counts it as unreachable (`auth-errors.ts:52-54`): "This browser is not connected to a tldw server yet. Connect it in Settings, then open the link again." with a link to `/settings/tldw`.
  - Network-like (`isServerUnreachableError`): "Could not reach the server. Check your connection and try again." with a link to `/settings/tldw`; the button stays.
- Mail template lines, exact: html `<p>If the button does not work, copy the token below into the "Magic link token" field in Settings (WebUI or extension):</p>`; text `Or copy this token into the "Magic link token" field in Settings (WebUI or extension):`. The `magic_link` template's "paste it in the extension" line stays.

- [ ] **Step 1: Write the failing tests.**

```ts
// auth-magic-link.test.tsx: mock next/router (isReady, query, replace, push), @/services/tldw/TldwAuth
// (verifyMagicLink, requestMagicLink), @/services/tldw/TldwApiClient (getConfig), @/services/tldw/deployment-mode
const b64 = (o: object) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(o))))
  .replace(/=+$/, "").replace(/\+/g, "-").replace(/\//g, "_")
const link = (claims: object) => `h.${b64(claims)}.s`
it("does not redeem on load and removes the token from the address bar", async () => {
  routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
  render(<MagicLinkPage />)
  expect(await screen.findByRole("button", { name: "Sign in" })).toBeEnabled()
  expect(authMock.verifyMagicLink).not.toHaveBeenCalled()
  expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
})
it("shows the address the link signs in to before the button", async () => {
  routerMock.query = { token: link({ email: "alice@example.com" }) }
  expect(await screen.findByText(
    "This link signs in to alice@example.com. If this is not your address, close this page.")).toBeInTheDocument()
})
it.each([
  [{ email: "a@example.com", purpose: "account_unlock", restore_email: false }, "This link unlocks the account with the address a@example.com"],
  [{ email: "a@example.com", purpose: "account_unlock", restore_email: true }, "This link makes a@example.com the account's email address again"]
])("says what an unlock or take-back link will do (%j)", async (claims, text) => { /* findByText(new RegExp(text)) */ })
it("shows no address when the link has none it can read", async () => {
  routerMock.query = { token: "not-a-jwt" }
  expect(await screen.findByText(
    "This link does not say which account it is for. Continue only if you asked for it.")).toBeInTheDocument()
  expect(screen.queryByText(/@/)).toBeNull()
})
it("shows the neutral line for an unlock link without an address, whatever its other claims say", async () => {
  routerMock.query = { token: link({ purpose: "account_unlock", restore_email: true, user_id: 7 }) }
  expect(await screen.findByText(
    "This link does not say which account it is for. Continue only if you asked for it.")).toBeInTheDocument()
  expect(screen.queryByText(/This link makes/)).toBeNull()
})
it("shows the neutral line for an administrator's step-up link", async () => {
  routerMock.query = { token: link({ email: "admin@example.com", purpose: "admin_reauth" }) }
  expect(await screen.findByText(/This link does not say which account it is for/)).toBeInTheDocument()
  expect(screen.queryByText(/admin@example.com/)).toBeNull()
})
it("shows a non-ASCII address as written", async () => {
  routerMock.query = { token: link({ email: "jöran@exämple.com" }) }
  expect(await screen.findByText(/This link signs in to jöran@exämple.com\./)).toBeInTheDocument()
})
it("says the browser is not connected before calling it a network error", async () => {
  authMock.verifyMagicLink.mockRejectedValue(new Error("tldw server not configured"))
  // click
  expect(await screen.findByText(/This browser is not connected to a tldw server yet/)).toBeInTheDocument()
  expect(screen.queryByText(/Could not reach the server/)).toBeNull()
})
it("says when this browser is signed in to another account", async () => {
  routerMock.query = { token: link({ email: "alice@example.com", user_id: 7 }) }
  clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "multi-user",
    accessToken: link({ sub: "9", username: "mallory" }) })
  expect(await screen.findByText(
    "This browser is signed in to mallory. Continuing signs it in to the account of this link instead.")).toBeInTheDocument()
})
it("redeems once on a double click and goes home after an ordinary sign-in", async () => {
  authMock.verifyMagicLink.mockResolvedValue({ access_token: "a", token_type: "bearer" })
  // two clicks
  expect(authMock.verifyMagicLink).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/"))
  expect(sessionStorage.getItem("tldw:unlock-landing")).toBeNull()
})
it.each([
  [{ purpose: "account_unlock", restore_email: false }, "unlocked"],
  [{ purpose: "account_unlock", restore_email: true }, "taken_back"]
])("records the landing and opens Active sessions after an unlock link %j", async (claims, kind) => {
  // token link({ email: "a@example.com", ...claims }); click
  await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/settings/sessions"))
  expect(JSON.parse(sessionStorage.getItem("tldw:unlock-landing")!)).toEqual({ kind, at: expect.any(Number) })
})
it("redeems from a fresh browser whose seeded config says single-user", async () => {
  clientMock.getConfig.mockResolvedValue({ serverUrl: "http://127.0.0.1:8000", authMode: "single-user" })
  // click -> verifyMagicLink called with the token
})
it("explains an expired link and sends a new one", async () => {
  authMock.verifyMagicLink.mockRejectedValue(Object.assign(new Error("Magic link token has expired (POST /x)"),
    { status: 400, details: { detail: "Magic link token has expired" } }))
  // click -> role=alert "This link has expired. Send yourself a new one."; fill "Your email address"; "Send me a new link"
  expect(authMock.requestMagicLink).toHaveBeenCalledWith("alice@example.com")
})
it("keeps the Sign in button after a network error or a 503", async () => { /* both cases: button still enabled */ })
it("explains a 423 without assuming which link it was", async () => { /* -> "This link cannot unlock the account." */ })
it("says the server does not use emailed links in single-user mode", async () => { /* 400 detail -> text, link /settings/tldw, no form */ })
it("asks for the link again when the page has no token", async () => {
  routerMock.query = {}
  expect(await screen.findByText(/Open the link in the email again/)).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Sign in" })).toBeNull()
})

// use-link-token.test.tsx: renderHook; next/router mocked as in auth-magic-link.test.tsx
it("returns the token once the router is ready and removes it from the address bar once", async () => {
  routerMock.isReady = false
  routerMock.query = { token: "t1" }
  const { result, rerender } = renderHook(() => useLinkToken("/auth/magic-link"))
  expect(result.current).toEqual({ ready: false, token: null })
  routerMock.isReady = true
  rerender()
  await waitFor(() => expect(result.current).toEqual({ ready: true, token: "t1" }))
  routerMock.query = {}  // what the replace leaves behind
  rerender()
  expect(result.current).toEqual({ ready: true, token: "t1" })
  expect(routerMock.replace).toHaveBeenCalledTimes(1)
  expect(routerMock.replace).toHaveBeenCalledWith("/auth/magic-link", undefined, { shallow: true })
})
it("returns no token and leaves the address bar alone when the link has none", async () => {
  routerMock.isReady = true
  routerMock.query = {}
  const { result } = renderHook(() => useLinkToken("/auth/reset-password"))
  await waitFor(() => expect(result.current).toEqual({ ready: true, token: null }))
  expect(routerMock.replace).not.toHaveBeenCalled()
})

// session-identity.test.ts
it("hands the unlock landing over once and ignores anything else", () => {
  noteUnlockLanding("taken_back", 1_000)
  expect(sessionStorage.getItem("tldw:unlock-landing")).toBe('{"kind":"taken_back","at":1000}')
  expect(readUnlockLanding(1_000 + 60_000)).toBe("taken_back")
  expect(readUnlockLanding(1_000 + 5 * 60_000 + 1)).toBeNull()  // a tab restored later
  clearUnlockLanding()
  expect(readUnlockLanding(1_000)).toBeNull()
  sessionStorage.setItem("tldw:unlock-landing", '{"kind":"admin","at":1000}')
  expect(readUnlockLanding(1_000)).toBeNull()
  sessionStorage.setItem("tldw:unlock-landing", '{"kind":"unlocked"}')
  expect(readUnlockLanding(1_000)).toBeNull()
})

// app-layout.test.tsx
it.each(["/auth/magic-link", "/auth/reset-password"])(
  "renders %s for a signed-out multi-user browser without sending it to /login", async (route) => {
  currentConfig = { serverUrl: "http://127.0.0.1:8000", authMode: "multi-user", accessToken: "" }
  renderApp(route)
  expect(await screen.findByTestId("page-content")).toBeInTheDocument()
  expect(screen.queryByTestId("option-layout")).toBeNull()
  expect(mockRouter.push).not.toHaveBeenCalledWith("/login")
})

// next-config-auth-referrer.test.ts (loadConfig(mode, internalOrigin) as in next-config-quickstart-health.test.ts:6-13)
it.each([["self_host", ""], ["quickstart", "http://app:8000"]])(
  "serves /auth pages with Referrer-Policy no-referrer after the global rule (%s)", async (mode, origin) => {
  const headers = await (await loadConfig(mode, origin)).headers()
  expect(headers[0].source).toBe("/:path*")
  expect(headers.at(-1)).toEqual({ source: "/auth/:path*", headers: [{ key: "Referrer-Policy", value: "no-referrer" }] })
})

// sentry-scrub.test.ts
it("replaces token values in every string of an event", () => {
  expect(scrubTokens({ request: { url: "https://app.example.com/auth/magic-link?token=abc.def-1", query_string: "token=q1" },
    breadcrumbs: [{ data: { to: "/auth/reset-password?token=xyz&x=1" }, level: 2 }] })).toEqual({
    request: { url: "https://app.example.com/auth/magic-link?token=[redacted]", query_string: "token=[redacted]" },
    breadcrumbs: [{ data: { to: "/auth/reset-password?token=[redacted]&x=1" }, level: 2 }] })
})
it("copes with circular data and leaves the input alone", () => {
  const data: Record<string, unknown> = { url: "/auth/magic-link?token=abc" }
  data.self = data
  const out = scrubTokens({ data }) as { data: Record<string, unknown> }
  expect(out.data.url).toBe("/auth/magic-link?token=[redacted]")
  expect(out.data.self).toBe(out.data)
  expect(data.url).toBe("/auth/magic-link?token=abc")
})
it("does not touch access_token or similar names", () => {
  expect(scrubTokens("access_token=keep")).toBe("access_token=keep")
})
it("the client config passes the scrub to Sentry", async () => {
  // vi.mock("@sentry/nextjs", () => ({ init: vi.fn() })); vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", "https://k@example.com/1");
  // import "../sentry.client.config"
  expect(init).toHaveBeenCalledWith(expect.objectContaining({
    beforeSend: scrubTokens, beforeSendTransaction: scrubTokens, beforeBreadcrumb: scrubTokens }))
})
```

```python
# tests/AuthNZ/unit/test_email_service.py, in TestEmailTemplates
def test_account_locked_template_names_the_settings_token_field(self):
    from jinja2 import Template
    data = {"app_name": "tldw", "user_label": "", "unlock_link": "https://app.example.com/auth/magic-link?token=t",
            "magic_token": "t", "expiry_minutes": 15, "locked_at": None, "device": "Chrome on macOS",
            "ip_address": None, "restores_address": False}
    text = Template(EMAIL_TEMPLATES["account_locked"]["text"]).render(**data)
    html = Template(EMAIL_TEMPLATES["account_locked"]["html"]).render(**data)
    assert 'Or copy this token into the "Magic link token" field in Settings (WebUI or extension):' in text
    assert 'into the "Magic link token" field in Settings (WebUI or extension):</p>' in html
    assert "where the page asks for it" not in text + html
```

  `hosted-placeholder-pages.test.tsx`: the self-host `it.each` runs over the list without `/auth/magic-link` (and, in Task 4, without `/auth/reset-password`); the hosted `it.each` keeps both. `hosted-placeholder-routes.spec.ts`: the `/auth/magic-link` entry is kept only when `hostedMode` is true; Task 4 does the same for `/auth/reset-password`. Task 9 Step 12 runs this spec against the walk-through's self-hosted app; its hosted branch is not run (Not verified).
- [ ] **Step 2: Run, expect FAIL.** `web_test __tests__/pages/auth-magic-link.test.tsx __tests__/hooks/use-link-token.test.tsx __tests__/app/app-layout.test.tsx __tests__/navigation/hosted-placeholder-pages.test.tsx __tests__/next-config-auth-referrer.test.ts __tests__/sentry-scrub.test.ts`; `ui_test src/services/tldw/__tests__/session-identity.test.ts`; `run_py t3 tldw_Server_API/tests/AuthNZ/unit/test_email_service.py` (the template test fails on its first assert).
- [ ] **Step 3: Implement** the `useLinkToken` hook, the route file, the page re-export, the public-route set, the header rule, the scrub and its use in `sentry.client.config.ts`, the decoder export and its UTF-8 decoding, the landing helpers, the route metadata and the two template lines.
- [ ] **Step 4: Run, expect PASS:** the Step 2 commands plus `web_test __tests__/pages/login-page.test.tsx __tests__/app __tests__/smoke/route-heading-governance.metadata.test.ts __tests__/next-config-quickstart-health.test.ts` and `run_py t3 tldw_Server_API/tests/AuthNZ/unit/test_email_service.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_unlock_sqlite.py tldw_Server_API/tests/AuthNZ_SQLite/test_account_lock_endpoint_sqlite.py`.
- [ ] **Step 5: Commit** `feat(web): /auth/magic-link names the account and redeems on a click; no token in Referer or Sentry; the lock mail names the Settings token field (TASK-15698)`.

### Task 4: Set a new password from the mailed link, and "Forgot password?" on the sign-in page

**Files:**
- Create: `apps/tldw-frontend/routes/auth-reset-password.tsx`
- Modify: `apps/tldw-frontend/pages/auth/reset-password.tsx` (re-export), `apps/tldw-frontend/routes/login.tsx` (Forgot password control, success line)
- Modify: `apps/packages/ui/src/services/tldw/TldwAuth.ts` (two methods), `apps/packages/ui/src/routes/route-metadata.ts:1597-1605` (`/auth/reset-password`: `requiresH1: true`, drop `h1ExceptionReason`)
- Test: create `apps/tldw-frontend/__tests__/pages/auth-reset-password.test.tsx`; extend `login-page.test.tsx`, `TldwAuth.email-links.test.ts`; modify `hosted-placeholder-pages.test.tsx`, `hosted-placeholder-routes.spec.ts` (its `/auth/reset-password` entry)

**Interfaces:**
- Consumes: Task 2's `EmailLinkForm`, `serverDetail`, `isServerUnreachableError`, `EMAIL_LINK_TIMEOUT_MS`; Task 1's `isAccountLockedError` (the 423 line); Task 3's `useLinkToken`, public route and `/auth/*` header rule (the last two already cover this path).
- Produces: `requestPasswordReset(email: string): Promise<string>` (`POST /api/v1/auth/forgot-password`, `{ email }`, `noAuth: true`, `timeoutMs: EMAIL_LINK_TIMEOUT_MS`, returns `message`); `resetPassword(token: string, newPassword: string): Promise<string>` (`POST /api/v1/auth/reset-password`, `{ token, new_password }`, `noAuth: true`, returns `message`). Both build the path with `this.authPath(...)` like their neighbours. Task 6 uses `requestPasswordReset`.

**Decisions:**
- The server, as read: `ResetPasswordRequest` (`EP:1268-1271`) requires `new_password` of at least 8 characters (shorter is a 422); the strength rules (`PasswordService.validate_password_strength`: `PASSWORD_MIN_LENGTH`, 10 by default, `settings.py:281-285`, upper, lower, digit, special character, not common, no username, no sequences) answer 400 with the rules joined by `"; "`. Token refusals are 400 `Invalid or expired reset token` (bad, expired, stale against `credentials_valid_after`, or for an address the account no longer has) and 400 `This reset token has already been used`; a locked account is 423 `account_locked`; the rate limit is 429; other failures 500 `Failed to reset password`. Success is `{"message": "Password has been reset successfully"}` and signs every session of the account out. Forgot-password always answers `{"message": "If the email exists, a reset link has been sent"}`, and for a locked account mails the unlock link instead. A reset link lives an hour (`EP:2705-2709`).
- Page (hosted branch as Task 3; the token from `const { ready, token } = useLinkToken("/auth/reset-password")`, which removes it from the address bar; title "Set a new password | tldw"; no claims are decoded here): h1 "Set a new password"; intro "Choose a new password. Setting it signs out every session of the account, including this one."; above the fields the rules, the English of `settings:admin.users.passwordGuidance` (`settings.json:779`) followed by one more sentence: "Use a long, unique password with uppercase and lowercase letters, a number, and a symbol. Avoid your username and sequences or repeats of three characters. Your server may ask for more than 10 characters."; fields "New password" and "Confirm new password" (`type="password"`, `autoComplete="new-password"`); button "Set password". Client checks only: both equal ("The two passwords do not match. Type the same password in both fields."), at least 8 characters ("Use at least 8 characters."). One request at a time.
- Answers, each refusal `role="alert"`: success, `router.replace("/login?password_reset=done")`. Token 400s (by `serverDetail`): "This reset link cannot be used. Reset links work once and for an hour; ask for a new one." with the form. Other 400: "Choose a different password. " followed by the server's rule text (the one refusal on these pages that shows server text: it lists rules, nothing about the account). 423: "This account is locked, so its password cannot be changed yet. Open the link in the \"Your account was locked\" email first, then ask for a new reset link." with a link "Go to sign-in" to `/login`. 429: "Too many attempts. Wait a minute and try again." Network-like: "Could not reach the server. Check your connection and try again." Other: "Could not set the password. Try again." No token (`ready` and `token` is `null`): "This page needs the link from your password reset email. Open the link in the email again, or ask for a new one." with the form. The form here: label "Your email address", button "Email me a reset link", `send` calling `requestPasswordReset` (dynamic import).
- The page does not sign this browser out after a reset: the server ended every session, and the shell already signs a dead session out at its next check (`getCurrentUser` 401, refresh 401, `logout`).
- Sign-in page: a text button "Forgot password?" below the form reveals the same form (initial email from the username field when it is an address). `router.query.password_reset === "done"` shows a `role="status"` line "Your password was changed. Sign in with the new password."

- [ ] **Step 1: Write the failing tests.**

```ts
// auth-reset-password.test.tsx (mocks as auth-magic-link.test.tsx, plus resetPassword and requestPasswordReset;
// routerMock.query = { token: "tok" } unless a test says otherwise)
it("sets the password and opens the sign-in page with the success line", async () => {
  authMock.resetPassword.mockResolvedValue("Password has been reset successfully")
  // fill both fields with "N3w-Str0ng-Pass!2026", click "Set password"
  expect(authMock.resetPassword).toHaveBeenCalledWith("tok", "N3w-Str0ng-Pass!2026")
  await waitFor(() => expect(routerMock.replace).toHaveBeenLastCalledWith("/login?password_reset=done"))
})
it("shows the password rules before anything is typed", async () => { /* findByText(/Use a long, unique password/) */ })
it("does not send mismatched or short passwords", async () => { /* "The two passwords do not match. Type the same password in both fields." / "Use at least 8 characters." */
  expect(authMock.resetPassword).not.toHaveBeenCalled() })
it("removes the token from the address bar on load", async () => {
  expect(routerMock.replace).toHaveBeenCalledWith("/auth/reset-password", undefined, { shallow: true }) })
it.each(["Invalid or expired reset token", "This reset token has already been used"])(
  "offers a new link when the server answers %s", async (detail) => { /* status 400, details.detail -> "This reset link cannot be used." + form */ })
it("shows the password rules the server gave", async () => {
  // 400 detail "Password must contain at least one special character" -> "Choose a different password. Password must contain ..."
})
it("explains a locked account", async () => { /* 423 account_locked -> text + link "Go to sign-in" to /login */ })
it("sends one request on a double click", async () => { /* pending promise, two clicks -> called once */ })

// login-page.test.tsx
it("Forgot password? mails a reset link and shows the server's answer", async () => {
  authMock.requestPasswordReset.mockResolvedValue("If the email exists, a reset link has been sent")
  // click "Forgot password?", fill "Your email address", click "Email me a reset link"
  expect(await screen.findByText("If the email exists, a reset link has been sent")).toBeInTheDocument()
})
it("shows the success line after a password reset", async () => {
  routerMock.query = { password_reset: "done" }
  expect(await screen.findByRole("status")).toHaveTextContent("Your password was changed.")
})

// TldwAuth.email-links.test.ts
it("requestPasswordReset posts the address anonymously, waits up to 60 s and returns the answer", async () => {
  mocks.bgRequest.mockResolvedValue({ message: "If the email exists, a reset link has been sent" })
  await expect(new TldwAuthService().requestPasswordReset("alice@example.com")).resolves.toBe(
    "If the email exists, a reset link has been sent")
  expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/auth/forgot-password",
    method: "POST", body: { email: "alice@example.com" }, noAuth: true, timeoutMs: 60_000 }))
})
it("resetPassword posts the token and the new password anonymously", async () => {
  mocks.bgRequest.mockResolvedValue({ message: "Password has been reset successfully" })
  await expect(new TldwAuthService().resetPassword("tok", "N3w-Str0ng-Pass!2026")).resolves.toBe(
    "Password has been reset successfully")
  expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/auth/reset-password",
    method: "POST", body: { token: "tok", new_password: "N3w-Str0ng-Pass!2026" }, noAuth: true }))
})
```

  `hosted-placeholder-pages.test.tsx`: the self-host `it.each` also drops `/auth/reset-password`; the hosted `it.each` keeps it. `hosted-placeholder-routes.spec.ts`: the `/auth/reset-password` entry is kept only when `hostedMode` is true, as Task 3 did for `/auth/magic-link`. Task 9 Step 12 runs this spec against the walk-through's self-hosted app; its hosted branch is not run (Not verified).

- [ ] **Step 2: Run, expect FAIL.** `web_test __tests__/pages/auth-reset-password.test.tsx __tests__/pages/login-page.test.tsx __tests__/navigation/hosted-placeholder-pages.test.tsx`, then `ui_test src/services/tldw/__tests__/TldwAuth.email-links.test.ts`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS:** the Step 2 files plus `web_test __tests__/app __tests__/smoke/route-heading-governance.metadata.test.ts`.
- [ ] **Step 5: Commit** `feat(web): set a new password from the mailed link; Forgot password on the sign-in page (TASK-15698)`.

### Task 5: Active sessions: lock the account

**Files:**
- Create: `apps/packages/ui/src/components/Option/Settings/AccountLockControl.tsx`
- Modify: `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx:230-234` (actions row)
- Modify: `apps/packages/ui/src/services/auth-sessions.ts` (append), `apps/packages/ui/src/assets/locale/en/settings.json` (`activeSessions` block at `:453`)
- Test: create `__tests__/AccountLockControl.test.tsx`; extend `__tests__/ActiveSessionsSettings.test.tsx` (wrap `renderPage` in `MemoryRouter`: `AccountLockControl` calls `useNavigate`, and the shared UI's vitest uses the real `react-router-dom`, `apps/packages/ui/vitest.config.ts:14`), `apps/packages/ui/src/services/__tests__/auth-sessions.test.ts`

**Interfaces:**
- Consumes: Task 1's `noteAccountLocked`, `isAccountLockedError`; `listAuthSessions`; `tldwAuth.logout()`; `isExtensionRuntime()` from `@/utils/browser-runtime`; Task 3's exported `decodeJwtPayload`.
- Produces (in `auth-sessions.ts`):
  - `type LockAvailability = { available: boolean; reason: string | null; sent_to: string[] }`; `getLockAvailability(): Promise<LockAvailability>` (GET `/api/v1/auth/account/lock-availability`)
  - `type LockResult = { locked: boolean; email_sent: boolean; sent_to: string[] }`; `lockAccount(): Promise<LockResult>` (POST `/api/v1/auth/account/lock`, no body, `timeoutMs: 60_000`)
  - `LOCK_UNAVAILABLE_CODE = "lock_unavailable"`; `lockUnavailableReason(error: unknown): string | undefined` (`error.details.detail.reason` when the code is `lock_unavailable`)
- Produces (in `AccountLockControl.tsx`): `AccountLockControl(): JSX.Element | null`

**Decisions:**
- The server, as read: availability `{available, reason, sent_to}` with `sent_to` masked as first letter plus `***@domain` (`email_service._mask_email`, `:512-515`), the current address first and the previous one second (`security_mail_recipients`, `account_lock.py:156-167`); reasons `single_user_mode`, `mail_not_configured`, `public_url_not_configured`, `email_not_verified`. Lock answers `{locked: true, email_sent, sent_to}`, where both count only mails that were delivered (`account_lock.py:574`, `:616`); 403 `interactive_session_required`; 409 `{"code": "lock_unavailable", "reason"}`; 423 when the session's account is already locked. The lock is set before any mail goes out (`:590-602`).
- When: the page renders `AccountLockControl` in the actions row, before "Sign out all other sessions", only when `config.authMode !== "single-user"` and a listed session `is_current`. A read-only API-key connection and single-user mode get neither the control nor its request (single-user mode keeps its "rotate your API key" line).
- `AccountLockControl` loads availability once on mount and renders nothing while loading. Unavailable, one line per reason (`settings:activeSessions.lockUnavailable.<reason>`):
  - `single_user_mode`: "Account lock is not available in single-user mode. If someone else may have your API key, rotate it."
  - `mail_not_configured`: "Account lock is not available because this server cannot send email. Ask your administrator to set up SMTP."
  - `public_url_not_configured`: "Account lock is not available because this server has no public web address for the unlock link. Ask your administrator to set PUBLIC_WEB_BASE_URL."
  - `email_not_verified`: "Account lock needs a verified email address. Sign in once with an emailed sign-in link (Settings, Magic link) to verify it."
  - any other or none: "Account lock is not available on this server. Ask your administrator."
  - availability failed with `interactive_session_required`: "Sign in from a browser to lock the account."; other failure: "Could not check whether the account can be locked. Reload the page to try again."
- Available: a danger button "Lock account". `Modal.confirm`: title "Lock your account?"; content a list, exactly:
  1. "Every session of this account ends, including this one."
  2. "Its API keys stop working, including team and organisation keys it owns."
  3. "Scheduled tasks and queued jobs are not paused yet and keep running."
  4. "An unlock link goes to {sent_to joined with ", "}. If two addresses are listed, the second is the address the account had before its email changed; the link sent there also makes it the account's email again and removes the password."
  5. "To come back, open that link. It works once and expires; the sign-in page can send a new one."
  6. "API keys created in the 7 days before the lock stay suspended after you unlock, until you restore them here."
  7. Only when the decoded `role` of `useCanonicalConnectionConfig().config.accessToken` is `"admin"` (display only): "You are an administrator. If the unlock email cannot reach you, only an administrator with rights over this account, or the server console (`reset_admin_password`), can unlock it."

  ok "Lock account" (`okButtonProps: { danger: true }`); cancel `common:cancel`. `onOk` never rejects (the OK button shows loading while it runs, as `signOutOthers` relies on, `ActiveSessionsSettings.tsx:109-117`); a ref guard covers a second press.
- The locked path (`lockAccount()` resolved, or a 423 `account_locked`): `try { await tldwAuth.logout() } catch { /* dropped */ }`, then `noteAccountLocked(result?.email_sent === false ? "mail-failed" : "locked")` and `navigate(isExtensionRuntime() ? "/settings/tldw" : "/login", { replace: true })`. A failed `logout()` is caught and dropped because the account is already locked on the server, which ended every session; the local sign-out is clean-up, so its failure must neither keep the user on the page with dead tokens nor make `onOk` reject.
- Failures: 409, the reason line from `lockUnavailableReason`, and stop offering the button. 403 interactive: "Sign in from a browser to lock the account." No HTTP answer (`status` missing or 0, which is what a network error or the 60-second timeout gives) or a 5xx: call `listAuthSessions()` once; when it rejects with `isAccountLockedError`, take the locked path with "locked"; otherwise "Could not lock the account. Try again." Any other failure: "Could not lock the account. Try again."

- [ ] **Step 1: Write the failing tests.**

```ts
// auth-sessions.test.ts (bgRequest mocked as today)
it("lockAccount posts with a 60 s timeout", async () => {
  await lockAccount()
  expect(bgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/auth/account/lock", method: "POST", timeoutMs: 60_000 }))
})
it("reads the reason of a lock_unavailable refusal", () => {
  expect(lockUnavailableReason({ status: 409, details: { detail: { code: "lock_unavailable", reason: "mail_not_configured" } } }))
    .toBe("mail_not_configured")
  expect(lockUnavailableReason({ status: 403, details: { detail: { code: "interactive_session_required" } } })).toBeUndefined()
})
// plus the exact path and method of getLockAvailability

// AccountLockControl.test.tsx: vi.mock("@/services/auth-sessions", async (orig) => ({ ...(await orig()),
// getLockAvailability: vi.fn(), lockAccount: vi.fn(), listAuthSessions: vi.fn() })); mock background-proxy,
// TldwAuth { logout }, @/utils/browser-runtime, useCanonicalConnectionConfig; MemoryRouter with routes
// /settings/sessions (the control) and /login (<p>sign-in page</p>); beforeEach(() => localStorage.clear()),
// so a notice one test writes cannot satisfy the next test's check
it("lists the masked addresses and what happens in the confirmation", async () => {
  availability.mockResolvedValue({ available: true, reason: null, sent_to: ["a***@example.com"] })
  fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
  const dialog = await screen.findByRole("dialog")
  expect(dialog).toHaveTextContent("An unlock link goes to a***@example.com.")
  expect(dialog).toHaveTextContent("Every session of this account ends, including this one.")
  expect(dialog).toHaveTextContent("Scheduled tasks and queued jobs are not paused yet and keep running.")
  expect(dialog).not.toHaveTextContent("You are an administrator.")
})
it("adds the administrator line for an admin's token", async () => { /* accessToken claims { role: "admin" } -> line present */ })
it("locks, signs this browser out, records the notice and opens the sign-in page", async () => {
  lock.mockResolvedValue({ locked: true, email_sent: true, sent_to: ["a***@example.com"] })
  // confirm
  expect(await screen.findByText("sign-in page")).toBeInTheDocument()
  expect(lock).toHaveBeenCalledTimes(1)
  expect(authMock.logout).toHaveBeenCalledTimes(1)
  expect(localStorage.getItem("tldw:account-locked")).toBe("locked")
})
it("still records the notice and leaves when logout throws", async () => { /* logout rejects -> sign-in page, notice set, no unhandled rejection */ })
it("records mail-failed when the unlock mail was not sent", async () => { /* email_sent: false -> "mail-failed" */ })
it("treats a 423 from the lock request as already locked", async () => { /* lock rejects 423 account_locked -> sign-in page */ })
it("confirms a lock whose answer was lost", async () => {
  lock.mockRejectedValue(Object.assign(new Error("Failed to fetch (POST /api/v1/auth/account/lock)"), { status: 0 }))
  sessionsList.mockRejectedValue({ status: 423, details: { detail: { code: "account_locked" } } })
  expect(await screen.findByText("sign-in page")).toBeInTheDocument()
  expect(sessionsList).toHaveBeenCalledTimes(1)
})
it("says only that the lock failed when the check finds no lock", async () => {
  lock.mockRejectedValue(Object.assign(new Error("Failed to fetch (POST /x)"), { status: 0 }))
  sessionsList.mockResolvedValue([])
  expect(await screen.findByText("Could not lock the account. Try again.")).toBeInTheDocument()
  expect(authMock.logout).not.toHaveBeenCalled()
})
it.each([
  ["single_user_mode", "not available in single-user mode"],
  ["mail_not_configured", "cannot send email"],
  ["public_url_not_configured", "PUBLIC_WEB_BASE_URL"],
  ["email_not_verified", "needs a verified email address"],
  [null, "not available on this server"]
])("explains why lock is unavailable (%s)", async (reason, text) => {
  availability.mockResolvedValue({ available: false, reason, sent_to: [] })
  expect(await screen.findByText(new RegExp(text))).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Lock account" })).toBeNull()
})
it("shows the server's reason when the lock answers 409 lock_unavailable", async () => { /* -> mail_not_configured line, no button */ })
it("asks for a browser sign-in on interactive_session_required", async () => { /* -> "Sign in from a browser to lock the account." */ })
it("Cancel locks nothing", async () => {
  availability.mockResolvedValue({ available: true, reason: null, sent_to: ["a***@example.com"] })
  fireEvent.click(await screen.findByRole("button", { name: "Lock account" }))
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }))
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  expect(lock).not.toHaveBeenCalled()
})

// ActiveSessionsSettings.test.tsx (the auth-sessions mock gains getLockAvailability and lockAccount)
it("loads lock availability only for a browser session in multi-user mode", async () => {
  // current row in multi-user: called once; read-only list: not called; single-user: not called
})
```

- [ ] **Step 2: Run, expect FAIL.** `ui_test src/services/__tests__/auth-sessions.test.ts src/components/Option/Settings/__tests__/AccountLockControl.test.tsx src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`.
- [ ] **Step 3: Implement.** Locale keys under `activeSessions` for every string above, with the same English in the `t()` fallbacks.
- [ ] **Step 4: Run, expect PASS:** the Step 2 files plus `ui_test src/routes/__tests__/option-settings-sessions-route.test.ts src/components/Layouts/__tests__/AccountMenu.test.tsx`; then `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`.
- [ ] **Step 5: Commit** `feat(ui): lock the account from Active sessions (TASK-15698)`.

### Task 6: Active sessions: suspended API keys and the after-unlock notice

**Files:**
- Create: `apps/packages/ui/src/components/Option/Settings/SuspendedApiKeys.tsx`
- Modify: `apps/packages/ui/src/components/Option/Settings/ActiveSessionsSettings.tsx` (`:219-229` notice after the intro, after `{body}` at `:259`)
- Modify: `apps/packages/ui/src/services/auth-sessions.ts` (append), `apps/packages/ui/src/assets/locale/en/settings.json`
- Test: create `__tests__/SuspendedApiKeys.test.tsx`; extend `__tests__/ActiveSessionsSettings.test.tsx`, `apps/packages/ui/src/services/__tests__/auth-sessions.test.ts`

**Interfaces:**
- Consumes: Task 3's `readUnlockLanding`, `clearUnlockLanding`; Task 4's `requestPasswordReset`; `tldwAuth.getCurrentUser()`.
- Produces (in `auth-sessions.ts`): `type UserApiKey = { id: number; name: string | null; key_prefix: string | null; created_at: string | null; last_used_at: string | null; last_used_ip: string | null; suspended_at: string | null }`; `listApiKeys(): Promise<UserApiKey[]>` (GET `/api/v1/users/api-keys`); `unsuspendApiKey(id: number): Promise<UserApiKey>` (POST `/api/v1/users/api-keys/{id}/unsuspend`); `API_KEY_NOT_SUSPENDED_CODE = "api_key_not_suspended"`.
- Produces: `SuspendedApiKeys(props: { formatTime: (iso: string) => string }): JSX.Element | null` (the page passes its own `formatTime`, so nothing is duplicated and nothing imports back from the page).

**Decisions:**
- The server, as read: the list returns the caller's `api_keys` rows with `status = 'active'` (`api_keys_repo.py:526-575`), exactly the set a lock or unlock suspends (`:1495-1516`); suspended keys keep `status: "active"` and carry `suspended_at`. It answers 403 "Email verification required" for an unverified account (`users.py:825-826`, `:260-264`). Unsuspend answers the key's metadata, 404 `api_key_not_suspended`, 403 `interactive_session_required`, 503 when the mandatory audit cannot be written.
- `SuspendedApiKeys` renders under the same condition as the lock control, after the table. It loads the list once on mount and shows only rows with `suspended_at`; none, or any load failure (403 included), renders nothing, silently: every unverified account gets 403 (and cannot have been locked), and a suspended key does not work, so leaving it unlisted until the next visit loses nothing. Section h2 "Suspended API keys"; intro "An account lock suspended these keys because they were created shortly before it. Restore only keys you created yourself. A suspended key does not work, so leave any you do not recognise as they are." Columns "Name" (`name`, else `key_prefix`, else "Unnamed key"), "Key" (`key_prefix`), "Created", "Last used" ("Never" when null), "Last used from" (`last_used_ip`, else "-"), and a "Restore" button (`aria-label` "Restore {name}"). One restore at a time. Success: the row goes and the status line says "Restored {name}. It works again." `interactive_session_required`: "Sign in from a browser to restore API keys." `api_key_not_suspended`: "That key was already restored or no longer exists. The list below is reloaded; restore any key still in it that you created." and the list reloads. Other: "Could not restore the key. Try again."
- After-unlock notice: `const [landing] = useState(readUnlockLanding)` and `useEffect(() => clearUnlockLanding(), [])`: a read in the initializer (StrictMode runs initializers twice) and the removal in an effect; a later mount, a reload or any URL shows nothing. An `Alert` variant `success`:
  - `"unlocked"`: title "Your account is unlocked"; body "Sessions and sign-ins from before the unlock no longer work; the list below shows the sessions signed in since. API keys created in the 7 days before the lock stay suspended until you restore them below. If you did not lock the account yourself, set a new password."
  - `"taken_back"`: title "Your account is unlocked and its address restored"; body "The address the link was sent to is the account's email address again, and the password set before the take-back no longer works. Sessions and sign-ins from before the unlock no longer work; the list below shows the sessions signed in since. API keys created in the 7 days before the lock or the email change stay suspended until you restore them below. Set a new password to sign in with a password again. If you use an authenticator app, nothing changes for you; if a sign-in ever asks for an authenticator code you never set up, someone may have added one before the lock, and an administrator can remove it."
  - Action "Email me a link to set a new password": `tldwAuth.getCurrentUser()`, then `tldwAuth.requestPasswordReset(email)`, and the status line shows the answer; no email on the account: "This account has no email address. Ask an administrator to set a password."; failure: "Could not send the link. Try again." One request at a time.

- [ ] **Step 1: Write the failing tests.**

```ts
// auth-sessions.test.ts: the exact path and method of listApiKeys and unsuspendApiKey(7)

// SuspendedApiKeys.test.tsx
it("lists only suspended keys with name, prefix, created, last used and IP", async () => { /* two rows, one suspended */ })
it("renders nothing when no key is suspended", async () => { /* one active key; container empty after the call settles */ })
it("renders nothing when the list answers 403", async () => {
  list.mockRejectedValue({ status: 403, details: { detail: "Email verification required" } })
  // container empty after the call settles
})
it("renders nothing when the list cannot be loaded", async () => { /* status 0 -> container empty after the call settles */ })
// "after the call settles": await waitFor(() => expect(list).toHaveBeenCalledTimes(1)), then await act(async () => {}),
// so an empty container is checked after the answer, not while the section is still loading
it("restores a key, removes its row and announces it", async () => {
  // click "Restore deploy-key" -> unsuspendApiKey(7); row gone; status "Restored deploy-key. It works again."
})
it("asks for a browser sign-in on interactive_session_required", async () => { /* line */ })
it("reloads and explains when the key was already restored", async () => { /* 404 api_key_not_suspended -> line; listApiKeys called twice */ })
it("allows one restore at a time", async () => { /* pending restore -> every Restore button disabled */ })

// ActiveSessionsSettings.test.tsx (the auth-sessions mock gains listApiKeys and unsuspendApiKey; TldwAuth mocked
// with getCurrentUser and requestPasswordReset); renderPage(entry = "/settings/sessions") renders inside
// MemoryRouter initialEntries={[entry]} and returns the render result; the existing beforeEach
// (:75-80) gains sessionStorage.clear(), and afterEach(() => vi.restoreAllMocks()) is added, so a storage spy
// cannot leak into later tests
const landing = (kind: string) => JSON.stringify({ kind, at: Date.now() })
it("shows the unlocked notice once", async () => {
  sessionStorage.setItem("tldw:unlock-landing", landing("unlocked"))
  const first = await renderPage()
  expect(await screen.findByText("Your account is unlocked")).toBeInTheDocument()
  first.unmount()
  await renderPage()
  expect(screen.queryByText("Your account is unlocked")).toBeNull()
})
it("shows the take-back notice with the authenticator sentence", async () => {
  sessionStorage.setItem("tldw:unlock-landing", landing("taken_back"))
  expect(await screen.findByText(/the password set before the take-back no longer works/)).toBeInTheDocument()
  expect(screen.getByText(/an authenticator code you never set up/)).toBeInTheDocument()
})
// guard: passes before Task 6 (the page shows no notice yet); kept because a query string anyone can craft must never show it
it("shows no notice from a crafted query string", async () => {
  await renderPage("/settings/sessions?unlocked=1&reset=1")
  expect(screen.queryByText(/Your account is unlocked/)).toBeNull()
})
// guard: passes before Task 6; kept because the landing read must not break the page when storage throws
it("shows no notice and still renders when storage refuses", async () => {
  vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("blocked") })
  expect(await screen.findByRole("heading", { name: "Active sessions" })).toBeInTheDocument()
  expect(screen.queryByText(/Your account is unlocked/)).toBeNull()
})
it("Email me a link to set a new password mails the signed-in address", async () => {
  authMock.getCurrentUser.mockResolvedValue({ id: 1, username: "alice", email: "alice@example.com", is_active: true })
  authMock.requestPasswordReset.mockResolvedValue("If the email exists, a reset link has been sent")
  // seed the landing; click -> requestPasswordReset("alice@example.com"); status shows the answer
})
it("loads the key list only for a browser session in multi-user mode", async () => {
  // current row in multi-user: called once; read-only list: not called; single-user: not called
})
```

- [ ] **Step 2: Run, expect FAIL.** `ui_test src/services/__tests__/auth-sessions.test.ts src/components/Option/Settings/__tests__/SuspendedApiKeys.test.tsx src/components/Option/Settings/__tests__/ActiveSessionsSettings.test.tsx`.
- [ ] **Step 3: Implement.** Locale keys under `activeSessions` for every string above, with the same English in the `t()` fallbacks.
- [ ] **Step 4: Run, expect PASS:** the Step 2 files plus `ui_test src/components/Option/Settings/__tests__/AccountLockControl.test.tsx src/routes/__tests__/option-settings-sessions-route.test.ts` and `web_test __tests__/pages/settings-sessions-route.test.tsx __tests__/components/new-sign-in-banner.test.tsx`; then `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`.
- [ ] **Step 5: Commit** `feat(ui): restore suspended API keys and the after-unlock notice on Active sessions (TASK-15698)`.

### Task 7: Server Admin shows locked accounts and unlocks them

**Files:**
- Modify: `apps/packages/ui/src/services/tldw/TldwApiClient.ts:1530-1542` (`AdminUserSummary` gains `security_locked_at?: string | null`)
- Modify: `apps/packages/ui/src/services/tldw/domains/admin.ts` (after `updateAdminUser`, `:61-73`)
- Modify: `apps/packages/ui/src/components/Option/Admin/ServerAdminPage.tsx`: `userChange` type `:142-145`, a `useCallback` handler beside `handleToggleUserActive` `:334-338`, `confirmUserChange` `:347-375`, the username and actions columns `:468-551` and the `useMemo` deps `:553`, the modal `:1143-1181`, the primitives import `:40`
- Modify: `apps/packages/ui/src/assets/locale/en/settings.json` (the `admin.users` block at `:777-780`, beside `passwordGuidance`)
- Test: create `apps/packages/ui/src/components/Option/Admin/__tests__/ServerAdminPage.security-unlock.test.tsx` (setup copied from `ServerAdminPage.privileged-update.test.tsx:1-63`, with `securityUnlockAdminUser` wired through `adminMethods` as `updateAdminUser` is)

**Interfaces:**
- Produces: `securityUnlockAdminUser(userId: number, payload: { reason: string; admin_password?: string }, options?: { configSnapshot?: TldwConfig; abortSignal?: AbortSignal }): Promise<{ unlocked: boolean }>`: POST `/api/v1/admin/users/${userId}/security-unlock`, `Content-Type: application/json`.

**Decisions:**
- The server, as read: `SecurityUnlockRequest` is `AdminPrivilegedActionRequest` (`reason` 8 to 500 characters, `admin_password` or `admin_reauth_token`, `admin_schemas.py:86-103`); `verify_privileged_action` answers 400 "Reason is required for this action", 403 "Admin reauthentication failed", or 400 when neither credential is given; the route answers `{"unlocked": true}` or `{"unlocked": false}` when the account was not locked.
- `userChange.patch` gains a third kind, `{ security_unlock: true }`, so the existing dialog, its form rules, its submit guard and its abort handling serve Unlock unchanged. `confirmUserChange` calls `securityUnlockAdminUser(id, { reason, admin_password? }, { configSnapshot, abortSignal })` for that kind and `updateAdminUser` otherwise. Success: reload the users page, then `message.success("Account unlocked")` when `unlocked`, `message.info("This account was not locked.")` otherwise. Errors: `sanitizeAdminErrorMessage(err, t("settings:admin.users.unlockFailed", "Unable to unlock the account"))` in the dialog, as the other actions do.
- The handler is a `useCallback` with the same deps as `handleToggleUserActive` and joins the columns' `useMemo` deps; a plain function would rebuild the columns on every render and fail `ServerAdminPage.columns-stability.test.tsx:207`.
- The dialog line reads "Unlock: {username}" and a paragraph: "Unlocking lets the account sign in again. Sessions and tokens from before the lock stay dead, and API keys created in the 7 days before the lock stay suspended until the user restores them."
- Table: the username cell adds `<Badge variant="danger">Locked</Badge>` (from `@/components/ui/primitives`, not antd `Tag`) followed by `<span className="sr-only">since {lock time}</span>`; the actions cell adds an "Unlock" button with `aria-label` "Unlock {username}" before "Reset password" on locked rows only, disabled while another change runs. Every new string goes under `admin.users` in `settings.json` (`settings:admin.users.<key>`, beside the existing `passwordGuidance`, `settings.json:777-780`), with the same English in each `t()` fallback.

- [ ] **Step 1: Write the failing tests.**

```ts
const locked = { ...bob, security_locked_at: "2026-11-28T10:00:00Z" }
it("shows Locked and Unlock only on a locked row", async () => {
  mocks.listAdminUsers.mockResolvedValue(userPage(locked))
  const lockedRow = await row()
  expect(within(lockedRow).getByText("Locked")).toBeVisible()
  expect(within(lockedRow).getByRole("button", { name: "Unlock bob" })).toBeEnabled()
  // and with userPage(bob): no "Locked", no "Unlock bob"
})
it("unlocks with the audit reason and the admin password", async () => {
  mocks.listAdminUsers.mockResolvedValue(userPage(locked))
  mocks.request.mockResolvedValue({ unlocked: true })
  // click Unlock bob, fill, Confirm change
  await waitFor(() => expect(mocks.request).toHaveBeenCalledWith({
    path: "/api/v1/admin/users/22/security-unlock", method: "POST", headers: { "Content-Type": "application/json" },
    body: { reason, admin_password: password },
    configSnapshot: expect.objectContaining({ serverUrl: "http://localhost:8000" }), abortSignal: expect.any(AbortSignal) }))
  expect(await screen.findByText("Account unlocked")).toBeVisible()
  expect(mocks.listAdminUsers).toHaveBeenCalledTimes(2)
})
it("says the account was not locked when the server answers unlocked: false", async () => { /* "This account was not locked." */ })
it("keeps a refused unlock in the dialog", async () => {
  mocks.request.mockRejectedValueOnce(Object.assign(new Error("Admin reauthentication failed"), { status: 403 }))
  // -> the text inside the dialog, the reason kept, no reload
})
it("does not send an unlock with a reason under 8 characters", async () => {
  mocks.listAdminUsers.mockResolvedValue(userPage(locked))
  // press "Unlock bob", type the seven-character reason "too few" and the admin password, press "Confirm change"
  expect(mocks.request).not.toHaveBeenCalled()
})
```

- [ ] **Step 2: Run, expect FAIL.** `ui_test src/components/Option/Admin/__tests__/ServerAdminPage.security-unlock.test.tsx`.
- [ ] **Step 3: Implement.** Locale keys under `admin.users` for every string above, with the same English in the `t()` fallbacks.
- [ ] **Step 4: Run, expect PASS:** `ui_test src/components/Option/Admin/__tests__ src/design-system/__tests__`; then `(cd "$WT/apps/packages/ui" && bun run verify:design-system-state)`.
- [ ] **Step 5: Commit** `feat(admin): show locked accounts and unlock them from Server Admin (TASK-15698)`.

### Task 8: Records and full local verification

**Files:**
- Modify: `Docs/ADR/104-account-security-lock.md`, `Docs/Design/2026-11-23-session-cap-alert-lock-design.md`, `Docs/API-related/AuthNZ-API-Guide.md`, `Docs/User_Guides/WebUI/Start_Account_Settings.md`, `CHANGELOG.md`, `Docs/Published/...` (refreshed), `backlog/tasks/`

- [ ] **Step 1: ADR 104.**
  - Header "Related task": add TASK-15698. "Related spec/plan": add this plan.
  - Decision, last paragraph ("This record covers the server half (PR 3a). The WebUI and admin UI half is PR 3b.") becomes: "PR 3a built the server and PR 3b the WebUI and admin UI (see The WebUI)."
  - New section "The WebUI" after "Other behaviour": `/auth/magic-link` names the link's address before the button, redeems on a click and removes the token from the address bar on load (why: mail scanners and links sent by someone else); it reads the link's `purpose` and `restore_email` claims for the after-unlock notice, so those claim names are now a contract with the WebUI; `/auth/*` is served with `Referrer-Policy: no-referrer`, and the browser Sentry config (loaded only by webpack builds with `NEXT_PUBLIC_SENTRY_DSN`) drops `token=` values; the two auth pages are public routes and keep their placeholders in hosted mode; a 423 `account_locked` ends the WebUI session through the refresh-session invalidation and the sign-in page explains it; Active sessions offers lock, explains unavailability, restores suspended keys and shows a one-time notice after an unlock link; `/auth/reset-password` and "Forgot password?"; Server Admin unlock.
  - Consequences: "Until PR 3b, the only way to redeem a link in the WebUI is the token paste field in Settings; the mail template keeps its manual token box for that reason." becomes "The WebUI redeems the link by a click at `/auth/magic-link`; the mail keeps its token box for the extension, whose Settings has the Magic link token field." Follow-ups sentence: add TASK-15699.
  - Known limits: "Lock is unavailable without `PUBLIC_WEB_BASE_URL`, and nothing in the WebUI redeems the link by a click until PR 3b." becomes "Lock is unavailable without `PUBLIC_WEB_BASE_URL`." Add the WebUI limits from "Known limits after this PR" below that concern the lock (the token in history and access logs, the extension worker, the web `apiClient`, Settings routes, the token-box sign-in, the notice's one wrong case, `admin-ui/`, no change-password form, no own API-keys page).
- [ ] **Step 2: The design doc**, a section "Changes from the PR 3b plan (2026-11-28)" before "Left to the builder": no API change, the page reads the link's `purpose` and `restore_email` claims (the server-answer alternative and its cost); the page names the link's address before the button; redeem on click with the token removed on load; `Referrer-Policy: no-referrer` on `/auth/*`; the Sentry scrub only in `sentry.client.config.ts`, the one Sentry config a build loads (webpack builds with `NEXT_PUBLIC_SENTRY_DSN`); the two auth pages as public routes, placeholders kept in hosted mode; the one-time notice in `sessionStorage`; 423 handling in the shared client's direct runtime, not in the extension worker or the web `apiClient`; the lost-answer check after a lock; one request each for availability and the key list on Active sessions, a failed list hidden; no Revoke for suspended keys; the reset page and forgot-password (owner decision, 2026-11-28); unlock only in Server Admin, with the `admin-ui/` follow-up (owner decision, 2026-11-28); the hosted overlay keeps its own auth pages and gets none of these; the lock mail's token line; the 60-second request timeout for requests that wait on mail.
- [ ] **Step 3: API guide** (`Docs/API-related/AuthNZ-API-Guide.md`). `:662`: after "Unlock itself is the existing `POST /api/v1/auth/magic-link/verify` with the token from the emailed link." add: "The WebUI redeems the link at `/auth/magic-link` when the user presses Sign in, and lands an unlock on the Active sessions page. It reads the link token's `purpose` (`account_unlock`) and `restore_email` claims to word that page; renaming them changes the WebUI." `:692`: "Known limits are in the ADR. Until the WebUI redeems links by a click, paste the token into the token field in Settings." becomes "Known limits are in the ADR. In the extension, paste the token into the Magic link token field in Settings."
- [ ] **Step 4: User guide** (`Docs/User_Guides/WebUI/Start_Account_Settings.md`), rows in the existing style (`:11`): Main Pages gains `` | `/auth/magic-link`, `/auth/reset-password` | Multi-user self-hosted | Sign in or unlock with an emailed link; set a new password from a reset link. | Account lock recovery, forgotten passwords. | ``; Settings Areas gains `` | `/settings/sessions` | WebUI, extension options | See and sign out signed-in browsers; lock the account; restore API keys a lock suspended. | Suspected takeover, recovery after an unlock. | ``.
- [ ] **Step 5: CHANGELOG** `[Unreleased]`. In the PR 3a "Lock your own account" bullet under Added, delete "The WebUI has no button for it yet". Add under Added: "**Account lock in the WebUI (multi-user mode).** The Active sessions page locks the account (where the server can mail the unlock link, otherwise it says why), lists API keys the lock suspended with Restore, and right after an unlock says what happened. Sign-in and unlock links open `/auth/magic-link`, which says which address the link is for and signs in when the button is pressed; `/auth/reset-password` sets a new password from the reset mail and the sign-in page has Forgot password. A locked account's browsers are signed out with a notice and Send me a new link. Server Admin shows locked accounts and unlocks them. `/auth/*` pages send `Referrer-Policy: no-referrer`, and browser Sentry events drop `token=` values in the webpack builds that load Sentry (ADR-104, TASK-15698)."
- [ ] **Step 6: Mirror.** `bash Helper_Scripts/refresh_docs_published.sh`; `git status --short Docs/Published` shows the ADR, the API guide and the user guide; stage them with the sources.
- [ ] **Step 7: Full verification**, one process at a time. Compare any failure with the same test at the branch's first commit (one throwaway worktree, removed afterwards) before calling it unrelated.
  - `run_py full-a tldw_Server_API/tests/AuthNZ_SQLite`
  - `run_py full-b tldw_Server_API/tests/AuthNZ/integration/test_account_lock_postgres.py tldw_Server_API/tests/AuthNZ/integration/test_magic_link_flow_integration.py`
  - `run_py full-c tldw_Server_API/tests/AuthNZ/unit tldw_Server_API/tests/AuthNZ_Unit`
  - `run_py full-d tldw_Server_API/tests/lint tldw_Server_API/tests/Docs --ignore tldw_Server_API/tests/lint/test_runtime_package_discovery.py`
  - `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce`; the OpenAPI check (passes unchanged); `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/check_shard_coverage.py`; `git diff --check origin/dev...HEAD`.
  - `ui_test src/services src/utils src/components/Option/Settings src/components/Option/Admin src/components/Layouts src/routes src/design-system src/i18n src/entries`
  - `web_test __tests__ lib/__tests__`; `(cd "$WT/apps/tldw-frontend" && bunx vitest run -c vitest.extension.config.ts __tests__/extension --maxWorkers=2)`
  - The type-check, lint, hooks, import-cycle, strict-tsconfig, design-system, i18n and `verify:openapi` commands of Global Constraints; the `error TS` count stays 0 for each (the Setup baselines: 0 in `$TMPDIR/alw-tsc-ui-base.txt` for the shared UI and 0 in `$TMPDIR/alw-tsc-web-base.txt` for the web app).
- [ ] **Step 8: Backlog.** File the `admin-ui/` follow-up (owner decision, 2026-11-28): `task create "Show and undo the account lock in admin-ui" --id TASK-15699 -l authnz,admin-ui -d "ServerAdminPage shows Locked and Unlock (TASK-15698); the standalone admin-ui users list and detail pages show nothing about a lock." --ac "admin-ui's users list shows locked accounts" --ac "admin-ui unlocks an account through POST /api/v1/admin/users/{user_id}/security-unlock with its privileged-action dialog"`. Reword AC 1 and check ACs 1 to 9 of TASK-15698 in one command, leaving its status alone: `task edit TASK-15698 --remove-ac 1 --remove-ac 10 --ac "/auth/magic-link names the address the link signs in to (and what an unlock or take-back link does) before the button, says when this browser is signed in to another account, removes the token from the address bar on load, redeems only on a click, and lands on Active sessions with a one-time notice after an unlock link or on / otherwise; a refused link offers Send me a new link where a new link can help" --ac "A live walk-through on a local multi-user server with SMTP passes every step; screenshots are in the PR" --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 --check-ac 6 --check-ac 7 --check-ac 8 --check-ac 9 --append-notes "<local runs, PostgreSQL pass or skip, what was not run>"`. backlog-py cannot reword a criterion in place (`--remove-ac` drops it, `--ac` appends, the list is renumbered, `tools/backlog-py/src/backlog_py/core/repository.py:534-571`, and `--check-ac` applies after both, `cli/main.py:45`), so AC 10 is removed and re-added after the reworded AC 1: afterwards ACs 1 to 8 are the filed ACs 2 to 9, AC 9 is the reworded AC 1, and AC 10 is still the walk-through, unchecked, which Task 9 Step 15 checks. Commit `docs(authnz): the account lock's WebUI in ADR 104, the design, the guides and the changelog (TASK-15698)`.

### Task 9: Live walk-through, then the PR

Nothing here is committed except the Backlog close (Step 15). Screenshots go into the PR (attachments, not repository files). Everything lives in `$TMPDIR/alw-live` and is removed at the end.

**Tools.** Python 3.12 (the venv) has no `smtpd` module and no SMTP sink is installed, so the sink is a stdlib `socketserver` script kept in `$TMPDIR/alw-live`, outside the repository. If the sink fails (Not verified), use Mailpit in Docker (`docker run --rm -p 8025:1025 axllent/mailpit`), which works the same with SMTP on port 8025, at the cost of one image pull.

```python
# $TMPDIR/alw-live/smtp_sink.py: accepts every message and writes it to <dir>/<n>.eml (stdlib only)
import itertools, pathlib, socketserver, sys

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
COUNTER = itertools.count(1)


class Sink(socketserver.StreamRequestHandler):
    def say(self, line: str) -> None:
        self.wfile.write(line.encode() + b"\r\n")

    def handle(self) -> None:
        self.say("220 sink")
        while line := self.rfile.readline():
            verb = line[:4].upper()
            if verb == b"DATA":
                self.say("354 end with <CRLF>.<CRLF>")
                lines = []
                while (data := self.rfile.readline()) not in (b".\r\n", b""):
                    lines.append(data)
                path = OUT / f"{next(COUNTER)}.eml"
                path.write_bytes(b"".join(lines))
                print(path, flush=True)
                self.say("250 queued")
            elif verb == b"QUIT":
                self.say("221 bye")
                return
            else:
                self.say("250 ok")


socketserver.ThreadingTCPServer.allow_reuse_address = True
socketserver.ThreadingTCPServer(("127.0.0.1", 8025), Sink).serve_forever()
```

Links in the mail: `grep -ho 'http://127.0.0.1:8080/auth/[a-z-]*?token=[A-Za-z0-9._-]*' "$TMPDIR/alw-live/mail/"*.eml | sort -u`.

- [ ] **Step 1: Start.** Three terminals, environment exported in the shell (nothing written to `tldw_Server_API/Config_Files/.env`; `create_admin` writes no file):
  - Sink: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python "$TMPDIR/alw-live/smtp_sink.py" "$TMPDIR/alw-live/mail"`.
  - Server, from `$WT`: `export AUTH_MODE=multi_user DATABASE_URL="sqlite:///$TMPDIR/alw-live/users.db" USER_DB_BASE_DIR="$TMPDIR/alw-live/user_databases" ENABLE_REGISTRATION=true REQUIRE_REGISTRATION_CODE=false EMAIL_PROVIDER=smtp SMTP_HOST=127.0.0.1 SMTP_PORT=8025 SMTP_USE_TLS=false PUBLIC_WEB_BASE_URL=http://127.0.0.1:8080 ALLOWED_ORIGINS=http://127.0.0.1:8080`; `export JWT_SECRET_KEY="$(/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(48))')" SESSION_ENCRYPTION_KEY="$(/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')"`; `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m tldw_Server_API.app.core.AuthNZ.create_admin --username walkadmin --password 'Walk-Admin-Pass!2026' --email walkadmin@example.com`; `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m uvicorn tldw_Server_API.app.main:app --host 127.0.0.1 --port 8000`.
  - Register alice (the password must not contain the username, `password_service.py:193-194`): `curl -s -X POST http://127.0.0.1:8000/api/v1/auth/register -H 'Content-Type: application/json' -d '{"username":"alice","password":"Owner-Walk-Pass!2026","email":"alice@example.com"}'` (verified, because no registration code is required, `registration_service.py:387`).
  - Web: `cd "$WT/apps/tldw-frontend" && NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 bun run dev -- -p 8080`.
  - Header check: `curl -sI http://127.0.0.1:8080/auth/magic-link | grep -i '^referrer-policy'` prints `referrer-policy: no-referrer`; `curl -sI http://127.0.0.1:8080/login | grep -i '^referrer-policy'` prints `strict-origin-when-cross-origin`.
- [ ] **Step 2: Two browsers.** Browser A (a Chrome profile): `http://127.0.0.1:8080/login`, sign in as alice with `Owner-Walk-Pass!2026`. Browser B (another profile, never connected): `http://127.0.0.1:8080/login` shows the sign-in page (its seeded config is single-user; the page discovers multi-user). Request a sign-in link with `curl -s -X POST http://127.0.0.1:8000/api/v1/auth/magic-link/request -H 'Content-Type: application/json' -d '{"email":"alice@example.com"}'`; open its link in B. Seen: the address bar shows `/auth/magic-link` with no token; "This link signs in to alice@example.com. ..." above a "Sign in" button; nothing happened yet. Close the tab, open the same link again: still the button (the link was not spent). Press Sign in: B lands on `/`, signed in as alice. Screenshot the button page. This is the never-connected-browser check in the default mode: if B shows "This browser is not connected to a tldw server yet", or Sign in does not sign it in, stop and report. It is a defect of this PR, not a known limit.
- [ ] **Step 3: A key to suspend.** `TOKEN=$(curl -s -X POST http://127.0.0.1:8000/api/v1/auth/login -d 'username=alice&password=Owner-Walk-Pass!2026' | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')`; `KEY=$(curl -s -X POST http://127.0.0.1:8000/api/v1/users/api-keys -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"name":"walk-key","scope":"read"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["key"])')`; `curl -s -o /dev/null -w '%{http_code}\n' -H "X-API-KEY: $KEY" http://127.0.0.1:8000/api/v1/users/me/profile` prints 200.
- [ ] **Step 4: Lock from A.** A: `/settings/sessions` lists three sessions (A, B, the curl login) and shows "Lock account". Press it. Seen: the confirmation lists `a***@example.com` and the six lines (no administrator line). Confirm. Seen: A is on `/login` with "This account is locked, and every session was signed out. ..." and "Send me a new link"; the sink printed one mail ("Your account was locked") whose token line names the "Magic link token" field. Screenshot the confirmation and the sign-in page.
- [ ] **Step 5: The other browser is refused.** B: click any link outside Settings, or focus the window. Seen: B goes to `/login` with the locked notice, with no refresh loop (the server log shows no repeated `/auth/refresh`). Sign in in B as `alice@example.com` with the password: the locked panel with `alice@example.com` filled in. Press "Send me a new link": "If the account exists, a sign-in link has been sent"; a second lock mail arrives. `curl ... -H "X-API-KEY: $KEY" .../users/me/profile` prints 401.
- [ ] **Step 6: Unlock by click.** A: open the first lock mail's link. Seen: the button page with "This link unlocks the account with the address alice@example.com and signs you in. ..." and no token in the address bar. Press Sign in. Seen: `/settings/sessions` (no query string) with "Your account is unlocked", one session, and "Suspended API keys" listing walk-key with its prefix, created time, a "Last used" time (Step 3 used it) and "Last used from" `127.0.0.1`. Reload: the notice is gone. Open `http://127.0.0.1:8080/settings/sessions?unlocked=1&reset=1`: no notice. Screenshot the first view.
- [ ] **Step 7: Restore.** Press Restore on walk-key. Seen: "Restored walk-key. It works again."; the curl with `$KEY` prints 200.
- [ ] **Step 8: New password.** This needs the notice, which Step 6's reload removed: lock again from A, open the newest lock mail's link, Sign in, then press "Email me a link to set a new password": "If the email exists, a reset link has been sent"; open the reset link. Seen: `/auth/reset-password` without the token, the password rules above the fields; two different passwords give "The two passwords do not match. Type the same password in both fields."; `Owner-New-Pass!2026` twice lands on `/login` with "Your password was changed."; signing in with it works. Screenshot.
- [ ] **Step 9: Take-back.** `curl -s -X PUT http://127.0.0.1:8000/api/v1/users/me -H "Authorization: Bearer <A's token from a fresh curl login>" -H 'Content-Type: application/json' -d '{"email":"alice-new@example.com","current_password":"Owner-New-Pass!2026"}'`. A: sign in again and lock. Seen: the confirmation lists two addresses (both shown as `a***@example.com`) and the sentence about the second; two lock mails arrive, besides the email-change notice to alice@example.com. Open the lock mail to alice@example.com. Seen: "This link makes alice@example.com the account's email address again, replaces the password ..." Press Sign in. Seen: `/settings/sessions` with "Your account is unlocked and its address restored" and the authenticator sentence. Password sign-in now fails ("Login failed. Check your username/password ..."). "Forgot password?" with alice@example.com mails a reset link; setting `Owner-Back-Pass!2026` through it works. Screenshot the button page and the notice.
- [ ] **Step 10: Someone else's link.** B has not been signed in since the lock in Step 4 (and the locks in Steps 8 and 9 end every session anyway): first sign in to B as alice with `Owner-Back-Pass!2026`. Then request a sign-in link for walkadmin@example.com with curl and open it in B. Seen: "This link signs in to walkadmin@example.com. ..." and "This browser is signed in to alice. Continuing signs it in to the account of this link instead." Close the tab without pressing.
- [ ] **Step 11: Administrator unlock.** Sign A in as alice with `Owner-Back-Pass!2026` (the Step 9 reset signed it out), then lock alice again from A. B: sign in as walkadmin, open `/admin/server`. Seen: alice's row shows "Locked" and "Unlock". Press Unlock, enter a reason of at least 8 characters and the admin password, confirm. Seen: "Account unlocked" and the badge gone; alice signs in in A with `Owner-Back-Pass!2026`. Then open B's Active sessions page as walkadmin, press "Lock account" and cancel: the confirmation shows the administrator line. Screenshot the row, the dialog and the administrator line.
- [ ] **Step 12: The hosted-placeholder spec.** With the default-mode web app of Step 1 still on port 8080, in a shell where `NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE` is not set (the spec reads it for `hostedMode`): `(cd "$WT/apps/tldw-frontend" && TLDW_WEB_AUTOSTART=false TLDW_WEB_URL=http://127.0.0.1:8080 bunx playwright test e2e/workflows/hosted-placeholder-routes.spec.ts --project=chromium --reporter=line)`. `TLDW_WEB_URL` gives the base address and `TLDW_WEB_AUTOSTART=false` stops Playwright starting its own server (`playwright.config.ts:3-6`, `:59`); the spec's `authedPage` seeds a local single-user config and needs nothing else from the server. Pass: `6 passed`, one test per remaining entry (`/account`, `/billing`, `/billing/success`, `/billing/cancel`, `/signup`, `/auth/verify-email`), and no test for `/auth/magic-link` or `/auth/reset-password`. Any other result goes into the PR with its output; if no Playwright browser is installed, the spec goes into the PR as not run.
- [ ] **Step 13: A never-connected browser in quickstart (same-origin) mode.** Stop the web dev server and start it in quickstart mode: `cd "$WT/apps/tldw-frontend" && NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE=quickstart TLDW_INTERNAL_API_ORIGIN=http://127.0.0.1:8000 NEXT_PUBLIC_API_URL= bun run dev -- -p 8080` (the environment `next-config-quickstart-health.test.ts:6-13` uses; API calls then go to `http://127.0.0.1:8080/api/...` through the proxy). `curl -sI http://127.0.0.1:8080/auth/magic-link | grep -i '^referrer-policy'` prints `referrer-policy: no-referrer`. Browser C (a third profile that never opened the app): request a sign-in link for alice with curl and open it in C. Seen: "This link signs in to alice@example.com. ..." above the "Sign in" button and no token in the address bar; press Sign in: C lands on `/`, signed in as alice. If C shows "This browser is not connected to a tldw server yet", or Sign in does not sign it in, stop and report. It is a defect of this PR, not a known limit. Screenshot the signed-in page.
- [ ] **Step 14: Clean up.** Stop the three processes; `rm -rf "$TMPDIR/alw-live"`; `git status --short` in `$WT` shows nothing new.
- [ ] **Step 15: Close the Backlog task.** Only when every walk-through step (1 to 11 and 13) passed; a "stop and report" ends the task before this step. `task edit TASK-15698 -s Done --check-ac 10 --final-summary "<what changed, in the words of Behaviour changes>"`; stage with `git add -A backlog/tasks`; commit `chore(backlog): close TASK-15698 (TASK-15698)` with the trailer of Global Constraints. The screenshots AC 10 names go into the PR in Step 16.
- [ ] **Step 16: PR.** `git push -u origin feat/account-lock-webui`; `gh pr create --base dev --title "feat(authnz): account lock WebUI and admin UI (PR 3b, TASK-15698)" --body-file <body.md>`. Body: Behaviour changes; the owner decisions of 2026-11-28 and the settled hosted-distribution facts; Decisions the owner should see; "CI on PRs to dev runs syntax and static checks only (ADR-106); the test evidence is these local runs:" with every command of Task 8 Step 7 and its result, the PostgreSQL pass or skip lines, the Step 12 Playwright result, and what was not run (the hosted branch of `hosted-placeholder-routes`; the Playwright specs: the `page-inventory` smoke, `stage4-axe-high-risk-routes` on `/login`, `route-heading-governance`, the request budget); the walk-through steps with their screenshots; Known limits after this PR; "Change summary: waived by the owner for this PR (2026-11-27)"; the Claude Code line from the attribution reminder. Then the clean-subagent `/superpowers:requesting-code-review`, its outcome posted on the PR; never arm or mention auto-merge.

## Known limits after this PR

- The unspent token stays in the browser's history list (only the address bar and the session history entry are rewritten) and in the web server's and any proxy's access log until it is spent or expires: sign-in and unlock links after `MAGIC_LINK_EXPIRE_MINUTES` (15 by default, `settings.py:220-223`), reset links after one hour (`EP:2705-2709`).
- The hosted placeholder pages print `router.asPath`, token included (`RoutePlaceholder.tsx:22`); unchanged by this PR.
- Sentry is not loaded by the default dev server, `dev:turbopack`, `build`, `build:prod`, `build:dev` or the WebUI image: they build with Turbopack (`package.json:9`, `:11-14`; `Dockerfiles/Dockerfile.webui:52`), which does not load `sentry.client.config.ts`, and the app has no `instrumentation-client.ts` or `instrumentation.ts`, so `sentry.server.config.ts` and `sentry.edge.config.ts` load in no build. If Sentry is wired up there later, tokens in page URLs would be sent with its events unless the same `scrubTokens` is passed then.
- A Sign in pressed in the first moment after the page loads, in a browser that still holds a dead session, can be undone: the shell signs that dead session out (`_app.tsx:239-241`), and `logout()` clears the stored tokens whoever wrote them (`TldwAuth.ts:303-306`). The link is then spent and the account unlocked; signing in again works.
- Continuing on a browser signed in to another account replaces the stored tokens without signing that account out (`publishLogin` in `TldwAuth.ts`), so its server session stays live and counts toward its session cap until it expires or is signed out from Active sessions.
- The after-unlock notice depends on the link's `purpose` and `restore_email` claims; the server tests pin the names, but no test ties them to what the page reads, so a rename on the server with its tests updated removes the notice without a page test failing. In one case its text is wrong: a take-back link redeemed after a completed take-back, a new password and a second lock unlocks plainly, and the notice says the old password no longer works although the owner's new one does.
- A locked browser that is on a Settings route sees no notice until it opens another route: `/settings/*` is never pushed to `/login` (`_app.tsx:282-284`, `:368`).
- The extension's background worker does not end the session on a 423 `account_locked`; the user signs out in Settings. A lock from the extension lands on `/settings/tldw`, which says nothing about the lock. The Settings and onboarding forms show the locked sentence.
- Requests through the web-only `apiClient` (`apps/tldw-frontend/lib/api.ts`: notifications, VN, connectors, characters) get no locked handling of their own; the session ends at the next shared-client request (the shell re-checks on focus, `online` and config changes).
- The Settings "Magic link token" field (in the WebUI and the extension; the extension's only way to redeem a link) signs in after an unlock with "Login successful!" and shows no after-unlock notice; the user opens Active sessions to see suspended keys.
- Reloading `/auth/magic-link` or `/auth/reset-password` after the token was removed needs the mail link again.
- The "account locked" notice stays in this browser until the next successful sign-in, also when the account was unlocked elsewhere meanwhile. Its text holds either way: "This account was locked and this browser was signed out. If it is still locked, open the link in the "Your account was locked" email, or send a new one below. If you have already unlocked it, sign in." (the mail-failed variant says the unlock email could not be sent and to use "Send me a new link").
- A CSRF refusal on a route this PR does not exempt (for example an unauthenticated `POST /api/v1/auth/register`) is answered by the middleware before CORS, so the 403 carries no `Access-Control-Allow-Origin` and a cross-origin page reads it as "Could not reach the server" (walk-through defect 1; checked with a test client on the register route).
- "Forgot password?" and "Send me a new link" show the server's generic answer even when nothing can arrive (`EMAIL_PROVIDER=mock`); lock itself is not offered then.
- A lock whose mail reached only some recipients reports only those (`sent_to` and `email_sent` count delivered mails, `account_lock.py:574`, `:616`); a partial failure is not shown.
- A failed API-key list (any error, including the 403 every unverified account gets) hides the suspended-keys section; right after an unlock that looks like "no suspended keys" until the next visit.
- The email verification link still lands on a placeholder page; an unverified owner cannot lock and is told that signing in once with an emailed sign-in link verifies the address.
- No change-password form, no page for a user's own API keys beyond the suspended ones, no Revoke for a suspended key, and no MFA page (an authenticator an intruder enrolled is removed by an administrator; TASK-15680).
- `admin-ui/` shows nothing about a lock (TASK-15699).
- The hosted overlay has its own auth pages and gets none of this PR's pages; its patch stack needs a rebase over seven shared files at its next intake (Global Constraints); its own magic-link page still redeems on load, does not name the account, and nothing in it handles a 423 `account_locked`.
- There is no SSO (OIDC) code in the frontend, so the server's SSO refusal text (`Sign-in expired. Please sign in again.`) needs nothing here.
- Without `PUBLIC_WEB_BASE_URL`, ordinary sign-in links go to `{BASE_URL}/magic-link` and reset links to `{BASE_URL}/auth/reset-password` on the API host, where no page answers; unchanged. Lock needs `PUBLIC_WEB_BASE_URL`, so unlock links always use `/auth/magic-link` (or `PUBLIC_MAGIC_LINK_PATH`).
- Scheduled tasks and queued jobs keep running for a locked account until PR 4; the confirmation says so.
- Every limit in ADR 104 "Known limits" stands.

## Not verified

- Whether every administrator's access token carries `role: "admin"` (rights can also come from RBAC role assignments); the confirmation's administrator line is advisory only. Who may unlock an administrator depends on `enforce_admin_user_scope` (platform administrators always; others by org hierarchy, `admin_scope_service.py:48-80`), hence the line's wording.
- That the Python 3.12 `smtplib` client accepts the sink's single-line `250 ok` answer to `EHLO` (the walk-through's first mail shows it); Mailpit is the fallback.
- The disk cost of `bun install` in the new worktree, and whether the main checkout's install could be shared instead.
- `hosted-placeholder-routes` runs once, in Task 9 Step 12, against the walk-through's self-hosted app; its hosted branch (`NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE=hosted`, both auth entries kept) is not run. These Playwright specs are not run locally: the `page-inventory` smoke, `stage4-axe-high-risk-routes` on `/login`, `route-heading-governance` and the request budget. That no request is added to `/notes` or `/chat` rests on reading the change.

## Review history

- 2026-11-28, one independent review against `644109ac2d` (`2026-11-28-account-lock-webui-review.md`, kept out of the repo): ready after one blocker and eight should-fix points; the coordinator ruled on each. What changed:
  - B1 (one press signs a victim into someone else's account): the page decodes the token with the now exported `decodeJwtPayload` for display, names the address above the button, says what an unlock or take-back link does, and says when the browser holds another account's session; a token that does not decode gets a neutral line. Tests in Task 3.
  - The review's first extra question (drop the server change): done. No `MagicLinkTokenResponse`, no route or OpenAPI change, no verify-answer tests. The page reads `purpose` and `restore_email` (`=== true`, since every unlock link carries `restore_email`); costs under "Decisions the owner should see". The mail template line stays (Task 3) with one unit test in `test_email_service.py`. The old Task 1 became a Setup section; the tasks were renumbered, and the old Task 6 split into Tasks 5 and 6 as the review proposed.
  - S1 (token leaks): `Referrer-Policy: no-referrer` on `/auth/*` in `next.config.mjs` with a config test and a `curl -I` step; the Sentry scrub in a small helper used by the client, server and edge configs (narrowed to the client config in the re-check below); the wording is now "address bar and session history entry"; the history and access-log limit and the URL-fragment alternative are recorded. The review's claim that the Next app proxies `/api/*` holds only in quickstart mode (`next.config.mjs:148-150` returns no rewrites otherwise); static chunk requests carry the URL in every mode. The `<meta name="referrer">` belt was declined (the standalone server sends the header with the first response).
  - S2: the after-unlock notice travels in `sessionStorage` (`{"kind":"unlocked"}` or `{"kind":"taken_back"}`), read once and removed; no query parameter. The review's note that this drops the `MemoryRouter` change does not hold: `AccountLockControl` calls `useNavigate` and the shared UI's vitest uses the real `react-router-dom` (`apps/packages/ui/vitest.config.ts:14`), so the page test still needs a router.
  - S3: any failure of the key list hides the section silently; the review's evidence covered the 403, and a suspended key is inert, so no line is kept for other failures.
  - S4: a lock that ends without an HTTP answer or with a 5xx is checked once with `GET /api/v1/auth/sessions` (423 for a locked account's token, pinned by `test_account_lock_endpoint_sqlite.py:58-59`); the error copy promises nothing.
  - S5: the PostgreSQL verify-answer test it corrected no longer exists (ruling 2). The review was right that `PUT /users/me` mails a token-less notice first (`users.py:336`).
  - S6: replaced by `sends nothing for a request after the sign-out` (401 before any fetch, `request-core.ts:637-645`).
  - S7: `isServerUnreachableError` and `serverDetail` are exported from `auth-errors.ts`; the login test's mock is partial; the TldwAuth test model is `TldwAuth.target.test.ts:4-70`.
  - S8: the walk-through uses `Owner-Walk-Pass!2026`, signs in by address in Step 5, expects a "Last used" time and `127.0.0.1` in Step 6, and Step 8 re-locks to get the notice back.
  - Extra questions: the take-back notice gains the authenticator sentence; the lock confirmation gains the administrator line, read from the `role` claim of the access token the page already holds, no request.
  - The review's statement that in the already-unlocked case "the old sessions are dead" is right for sessions from before the earlier unlock, but sessions signed in after it stay live (only `_clear_once`'s own `_revoke_sessions`, `account_lock.py:265`, ends sessions), so the notice no longer says "every other session was signed out".
  - Minors applied: `EP:588` is the SSO callback (moot after ruling 2); fixed copy in `EmailLinkForm` and matching on `details.detail`, never the message; 422 maps to "Enter a valid email address."; the second listed address is the earlier one (masks keep only the first letter); partial mail delivery is a known limit; the button stays after a 503, a 5xx or a network error; a neutral 423 sentence (its citation corrected in the re-check below); `requiresH1: true` for both auth routes; `role="alert"`, `aria-invalid`/`aria-describedby`, "Unlock {username}" and an `sr-only` lock time; `useCallback` for the unlock handler; dynamic imports in the route files; Settings-route and extension known limits; the placeholder's `asPath` limit; `errorCode` moved into `session-identity.ts` and re-exported; a comment about the impersonation 423 at the request-core branch; the mock-provider limit; the password rules shown before typing; `try/finally` around the sign-out; `vi.restoreAllMocks()`; backticks in the user guide rows; Task 6 split.
  - Minors declined: none.
  - "Not verified" items the review settled from the code and that left the list: the default timeout (`utils/request-timeout.ts:48`, `:93-95`), what the key list returns (`api_keys_repo.py:526-575`, `:1495-1516`), that `create_admin` writes no file, and that `Modal.confirm` keeps OK loading on a promise (`ActiveSessionsSettings.tsx:109-117`).
- 2026-11-28, re-check after revision (same review file): B1 and S1 to S8 resolved, no new blocker, one new should-fix (N1) and eleven minors. What changed:
  - N1 (the Sentry scrub edits configs the build may not load), settled from the code: no `instrumentation.ts` or `instrumentation-client.ts` exists in `apps/tldw-frontend`; nothing imports `sentry.server.config.ts` or `sentry.edge.config.ts`; `withSentryConfig` applies only with `NEXT_PUBLIC_SENTRY_DSN` (`next.config.mjs:266-280`); the installed `@sentry/nextjs` 9.47.1 injects `sentry.client.config.ts` only through its webpack config (`build/cjs/config/webpack.js:328-329`, `:414-450`, `:542-547`) and says Turbopack does not load it (`:334`). The default dev server, `build`, `build:prod` and the WebUI image use Turbopack (`package.json:9`, `:12-13`; `Dockerfile.webui:52`); `dev:webpack` and `compile*` use webpack (`package.json:10`, `:15-17`). So one path loads Sentry: the browser config in webpack builds with the DSN set. The scrub stays only there, with its tests; the server and edge edits are gone; the records, the acceptance criterion and Behaviour changes say where it applies; the Turbopack and server-side gap is a Known limit; the "Not verified" Sentry item is settled and removed. The scrub now walks strings with a cycle guard instead of a JSON round trip and also catches a bare leading `token=` (both from the re-check).
  - The 423 citation: "a take-back link to the current address whose window closed, or whose window closed between the check and the redemption", the link already spent; a take-back link to an address the account no longer has gets 400 before it is spent. The neutral sentence stays.
  - Ruling 4: Task 9 Step 2 (default mode) and the new Step 12 (quickstart mode) check that the mailed link works in a browser that never connected, with what must be seen and "stop and report, a defect of this PR" on failure; the "Not verified" item now points at them.
  - m1 applied: "server not configured" is checked before the network branch on the magic-link page and in `EmailLinkForm`, with a test.
  - m2 applied: the notice says "the list below", and the take-back body starts "The address the link was sent to".
  - m3 applied: `sessionStorage.clear()` in the page test's `beforeEach` and `vi.restoreAllMocks()` in an `afterEach`.
  - m4 applied: the refresh-failure result carries the refresh error's `details` (`request-core.ts:1045-1053`), pinned by the extended web-refresh test.
  - m5 applied as a Known limit (the shell's own sign-out of a dead session can undo an early Sign in); disabling the button until the shell resolves auth was declined, because a public route has no access to the shell's auth state.
  - m6 applied as a Known limit (the replaced account's server session stays live).
  - m7 applied: `decodeJwtPayload` decodes the payload bytes as UTF-8, in the decoder itself (ASCII payloads, which its other callers read, decode as before), with a test for a non-ASCII address.
  - m8 applied: the landing is `{ kind, at }` and is ignored after five minutes, with a test.
  - m9 applied: Step 10 signs B in as alice first; Steps 9 to 11 name the password set in Step 9.
  - m10 applied: the referrer test passes `(mode, internalOrigin)` and runs for `self_host` and `quickstart`.
  - m11 applied: any `purpose` other than none or `account_unlock` (an administrator's step-up link) gets the neutral line, with a test.
  - Minors declined: none (m5's alternative fix only, as said).
- 2026-11-28, owner answers:
  - Question 1 (password reset pages): yes. Task 4 and the "Email me a link to set a new password" button are built; every conditional on it is removed.
  - Question 2 (`admin-ui/`): yes, as recommended. Only `ServerAdminPage.tsx` in this PR; Task 8 files `TASK-15699`.
  - Question 3 (hosted distribution): settled by the coordinator's read of the private overlay. It keeps its own auth pages, so this PR changes nothing for hosted users; its patch stack touches seven files this plan changes (new Global Constraints line: keep those edits small and local); its magic-link page and missing 423 handling are its own to fix. Recorded under "Decisions the owner should see" and Known limits; the "Not verified" item is removed.
  - No question is open.
- 2026-11-28, pre-flight scan before execution (`.superpowers/sdd/2026-11-28-account-lock-webui/preflight.md`, kept out of the repo), 30 findings, every one confirmed against the plan and applied under the coordinator's rulings. What changed, by finding:
  - 1: Task 8 Step 8 checks ACs 1 to 9 and leaves the status alone; the new Task 9 Step 15, after the walk-through and before the PR, checks AC 10, sets TASK-15698 to Done with its final summary and commits; Task 9's intro says it commits only that.
  - 2: the `<n>` placeholder is gone; Task 8 Step 8 spells out `--check-ac 1` to `--check-ac 9`.
  - 3: the commit rule covers Tasks 1 to 8 and names the two exceptions (Setup's plan commit predates the id; Task 9 commits only the Backlog close).
  - 4: Task 5's locked path catches and drops a failed `logout()` (the account is locked on the server; the local sign-out is clean-up), so `onOk` never rejects; the failing-`logout()` test stays.
  - 5: Task 7's strings go under `admin.users` in `settings.json` (`:777-780`) with English `t()` fallbacks; `settings.json` joins Task 7's Files and Step 3.
  - 6: Task 3's spec edit names only `/auth/magic-link`; Task 4 does the same for `/auth/reset-password`, stated in its own text.
  - 7: one sentence of precedence (no readable `email` gives the neutral line whatever the other claims say), and a new Task 3 test for an unlock link without an address.
  - 8: Task 1 says the stored notice value is the notice string itself.
  - 9: Setup Step 5, Global Constraints and Task 8 Step 7 name the two baseline files and their recorded counts (0 and 0); the count stays 0.
  - 10: `AccountLockControl` is listed as produced in `AccountLockControl.tsx`.
  - 11: the Cancel, under-8-characters and two "renders nothing" tests gain the actions and the "after the call settles" wait that let them fail.
  - 12: the tests that pass before their change (`keeps a 423 without the code generic`, the four `does not tell the runtime` cases, and Task 6's crafted-query and refused-storage tests) are marked as guards with the reason each is kept; Task 1 Step 2's expected failures are corrected.
  - 13: Task 1's dropped hook failure and Task 6's silent list failure state their reasons in their own text.
  - 14: one hook, `useLinkToken(path)` in `apps/tldw-frontend/routes/use-link-token.ts`, produced and tested by Task 3 (`__tests__/hooks/use-link-token.test.tsx`) and consumed by Task 4; added to the Files map, both tasks' Files and Interfaces, and the static-import list.
  - 15: the server-text rules now read "Refusals use fixed copy only" (Task 2) and "the one refusal on these pages that shows server text" (Task 4).
  - 16: the four refusals gain a next step: "Ask your administrator.", "Reload the page to try again.", "Type the same password in both fields." and "The list below is reloaded; restore any key still in it that you created."; Task 9 Step 8 quotes the new password line.
  - 17: `SESSION_REPLACED_MESSAGE` is a plain English constant in `session-identity.ts:6-7`, rendered by `routes/login.tsx:86`; the two locked-notice constants stay beside it, and the i18n Global Constraint names that exception.
  - 18: Global Constraints say line numbers are at `644109ac2d` and an anchor in a file an earlier task changed is found by its name.
  - 19: Task 3 says the readiness gate stays mounted, as for `/login`.
  - 20: the spec can run against a running app (`playwright.config.ts:3-6`, `:59`, `:63`); the new Task 9 Step 12 runs it against the walk-through's self-hosted app; Tasks 3 and 4, Not verified and the PR step say its hosted branch is not run. Later Task 9 steps are renumbered (13 to 16).
  - 21: `AccountLockControl.test.tsx` clears `localStorage` before each test.
  - 22: Task 4 consumes `EMAIL_LINK_TIMEOUT_MS` and `isAccountLockedError` (and Task 3's `useLinkToken`).
  - 23: Task 6 says `renderPage(entry)` renders in `MemoryRouter initialEntries={[entry]}` and returns the render result.
  - 24: the Backlog constraint says TASK-15698 was created in Setup and Task 8 creates TASK-15699 with that explicit id.
  - 25: Setup Step 3 reads "`git add` the plan, then `git diff --cached --check`" (Setup was already done; the text is corrected for accuracy).
  - 26: Task 3's commit subject names the lock mail's token-field line.
  - 27: Task 9 Step 11 signs A back in with `Owner-Back-Pass!2026` before it locks.
  - 28: Mailpit is the fallback when the sink fails, not an owner preference.
  - 29: Behaviour changes say "where a new link can help"; Task 8 Step 8 rewords AC 1 the same way with backlog-py (remove and re-add, with AC 10 kept last).
  - 30: Behaviour changes say "through the shared client".

## Changes during execution

- The after-unlock notice mentions suspended keys only when the key list shows at least one (Task 6 fix round).
- `magic-link/request`, `magic-link/verify`, `forgot-password` and `reset-password` are exempt from the CSRF check (`excluded_paths` in `csrf_protection.py`), like login and refresh: with CSRF on, the multi-user default, they answered 403 to the WebUI. The plan missed it because nothing ran the pages against a live server before execution; the walk-through found it.
- A browser with no stored connection connects itself before a link request: `routes/link-connection.ts` writes the deployment's own server (the app's origin in quickstart mode, otherwise the seeding's `tldwServerUrl` hint) with `multi-user`, as a Settings Save does, and the request runs with that target. That also lets `/login` show "Your password was changed." after a reset in such a browser, so that limit is not recorded.
- The link page names the account only when the `email` claim has the shape of an email address (the `EMAIL_SHAPE` the sign-in page uses, now exported by `EmailLinkForm.tsx`) and at most 254 characters.
- The locked notice is reworded so it stays true after an unlock elsewhere.
- Active sessions reads a server time without a zone designator as UTC (the sessions' `created_at` and `last_activity`, the keys' `created_at`).
- `hosted-placeholder-routes.spec.ts` expects the path once: `RoutePlaceholder` has shown it once when the planned and requested paths match since #2897.
- The live walk-through ran before the final fix wave and was repeated after it, with CSRF on for the whole run and with browsers that never connected in the default and quickstart modes: every step passed. Both spec files of Step 12 ran (`hosted-placeholder-routes` 6 passed; `route-heading-governance` 8 passed, which covers primary-navigation routes only, not the two auth pages).
- The `tldwServerUrl` hint is not only a build-time address: the seeding prefers the server this browser last saved (`tldw-api-host`) and falls back to `NEXT_PUBLIC_API_URL`, then `http://127.0.0.1:8000`.
- The reset page's "server not configured" refusal says the browser is not connected, as the link page does (pre-PR review).
- The branch was rebased onto `dev` before the final test runs, and `Docs/Published/ADR/109-watchlists-partial-runs.md` with the mirror's ADR README is refreshed in its own commit: `dev` added ADR 109 without its mirror, which fails three tests in `tests/Docs`. Unrelated to the lock.
- AC 10 of TASK-15698 no longer requires the screenshots to be in the PR: the PR lists each step's result, and the screenshots are attached to it or named in it.
