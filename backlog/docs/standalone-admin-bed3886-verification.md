---
id: DOC-15
title: Standalone admin WebUI verification and remaining gaps at bed3886c
---

The audit used the frozen Bun lockfile, Next 16.2.2, Vitest 4.0.18, Node 22.16.0 for the final unit runs, Playwright 1.65.1 and Chromium revision 1255. The input commit was `bed3886c14f123f6ce5b30ef760b64337e71225e`. JWT and opt-in key sessions used separate disposable SQLite, Jobs, alerts, backup and per-user directories. The recorded tests used synthetic identities.

## Run results

| Run | Result | Scope |
| --- | --- | --- |
| Real-backend production build | Passed | Compiled the pinned Next app, dynamic routes and proxy. |
| Full Vitest and Testing Library | 795 passed, 40 failed in 150 files | 134 files passed and 16 failed. The table below accounts for all failures. |
| Focused Vitest | 37 passed in 10 files | Role matrix and comparison, local auth and proxy handlers, shared resource and related guard/dialog patterns. |
| `test:a11y` | 44 passed, 2 failed in 7 files | Dashboard, Audit, Data Ops, Monitoring and Users passed their five explicit serious/critical axe checks. The two failed assertions concerned custom time-range controls and dormant accounts. |
| `chromium`, four stock mocked flows | 4 passed | Password and mocked MFA completion, opt-in API-key session, protected user dialog and webhook control plane. |
| `chromium`, four additional production-browser observations | 4 passed | Matrix reads and keyboard control with two datasets, reset-dialog Escape/focus and manifest icon responses. The tests recorded the observed behavior, including defects. |
| `chromium-real-jwt`, stock suite plus directory contract | 27 passed, 1 skipped | 26 stock cases and the directory comparison passed. The key login case is exclusive to the other project. |
| `chromium-real-single-user`, stock suite plus directory contract | 2 passed, 26 skipped | The stock key-login/debug redirect and the directory comparison passed. The other 26 stock cases explicitly require JWT. |
| Focused replay during PR review | 2 passed in JWT and 2 passed in single-user | Executed the two cases printed below on a disposable checkout of the audited commit. They verify the Users contract and the Registration guard against direct backend reads. |
| Complete route sweeps | 46/46 per run | Standard JWT at 1280 px, opt-in key at 390 px and an additional elevated-label JWT comparison. All 138 HTML documents returned 200. See the [route ledger](standalone-admin-bed3886-routes.md). |
| Additional component probes | 10 observations reproduced | Six operations cases, two shared-resource races, an identity race and a four-of-five bulk role result. These used deterministic test doubles. |

Counts from the stock Vitest and accessibility commands overlap. Neither standard authenticated route sweep observed document-level horizontal overflow or an uncaught browser error during initial load. Tables can scroll internally. This coverage does not establish keyboard or responsive behavior in every dialog and state.

## Operator actions exercised

- The real JWT login established a session and the authenticated current-user proxy read succeeded. The stock tests distinguished owner and ordinary admin access on Debug and denied a non-admin on Monitoring. The single-user project reached Debug through opt-in API-key login. MFA challenge completion used a mocked upstream. A deferred identity result repopulated the component after sign-out.
- At 390×844 in Chromium, Space toggled a named matrix cell with both two and twelve roles. The lower search retained a nonmatching cell, and the page contained an unnamed Back button. A five-target role-change fixture committed four writes, reported one failure and cleared that user’s selection.
- Enter opened the reset-password confirmation with the current-password field visible. After Tab, Escape closed the dialog and sent zero writes. Focus landed on BODY. A separate Data Ops component previewed subject A and then submitted an erasure record for subject B without another preview. The backend queues manual review.
- Real JWT created a backup schedule, saw it after reload, triggered its scheduler and exercised the non-platform denial. Other stock cases covered DSR access request persistence and invalid subjects, persisted monitoring rule/assignment changes, AI and compliance panels, Dependencies and webhook controls. Some assertions check a section heading or an explicit error state. The dependency inventory itself returned 500 in both modes.
- The real Users request with limit=200 returned 422 and the comparison request with limit=100 returned 200, in both auth modes. Each organization list returned a paginated object. Both standard fixtures showed the Registration page’s access-denied message with zero H1 elements and zero failed proxy reads. The fresh review probe requested registration settings and codes directly in each session and received HTTP 200 from both endpoints before checking the denied page. The standard JWT Debug page also displayed its expected access restriction. Both real sweeps also saw 405 for a valid role’s detail and per-user rate-limit GET, and 404 for Jobs SLA reads.
- Component measurements recorded 1,030 context reads on Resource Governor, two initial monitoring history reads plus one after Pause, and 36 Jobs reads for five edits plus Apply. A stale telemetry exception displayed an empty queue. A synthetic 52-match log query stopped at 25 rows.
- Execution of the pinned server models showed provider budgets disappear during validation, an enabled-only ACP update lacks required fields, a rename introduces null scope defaults, and missing ACP cost data becomes zero. Hosted invoices and external providers were outside these model checks.

## Failing stock suites

Node 22.16.0 and an independent run with native Node web storage disabled both produced 40 failures. A failing expectation was treated as product evidence only when its cause could be verified.

| Suite under `admin-ui/` | Failed | Observed assertion or setup |
| --- | ---: | --- |
| `lib/navigation.test.ts` | 2 | Navigation section order and Resource Governor grouping differed. |
| `components/api-keys/UnifiedApiKeysTable.test.tsx` | 1 | A row element expected to disappear remained in the document. |
| `components/dashboard/AlertsBanner.test.tsx` | 2 | Expected top-alert text and an acknowledgement control were absent. |
| `components/dashboard/StatsGrid.test.tsx` | 3 | Three viewport snapshots differed. |
| `app/__tests__/global-error.test.tsx` | 1 | Retry-button class differed. |
| `app/debug/page.test.tsx` | 1 | Expected two matching items and found one. |
| `app/byok/__tests__/page.test.tsx` | 5 | Missing ConfirmProvider in the page harness. |
| `app/flags/__tests__/page.test.tsx` | 1 | The expected Enabled control was absent. |
| `app/plans/__tests__/page.test.tsx` | 8 | Missing ConfirmProvider in the page harness. |
| `app/resource-governor/__tests__/page.test.tsx` | 9 | Missing ConfirmProvider in the page harness. |
| `app/monitoring/__tests__/page.test.tsx` | 1 | The custom range selection did not expose Custom Start to the harness. |
| `app/security/__tests__/page.test.tsx` | 1 | Expected score calculation was absent. |
| `app/usage/__tests__/page.test.tsx` | 1 | Expected Prompt Tokens column heading was absent. |
| `app/users/__tests__/page.test.tsx` | 1 | Three users with no last-login timestamp received a Dormant label. |
| `app/organizations/[id]/__tests__/page.test.tsx` | 2 | Expected member-search field was absent. |
| `app/users/[id]/__tests__/page.test.tsx` | 1 | Expected permission filter was absent. |

## Reproduction

From `admin-ui/`, use the frozen dependencies and run `bun run test`, `bun run test:a11y` and `bun run build:real-backend`. The focused selection included `app/roles/matrix`, `app/roles/compare`, `app/api/auth`, `app/api/proxy` and the shared resource/guard/dialog test patterns. Use `playwright test --project=chromium --workers=1` with its configured mock API. Run `test:real-backend:jwt:run` and `test:real-backend:single-user:run` separately using the repository’s disposable backend fixture.

The seven handler test suites passed 34 cases, covering API-key login (4), password login (2), MFA (1), logout (1), proxy behavior (16), liveness (2), and readiness (8).

The initial Node 25 run encountered native web-storage incompatibility and a missing CI reporter in the sparse checkout. The complete Node 22 run superseded those counts. Turbopack required its local compiler port. The first JWT fixture boot needed the repository’s `apps/mcp-unified/src` on its import path. One initial mocked key-login test used the real build’s API address. It passed when the mock API address was compiled into the development server.

Temporary probes used repository Playwright fixtures and Testing Library mocks. The signed-in route sweeps navigated to every manifest page, collected initial downstream response statuses and document width, and used returned fixture IDs where available. Bandit scanned the Backlog directories and found zero Python source lines.

## Repeating the audit probes

The custom checks used disposable copies of the pinned checkout. The stock commands above run the maintained tests. To repeat the additional measurements, add the following cases locally at `bed3886c14f123f6ce5b30ef760b64337e71225e`. Use the frozen `admin-ui` dependencies and run all commands below from `admin-ui/`.

### Directory contract and real-browser sweep

Save these two read-only cases as `tests/e2e/real-backend/audit-contract.spec.ts`. They use the repository’s seeded session and the browser context’s cookies and report statuses and shapes only.

```ts
import { expect, test } from './helpers/fixtures';

test('compares the Users request with the supported directory contracts', async ({ page, seededSession }, info) => {
  const mode = info.project.name === 'chromium-real-jwt' ? 'jwt_admin' : 'single_user_admin';
  await seededSession.as('admin', mode);
  const list = page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/proxy/admin/users' && response.request().method() === 'GET',
  );
  await page.goto('/users');
  const response = await list;
  expect(new URL(response.url()).searchParams.get('limit')).toBe('200');
  expect(response.status()).toBe(422);
  expect((await page.request.get('/api/proxy/admin/users?limit=100')).status()).toBe(200);
  const directory = await page.request.get('/api/proxy/admin/orgs');
  expect(directory.status()).toBe(200);
  expect(Array.isArray((await directory.json()).items)).toBe(true);
});

test('distinguishes the registration guard from its two direct API reads', async ({ page, seededSession }, info) => {
  const mode = info.project.name === 'chromium-real-jwt' ? 'jwt_admin' : 'single_user_admin';
  await seededSession.as('admin', mode);
  const settings = await page.request.get('/api/proxy/admin/registration-settings');
  const codes = await page.request.get('/api/proxy/admin/registration-codes?include_expired=false');
  expect(settings.status()).toBe(200);
  expect(codes.status()).toBe(200);
  await page.goto('/users/registration');
  await expect(page.getByText(/permission to access this page|access denied/i).first()).toBeVisible();
  await expect(page.locator('h1')).toHaveCount(0);
});
```

```sh
bun run build:real-backend
bunx playwright test tests/e2e/real-backend/audit-contract.spec.ts --project=chromium-real-jwt --workers=1
bunx playwright test tests/e2e/real-backend/audit-contract.spec.ts --project=chromium-real-single-user --workers=1
```

For the sweep, add a separate test using the same fixture and a 300-second timeout. Enumerate the 46 `app/**/page.tsx` entries in the manifest, including `app/page.tsx` as `/`. Run once per auth mode. For the third run use `seededSession.as('super_admin', 'jwt_admin')` in the JWT project. Set the viewport to 1280×900 for JWT or 390×900 for the key fixture.

1. Resolve `[id]` using the seed’s admin user and the first IDs returned by `/admin/orgs`, `/admin/orgs/{id}/teams`, `/admin/roles` and `/voice/commands` through `/api/proxy`. If the organization list returns no item, fall back to `seed.fixtures.organizations?.[0]?.id` from the result of `seededSession.as(...)`. Use that resolved organization to request its teams. For truly missing records, use a nonexistent fixture ID and mark the visit as missing-record coverage.
2. Before each navigation, attach a `page.on('response')` listener for paths starting `/api/proxy/` and a `page.on('pageerror')` listener. Count every proxy response, then group HTTP 400 and above by pathname and status. Replace numeric IDs with `{id}` when reporting. Remove both listeners after each route.
3. Navigate using `waitUntil: 'domcontentloaded'`. Wait 380 ms, then sample until proxy traffic has been quiet for 240 ms or an additional 1,800 ms has elapsed. Record document status, whether the requested pathname remained, H1 count, page-access restriction text and `document.documentElement.scrollWidth - innerWidth`. A bounded initial visit cannot establish a long-run request rate.
4. Check `/users/registration` for a permission-denied message even when there were zero failed data reads. Check `/debug` with each standard fixture. On `/invitations` compare `/admin/orgs` 403 counts in the elevated-label JWT session with the total traffic under each standard session. The audit observed 67 such denials among 69 responses in the elevated-label visit and four total responses in each standard visit.

### Mocked Chromium and component probes

Use `tests/e2e/smoke-helpers.ts` with the `chromium` project. Put custom mocked cases under `tests/e2e/` and run `bunx playwright test tests/e2e/audit-ui.spec.ts --project=chromium --workers=1` with the configured mock upstream. After `installAdminApiRoutes(page)` and `setAuthenticatedSession(page)`, register the more specific routes below. Set the viewport to 390×844.

- **Matrix.** For each of 2 and 12 roles, intercept `**/api/proxy/admin/roles`, `**/api/proxy/admin/permissions` and `**/api/proxy/admin/roles/*/permissions`. Return roles with consecutive IDs and names `Role 1`, `Role 2`, etc., two permissions named `read:users` and `write:users`, and an empty grant list for each role. Increment separate counters per response. Open `/roles/matrix`, focus the checkbox named `Toggle read:users for Role 1` and press Space. Type a nonmatching value into the textbox named `Filter permissions`. The cell remained visible. The two counter triples were `(1, 1, 2)` and `(1, 1, 12)`.
- **Focus and manifest.** Open `/users/42` in the same mocked session, enter a disposable value in the temporary-password field, focus Reset password and press Enter. Verify the current-password input is visible, press Tab then Escape, and compare `document.activeElement` with the trigger. Count proxy POSTs from before the dialog opens. The audit saw `BODY` and zero writes. Separately GET `/manifest.webmanifest`, then GET each `icons[].src` and record the status.

For the remaining probes, copy each named existing suite to a new `*.test.tsx` file in the same directory and preserve its mocks and providers. Create a fresh test for the identity case. Run `bunx vitest run <copied-suite> -t <case-name>`. Where the stock harness omits `ConfirmProvider`, use the actual provider or its suite-compatible test double so the page reaches the action under review.

| Fixture | Inputs, action and observed result |
| --- | --- |
| Users (`app/users/__tests__/page.test.tsx`) | Return five selectable users from `getUsers`. Make `updateUser` resolve for four and reject the fifth. Select all five, choose the admin role, and click Assign Role. Five attempts produced a 4-updated/1-failed notification and cleared the fifth checkbox. |
| Shared resource hooks (`lib/use-resource-state.test.tsx`, `lib/use-paged-resource.test.tsx`) | Use Testing Library `renderHook`, separate deferred A/B promises and `act`. Resolve B before the old A after rerendering with the new loader. `useResourceState` displayed A. For `usePagedResource`, start a manual reload at A, switch to B with total 3, then resolve the old reload with total 1. The old row replaced B. |
| Identity (new `components/permission-provider.audit.test.tsx`) | Import `PermissionProvider` and `usePermissions` from `./PermissionGuard` in the new component test. Render `usePermissions` under `PermissionProvider` with `getCurrentUser` pending. Make `hasStoredAuth` false, fire the subscribed auth-change callback and assert the user is null. Resolve the old admin read and wait for state. The old user returned. |
| Resource Governor (`app/resource-governor/__tests__/page.test.tsx`) | Return 1,000 users in pages of 100 and 10,000 usage records in pages of 500, with matching totals. Count `getUsersPage`, `getUserOrgMemberships` and `getLlmUsage` separately until initial load settles. Observed counts were 10, 1,000 and 20. |
| Jobs (`app/jobs/__tests__/page.test.tsx`) | After mount, clear mock-call histories. Fire five distinct Domain edits, then Apply. The six data methods received 36 calls in total. In a separate case reject stale-telemetry loading and return the ordinary job list. The stale panel rendered “No stale jobs detected”. |
| Monitoring (`app/monitoring/__tests__/page.test.tsx`) | Use fake timers and a visible document. Count the history and primary metric loads after mounting, press Pause, and advance five minutes. History loaded twice initially and once more while paused, with zero additional primary metric reads. |
| System Logs (`app/logs/__tests__/page.test.tsx`) | Return 25 matching log rows and total 52 from `getSystemLogs`. Choose a row’s “View correlated logs” action or open `/logs?request_id=<fixture-id>` with their shared request ID. The search displayed 25 matches and did not expose the next page. |
| Data subject requests (`components/data-ops/DataSubjectRequestsSection.test.tsx`) | Preview erasure for fixture A, select media and check “I understand this action cannot be undone” for A. Change to fixture B and submit without another preview. Inspect the mocked create-request argument. It named B. This is a request for manual review. |

## Remaining verification

| Next workflow | Additional verification needed |
| --- | --- |
| `admin-ui/app/onboarding/page.tsx`, then subscriptions and revenue analytics | Hosted test tenant for checkout, paid invoices, subscription changes and provider prices. The OSS fixture exercised disabled/unavailable states. |
| `admin-ui/app/jobs/page.tsx` and `components/data-ops/MaintenanceSection.tsx` | Populated disposable jobs in multiple permitted domains, plus maintenance targets to check committed outcomes and safe retry in the real UI. |
| `admin-ui/components/OrgContextSwitcher.tsx` and its callers | Exercise deferred reads and permission changes with two selectable organizations after real directory normalization is repaired. Several unfavorable orderings already reproduced in components. |
| Login and external integrations | Real enrolled second factor, SMTP delivery, live provider validation, external callback delivery and hosted invoices. |
| Key inventory, Resource Governor and exports | Production-scale latency and peak memory. Current evidence quantifies requests, windows and bounds. |

The first remaining environment-dependent path is `admin-ui/app/onboarding/page.tsx` with a hosted test tenant. The tracking task records each source batch, its route/action evidence and task IDs.
