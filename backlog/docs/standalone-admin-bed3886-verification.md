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
| Complete route sweeps | 46/46 per run | Standard JWT at 1280 px, opt-in key at 390 px and an additional elevated-label JWT comparison. All 138 HTML documents returned 200. See the [route ledger](standalone-admin-bed3886-routes.md). |
| Additional component probes | 10 observations reproduced | Six operations cases, two shared-resource races, an identity race and a four-of-five bulk role result. These used deterministic test doubles. |

Counts from the stock Vitest and accessibility commands overlap. Neither standard authenticated route sweep observed document-level horizontal overflow or an uncaught browser error during initial load. Tables can scroll internally. This coverage does not establish keyboard or responsive behavior in every dialog and state.

## Operator actions exercised

- The real JWT login established a session and the authenticated current-user proxy read succeeded. The stock tests distinguished owner and ordinary admin access on Debug and denied a non-admin on Monitoring. The single-user project reached Debug through opt-in API-key login. MFA challenge completion used a mocked upstream. A deferred identity result repopulated the component after sign-out.
- At 390×844 in Chromium, Space toggled a named matrix cell with both two and twelve roles. The lower search retained a nonmatching cell, and the page contained an unnamed Back button. A five-target role-change fixture committed four writes, reported one failure and cleared that user’s selection.
- Enter opened the reset-password confirmation with the current-password field visible. After Tab, Escape closed the dialog and sent zero writes. Focus landed on BODY. A separate Data Ops component previewed subject A and then submitted an erasure record for subject B without another preview. The backend queues manual review.
- Real JWT created a backup schedule, saw it after reload, triggered its scheduler and exercised the non-platform denial. Other stock cases covered DSR access request persistence and invalid subjects, persisted monitoring rule/assignment changes, AI and compliance panels, Dependencies and webhook controls. Some assertions check a section heading or an explicit error state. The dependency inventory itself returned 500 in both modes.
- The real Users request with limit=200 returned 422 and the comparison request with limit=100 returned 200, in both auth modes. Each organization list returned a paginated object. Both real sweeps also saw 405 for a valid role’s detail and per-user rate-limit GET, and 404 for Jobs SLA reads.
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

The initial Node 25 run encountered native web-storage incompatibility and a missing CI reporter in the sparse checkout. The complete Node 22 run superseded those counts. Turbopack required its local compiler port. The first JWT fixture boot needed the repository’s `apps/mcp-unified/src` on its import path. One initial mocked key-login test used the real build’s API address. It passed when the mock API address was compiled into the development server.

Temporary probes used repository Playwright fixtures and Testing Library mocks. The signed-in route sweeps navigated to every manifest page, collected initial downstream response statuses and document width, and used returned fixture IDs where available. Bandit scanned the Backlog directories and found zero Python source lines.

## Remaining verification

| Next workflow | Additional verification needed |
| --- | --- |
| `admin-ui/app/onboarding/page.tsx`, then subscriptions and revenue analytics | Hosted test tenant for checkout, paid invoices, subscription changes and provider prices. The OSS fixture exercised disabled/unavailable states. |
| `admin-ui/app/jobs/page.tsx` and `components/data-ops/MaintenanceSection.tsx` | Populated disposable jobs in multiple permitted domains, plus maintenance targets to check committed outcomes and safe retry in the real UI. |
| `admin-ui/components/OrgContextSwitcher.tsx` and its callers | Exercise deferred reads and permission changes with two selectable organizations after real directory normalization is repaired. Several unfavorable orderings already reproduced in components. |
| Login and external integrations | Real enrolled second factor, SMTP delivery, live provider validation, external callback delivery and hosted invoices. |
| Key inventory, Resource Governor and exports | Production-scale latency and peak memory. Current evidence quantifies requests, windows and bounds. |

The first remaining environment-dependent path is `admin-ui/app/onboarding/page.tsx` with a hosted test tenant. The tracking task records each source batch, its route/action evidence and task IDs.
