# Implementation Plan: Sign-in routes load the config service, not the API client (TASK-13526)

Branch: `codex/13526-client-boundary-routes` (stacked on the TASK-13526 record branch, PR #5843)
ADR check: **ADR required: no.** The governing decision is
`Docs/ADR/308-frontend-config-service-below-api-client.md`: the connection-config lifecycle is a
narrow module below `TldwApiClient`. This slice finishes one of its listed follow-ups and sets no
new rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- `routes/link-connection.ts` and `routes/auth-magic-link.tsx` lazy-load the whole API client for
  `getConfig` / `updateConfig` only. The client statically imports all 13 domain mixins, so the
  sign-in routes fetch the full API surface to read one config object.
- `routes/login.tsx` needs the client for one thing the service does not own, first-run discovery
  (`getFirstRunMetadata`), and that call runs only for an unconnected single-user browser.
- Three suites steer these routes through a fake `tldwClient`; they move with the change.
- `__tests__/pages/auth-links-never-connected.test.tsx` uses the real client and resets the
  module registry before every test so each test gets a fresh config cache. It keeps working
  unchanged as long as the routes keep resolving the service at call time.

## Stage 1 — Tests first (red)
**Goal**: The three fake-client suites stub `@/services/tldw/config-service` instead, and fail while
the routes still load the client for config.
**Changes**:
1. `__tests__/hooks/link-connection.test.ts`: same fakes on `tldwConfigService`; the client module's
   `tldwClient` export throws when read.
2. `__tests__/pages/auth-magic-link.test.tsx`: same fakes on `tldwConfigService`; same guard.
3. `__tests__/navigation/login-page.test.tsx`, `__tests__/pages/login-page.test.tsx`: config fakes
   on the service; the client mock keeps only `getFirstRunMetadata`.
**Success Criteria**: the suites fail for the intended reason (route read the client) before the
route change and pass after it.
**Tests**: the four suites above.
**Status**: Complete (5b72259b15). Before the route change: link-connection 5 of 5 failed with
"link-connection must read its config through tldwConfigService", pages/auth-magic-link 31 of 45
failed, pages/login-page 26 of 27 failed. navigation/login-page passes either way; its only config
case is "no config", which lands on the same outcome whether the read throws or returns null.

## Stage 2 — Routes (green)
**Goal**: The three routes resolve `tldwConfigService` where they resolved `tldwClient`.
**Success Criteria**: no behavior change in the routes; first-load JS of the three pages unchanged
against the base build.
**Tests**: Stage 1 suites plus `auth-links-never-connected`, `auth-reset-password`,
`hosted-placeholder-pages`, `use-link-token`, `app-layout`.
**Status**: Complete (5b72259b15), after one correction.

The first version imported the service statically. A production-build A/B against an untouched
base (`3f95571cfb`) showed that grows first-load JS: route-own chunks went from 20.0 to 41.7 KB
gzip on `/auth/magic-link` and from 147.0 to 153.4 KB on `/login`, because the bundler copies part
of the service's dependency closure into each route's first-load chunk. The routes now import the
service lazily, in the same place they lazily loaded the client. With that:

| First-load JS (gzip) | Base | This branch |
| --- | --- | --- |
| shared `_app` | 599.5 KB, 34 files | 599.5 KB, 34 files |
| `/login` route-own | 147.01 KB, 14 chunks | 147.04 KB, 14 chunks |
| `/auth/magic-link` route-own | 19.99 KB, 2 chunks | 19.93 KB, 2 chunks |
| `/auth/reset-password` route-own | 19.53 KB, 2 chunks | 19.47 KB, 2 chunks |

## Stage 3 — Verification
**Goal**: Evidence the change is safe to merge.
**Success Criteria**: typecheck (default and strict), shared-UI lint and hook check, import ratchet
and boundaries, WebUI lint, the Stage 1–2 suites, a production build, and the pages in a browser.
**Status**: Complete.

- All six static gates pass (import ratchet: 4 cycles against 4 baselined, 0 failures; boundaries:
  2 entries, 0 violations; WebUI lint 0 errors, 198 warnings, none in touched files).
- `bunx vitest run` on the nine suites: 9 files, 225 tests, all pass.
- `bun run build:prod`: compiled, bundle budget ok.
- Browser, production builds of base and branch served side by side, fresh tab each, unconnected
  browser, same stand-in backend: `/login` resolves the app's sign-in state and goes on to
  `/settings/tldw` on both (base 208 JS files, branch 206). On the branch nothing is fetched after
  first load while on `/login`.
- Not shown directly: the base fetching the client chunk on `/login`. The page redirects within
  about 1.5 s and the settings page's own chunks dominate the request log.

## Out of scope
- `services/tldw-server.ts`: reassessed, left as is. `TldwModels.ts` imports the client too and the
  module has 25 static importers; recorded in ADR-308's follow-up.
- The duplicated browser-surface helpers: next slice.
- Making `getFirstRunMetadata` a narrow call: it is a client method with its own error contract.
- Lead, not verified: on the untouched base, `/login` carries about 94 KB gzip of route-own chunks
  whose string content is 94 to 99 percent present in the shared `_app` shell. If that is duplicated
  shell code it is a build-configuration item of its own.
