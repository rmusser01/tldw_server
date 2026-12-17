# Implementation Plan: WebUI routes read config through the config service (TASK-13526)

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
  module registry before every test so each test gets a fresh config cache. A route that holds
  the service statically keeps the previous registry's instance; the suite has to import the page
  after the reset for the route and `tldwAuth` to share one service again.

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
**Status**: Not Started

## Stage 2 — Routes (green)
**Goal**: `link-connection.ts` and `auth-magic-link.tsx` import `tldwConfigService` statically;
`login.tsx` reads and writes config through the service and lazy-loads the client only inside the
first-run discovery branch.
**Success Criteria**: no behavior change in the routes; `auth-links-never-connected` passes with the
page imported after the registry reset; every suite that renders these pages passes.
**Tests**: Stage 1 suites plus `auth-links-never-connected`, `auth-reset-password`,
`hosted-placeholder-pages`, `use-link-token`, `app-layout`.
**Status**: Not Started

## Stage 3 — Verification
**Goal**: Evidence the change is safe to merge.
**Success Criteria**: typecheck (default and strict), shared-UI lint and hook check, import ratchet
and boundaries, WebUI lint, the Stage 1–2 suites, and a production build all pass.
**Tests**: as listed.
**Status**: Not Started

## Out of scope
- `services/tldw-server.ts` and the duplicated browser-surface helpers (the other ADR-308
  follow-ups): separate slices.
- Making `getFirstRunMetadata` a narrow call: it is a client method with its own error contract.
