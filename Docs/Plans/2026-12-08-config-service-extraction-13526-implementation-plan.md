# Implementation Plan: Config-service extraction (TASK-13526)

Branch: `codex/13526-config-service-extraction`
ADR check: **ADR required: yes — `Docs/ADR/160-frontend-config-service-below-api-client.md` (Proposed).**
Reason: it sets a durable module-boundary rule for `packages/ui` (the connection-config
lifecycle is a narrow module below the API client; shared-bundle modules depend on it, never on
`TldwApiClient`) and adds an enforced import boundary. ADR-069's Follow-up names the
workaround removal but governs only the contract package; nothing on record governs UI layering.

## Deep-read conclusions (2026-12-08, against dev `08c3ad3d20`)

- The workaround is still live and still load-bearing. It moved with the store to
  `apps/packages/ui/src/store/connection.tsx:10` and lazy-imports `TldwApiClient` 11 times.
  The client statically imports all 13 domain mixins, so any static import of it pulls the
  whole API surface into whatever chunk imports the store; 31 non-test modules import the store.
- The config lifecycle is self-contained in `TldwApiClient.ts` (lines 1797–2813): every touch of
  `config`, `storage`, `sessionStorage`, the initialization counters, `applyConfigState`,
  `publishConfigUpdated` and `syncConnectionServerUrl` is inside that block. The 13 domain
  mixins reach it only through the public `ensureConfigForRequest` / `getConfig` methods.
- The lifecycle's dependency closure is narrow and never imports the client at runtime: the four
  narrow modules that reference `TldwApiClient` (`single-user-credential`,
  `chat-account-boundary`, `chat-surface-scope`, `auth-connection-target`) do so with
  `import type`.
- The store needs `initialize`, `getConfig`, `updateConfig`,
  `clearManualSingleUserCredentials` and one domain call (`ragHealth`). It already statically
  imports most of the lifecycle's dependencies, and it already owns `apiSend` for its health
  probe.
- `applyConfigState`'s `baseUrl`/`headers` fields are write-only inside that method; its only
  observable effect is resetting `openApiCache` when the effective server URL changes.
- Production has one client (`tldwClient`); tests construct `new TldwApiClient()` 339 times and
  rely on a fresh config cache per instance.
- The delicate suites steer the *real* lifecycle through the client's public methods:
  `TldwApiClient.auth-commit.test.ts` replaces `client.initialize` with a fake that writes the
  instance's private `config` and reaches `storage` through an `internal` handle. The service
  must therefore keep (a) the private field names and (b) routing its internal
  `initialize`/`getConfig` calls through the owning client's public methods.

## Stage 1 — Import-boundary rule on the existing ratchet
**Goal**: Make "the store and the config service never statically reach the API client" an
enforced rule, using the resolution the import-cycle ratchet already performs.
**Changes**:
1. `apps/tldw-frontend/scripts/check-ui-import-cycles.mjs`: export `BOUNDARIES`,
   `findImportBoundaryViolations` and `checkImportBoundaries`; the CLI reports boundary
   failures alongside cycle failures (same required CI step, no workflow edits).
2. Fixture tests in `scripts/__tests__/check-ui-import-cycles.test.ts`.
3. Run the new rule on the unmodified tree first: the store's closure must already be free of
   the client (the dynamic import is lazy), which validates the premise before Stage 3.
**Success Criteria**: rule passes on unmodified dev for both entries; fixture tests red then
green for a direct import, a transitive import through the barrel, and a type-only import.
**Tests**: `scripts/__tests__/check-ui-import-cycles.test.ts`.
**Status**: Complete (172501aed1). On the unmodified tree the store already respected the
boundary, which confirmed the premise; a static client import in the store reports three
violations with real import chains.

## Stage 2 — `TldwConfigService` (behavior-preserving extraction)
**Goal**: Move the config lifecycle into `services/tldw/config-service.ts`; the client keeps
thin delegating methods with identical signatures.
**Changes**:
1. `TldwConfig` moves to the service module; `TldwApiClient.ts` re-exports the type.
2. `getCurrentBrowserSurface`, `getQuickstartWebUiServerUrl`, `isActiveCookieSessionConfig`
   move to `browser-networking.ts` (the leaf that already owns that concern);
   `TldwApiClient.ts` re-exports `isActiveCookieSessionConfig` for its three importers.
3. `TldwConfigService` owns `storage`, `sessionStorage`, `config`, the initialization counters
   and the lifecycle methods. It holds an optional host back-reference so internal lifecycle
   steps keep calling the owning client's public `initialize`, `getConfig`,
   `saveManualSingleUserCredential`, `clearManualSingleUserCredentials` and
   `hasNoWebUiConnectionConfiguration`.
4. `TldwApiClientBase` constructor takes a service (default: a fresh one, so ad-hoc clients keep
   per-instance state), attaches itself as host, and subscribes to effective-base-URL changes to
   reset `openApiCache`. The write-only `headers` field is dropped.
5. `export const tldwClient = new TldwApiClient(tldwConfigService)`: the exported client and the
   exported `tldwConfigService` singleton share one state.
6. Tests: new service tests (per-instance isolation, host routing, shared singleton, OpenAPI
   cache reset); the existing auth-commit, configuration-guidance, initial-configuration and
   request-scope suites pass with only the `internal` handle repointed at
   `client.configService`.
**Success Criteria**: every existing client suite green with no assertion weakened; client file
loses the lifecycle bodies; service closure free of the client (Stage 1 rule).
**Tests**: `services/tldw/__tests__/TldwApiClient.*`, new
`services/tldw/__tests__/config-service.*.test.ts`.
**Status**: Complete. The lifecycle moved by exact line range with a line-accounting check
(client 5,722 → 4,941 lines; service 871 lines). Before any test edit, 1,477 of 1,487 client
tests passed; the other 10 needed only the auth-commit suite's private-state handle repointed
at `client.configService` (no assertion changed), after which all 1,487 pass. Ten new service
tests and four for the relocated helpers; mutation checks confirm the host-routing, shared
singleton and change-notification tests fail when that behavior is removed.

## Stage 3 — Store consumes the service
**Goal**: Delete the dynamic-import workaround.
**Changes**:
1. `store/connection.tsx` statically imports `tldwConfigService` (and the `TldwConfig` type from
   the service module); the 11 `getTldwClient()` uses become direct service calls.
2. `ragHealth` goes through the store's existing `apiSend` seam on `/api/v1/rag/health`
   (non-OK throws, as the client method did).
3. Store tests that mocked or spied the *client* to steer the store are repointed at the
   service singleton; tests that mock the store itself or drive it through Playwright are
   untouched.
**Success Criteria**: no `import(` of `TldwApiClient` remains in the store; store suites green;
Stage 1 boundary rule green.
**Tests**: `packages/ui/src/store/__tests__/*`, the component/hook suites that mount the store.
**Status**: Complete. The store's 11 lazy client loads became direct service calls. Of 124
store and store-consumer suites, 119 passed with no edit; the five that steered the store
through client stubs now stub the service (64 + 15 + 9 + 3 + 15 tests, plus the 28 tests that
share the edited form harness). Where a suite gated or counted `apiSend` to track the
connection probe, that gate and count now exclude the knowledge read, which shares the seam.
A new store test fails if anything loads the client module while the store loads.

## Stage 4 — Verification and PR
**Goal**: Land as one reviewable PR against `dev`.
- `packages/ui` services + store suites; webui typecheck and strict typecheck; import ratchet;
  shared-UI lint; webui production compile with bundle budget; extension compile.
- Bandit: not applicable (TypeScript and one `.mjs` script; no Python touched).
- Human-written change summary required before merge (ADR-004).
**Status**: Complete. Against the baseline recorded on unmodified dev:
- packages/ui services, store and store-consumer suites: 453 files / 9,628 tests green
  (baseline 451 / 9,613, plus the 15 new tests).
- Webui-owned set: 171 tests green (baseline 167). The four suites sharing the edited form
  harness: 28 tests green.
- A sweep of every `__tests__/chat` suite under the web config: 1,592 of 1,597. The five
  failures were reproduced on a clean checkout of the base commit: four in
  `chat-settings.persistent-extension.test.ts`, which fails under the web config and passes
  under its own package config on both base and branch, and one load-induced timeout.
- WebUI typecheck, strict typecheck, shared-UI lint (196 warnings, identical to base), WebUI
  lint, import ratchet (4 cycles against 4 baselined, 2 boundaries, 0 failures), production
  Chrome extension build, quickstart production WebUI build with the bundle budget passing.
- Bundle, measured with the budget script's method on both checkouts: the shared `_app` shell
  is 569.0 KB gzip on base and 575.0 KB here (+6.2 KB, because the ~10 KB config service is
  now part of the shell). The API client chunk is outside the shared set in both builds and
  shrinks from ~78.8 to ~73.6 KB gzip; the connection store no longer fetches it for config.
- Eleven further test sites reached the client's private config through inline casts and were
  repointed at the service (af130681cc).
- The ADR is numbered 160: 152 was taken by four open PRs between reservation and opening.

## Out of scope (recorded on TASK-13526 as follow-ups)
- `getCurrentBrowserSurface` / `getQuickstartWebUiServerUrl` remain duplicated in six other
  modules; only the client's copies move.
- `tldw-server.ts` still imports the client for `healthCheck` and provider config, so its three
  lazy importers stay lazy.
- Remaining ownership overlaps in `client-ownership.ts`, `getCharacter` root cause, vitest-config
  consolidation, font/locale subsetting, the `wxt/browser` bun-test quirk.
