# Implementation Plan: Config-service extraction (TASK-13526)

Branch: `codex/13526-config-service-extraction`
ADR check: **ADR required: yes — `Docs/ADR/308-frontend-config-service-below-api-client.md` (Proposed).**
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
**Status**: Complete (3634108a75). On the unmodified tree the store already respected the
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
**Status**: Complete. First verified on dev `08c3ad3d20` with the services, store and
store-consumer suites (453 files / 9,628 tests). Rebased onto dev `6aa66903be` on 2026-12-11 and
re-verified in full on that base, with an untouched checkout of the same commit as the baseline
for every comparison:
- The rebased client applies the same 880 removals and 66 additions against `dev`'s client as
  the original did against the old base, in the same order; the service file is byte-identical.
- Static gates, as `frontend-required` runs them: WebUI typecheck, strict typecheck, shared-UI
  lint and hook enforcement (0 failures), import ratchet (4 cycles against 4 baselined, 2
  boundaries, 0 violations, 11 fixture tests), WebUI lint (0 errors, 196 warnings, unchanged),
  production Chrome extension build, quickstart production WebUI build with the bundle budget
  passing.
- The complete `packages/ui` suite (3,118 files / 36,114 tests) and the complete WebUI-owned set
  (231 files / 2,939 tests). No test fails here that passes on the baseline. A PR into `dev` gets
  no unit tests from CI: the `frontend-unit-tests` shards and the test, build and e2e steps of
  `frontend-required` are conditioned on `github.base_ref != 'dev'`, so these local runs are the
  unit-test evidence.
  - One suite failed to load because of this change, and only the complete run showed it:
    `useChatActions.saved-normal.integration` stubs `@/utils/safe-storage` without
    `safeStorageSerde`, and loading the store now constructs the config service. The stub is
    completed; the suite then matches the baseline (154 pass, the same 2 failures).
  - 35 `packages/ui` files (90 tests) and 9 WebUI files (9 tests) fail the same tests on the
    baseline: pre-existing on `dev`.
  - 4 `packages/ui` files (4 tests) pass in isolation, and `runtime-bootstrap.cross-tab` passes
    8 of 8 on both checkouts with its timeout lifted; they exceed 15 s under this machine's load
    (load average 45 to 105 from other sessions).
- `packages/ui` typecheck: 32 errors, identical (file, line, message) on the baseline, all in
  files this change does not touch. Not a required CI step.
- End to end, which `frontend-required` skips for PRs into `dev`: extension API-key persistence
  3 of 3 and WebUI API-key persistence 3 of 3 against this branch's builds. The single-user
  cookie lifecycle fails at `single-user-cookie-lifecycle.spec.ts:655` on this branch and on the
  baseline alike: pre-existing.
- Bundle, measured with the budget script on both checkouts: the shared `_app` shell is 574.5 KB
  gzip on `dev` and 580.2 KB here (+5.7 KB, 33 to 34 files), because the config service's own
  chunk (about 9.4 KB) now joins the shell. The API-client chunks stay outside the shared set in
  both builds and shrink from about 82 to 77 KB gzip; the connection store no longer loads the
  client for config. This is a boundary win, not a shell-size win.
- Not run locally: the UX smoke suites, the family-guardrails e2e, and the extension `bun:test`
  unit tests (that file fails at module load on `wxt/browser` on both checkouts).
- Eleven further test sites reached the client's private config through inline casts and were
  repointed at the service (cd2ca9b228).
- The proposed decision is now ADR-308. Open PRs also used its earlier numbers 152 and 160.

## Out of scope (recorded on TASK-13526 as follow-ups)
- `getCurrentBrowserSurface` / `getQuickstartWebUiServerUrl` remain duplicated in six other
  modules; only the client's copies move.
- `tldw-server.ts` still imports the client for `healthCheck` and provider config, so its three
  lazy importers stay lazy.
- Two WebUI routes (`auth-magic-link.tsx`, `link-connection.ts`) still load the client lazily only
  for `getConfig` / `updateConfig`; they can now import the service directly.
- `tldw-api-client.ownership-guard.test.ts` is already red on `dev`: the client gained the media
  methods `createMediaFileStreamToken`, `getDocumentNavigation` and `listAllAnnotations`, which
  the recorded inventory does not list. The mismatch is identical on both checkouts.
- The single-user cookie lifecycle e2e fails at `single-user-cookie-lifecycle.spec.ts:655` on
  both checkouts here (the recheck after logout sends nothing authenticated to the preserved
  remote server). Both runs were under heavy load; whether it passes unloaded was not established.
- Remaining ownership overlaps in `client-ownership.ts`, `getCharacter` root cause, vitest-config
  consolidation, font/locale subsetting, the `wxt/browser` bun-test quirk.
