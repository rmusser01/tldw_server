# Implementation Plan: One definition for the browser-surface helpers (TASK-13526)

Branch: `codex/13526-browser-surface-helpers` (stacked on `codex/13526-client-boundary-routes`, PR #5845)
ADR check: **ADR required: no.** The governing decision is
`Docs/ADR/308-frontend-config-service-below-api-client.md`, whose follow-up list names this
duplication. The slice removes copies of two helpers and sets no new rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- `services/tldw/browser-networking.ts` defines `getCurrentBrowserSurface` and
  `getQuickstartWebUiServerUrl`. It has no imports, so importing it cannot form a cycle.
- `getCurrentBrowserSurface` is also defined as a module-private copy in six modules:
  `hooks/useCanonicalConnectionConfig.ts`, `services/tldw-server.ts`,
  `services/tldw/recipe-request-snapshot.ts`, `services/tldw/browser-websocket.ts`,
  `store/connection.tsx`, and the WebUI's `extension/shims/runtime-bootstrap.ts`. A whitespace and
  comment-insensitive comparison finds five identical to the shared function and the sixth
  different only in brace style.
- `getQuickstartWebUiServerUrl` is copied in four modules. Two match the shared function; two
  (`store/connection.tsx`, `runtime-bootstrap.ts`) pass `pageOrigin` through a local
  `getCurrentBrowserOrigin()`, which returns the same `string | null` the shared function derives.
- Every one of the six modules already imports from `browser-networking`. No suite stubs that
  module, so there is no partial-mock hazard.

## Stage 1 — Guard test (red)
**Goal**: A test that fails while local copies exist.
**Changes**: `services/tldw/__tests__/browser-networking.single-source.guard.test.ts` scans
non-test sources under `packages/ui/src` and `tldw-frontend/extension/shims` and asserts each
helper's only definition is `browser-networking.ts`. Source-scanning guard tests are an existing
pattern in this package (`chat-request-queue.imports.guard.test.ts`, `split-entrypoint-i18n.guard.test.ts`).
**Success Criteria**: red on the unmodified tree with the ten local definitions listed; green after
Stage 2.
**Status**: Not Started

## Stage 2 — Delete the copies
**Goal**: The six modules import the helpers and drop their local definitions, including imports
the deletion leaves unused.
**Success Criteria**: guard green; every suite that loads the six modules passes; import ratchet
and boundaries unchanged.
**Tests**: suites for `browser-networking`, `useCanonicalConnectionConfig`, `tldw-server`,
`recipe-request-snapshot`, `browser-websocket`, the connection store, and `runtime-bootstrap`.
**Status**: Not Started

## Out of scope
- `getCurrentBrowserOrigin` and the store's other local origin helpers: they are used beyond the
  deleted copy.
