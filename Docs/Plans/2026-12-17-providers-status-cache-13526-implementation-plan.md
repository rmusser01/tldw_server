# Implementation Plan: Providers-status cache follows provider-key writes (TASK-13526)

Branch: `codex/13526-providers-status-cache` (stacked on `codex/13526-dead-auth-module`, PR #5851)
ADR check: **ADR required: no.** A cache invalidation inside one module; sets no rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- `TldwApiClient.getProvidersStatus()` reads through a module-level cache with a 60 s TTL, keyed
  on the auth-connection revision. Twelve or more components call it on mount.
- Three client methods change what it reports: `upsertUserProviderKey` and
  `deleteUserProviderKey` (base class) and `saveSetupProvider` (the setup mixin, which already
  dispatches `tldw:config-updated` after a save).
- None of them invalidates the cache. `ProviderKeysSettings` clears the *models* cache after a
  key save, for TASK-15583, so model pickers refetch; `getProvidersStatus()` keeps the old
  `configured` flags for up to 60 s, and with them every surface that asks whether any provider
  is configured (`QuickIngestSettings`, `PlaygroundChat`, the quick-ingest wizard).

## Stage 1 — Test first (red)
**Goal**: State the intended behavior against the unmodified client.
**Changes**: `services/tldw/__tests__/TldwApiClient.providers-status-cache.test.ts`.
**Success Criteria**: one case passes today (a second read inside the TTL is served from the
cache) and three fail today (a read after a key save, after a key delete, and after a
`tldw:config-updated` event refetches). One more passes today: a failed save leaves the cache as it
is.
**Status**: Complete. A suite for this cache already existed, `TldwApiClient.providers-status-cache.test.ts`, with
ten cases on TTL, in-flight de-duplication and authority changes; the new cases are a third block in
 that file. Two harness fixes were needed before the red was about the cache: a key write goes
through `request()`, which needs a configured server and credential, so those cases configure the
client first. Then three cases fail today on the stale answer and the failed-save case passes.

## Stage 2 — Invalidate on write
**Goal**: The two base-class writers drop the cache after a successful request. The client module
also drops it when `tldw:config-updated` fires, which covers `saveSetupProvider` and any other
path that already announces a configuration change that way.
**Success Criteria**: Stage 1 green; no signature changes; callers need no change.
**Status**: Complete. Four new cases pass with the ten existing ones.

- UI package typecheck, error list diffed against the previous slice's: 69 before, 69 after, none new.
- `bunx vitest run src/services`: 356 files, 7,777 tests, 7,774 pass; the 3 failures are the same
  three that fail on the untouched base.
- Six static gates pass.

## Out of scope
- A narrower event than `tldw:config-updated`, and changing what the login page shows for rate
  limiting: both are behavior decisions recorded on the task.
