# Implementation Plan: First batch of shadowed client methods off the base class (TASK-13526)

Branch: `codex/13526-client-overlap-c1` (stacked on `codex/13526-browser-surface-helpers`, PR #5847)
ADR check: **ADR required: no.** This continues the ownership program recorded in
`services/tldw/client-ownership.ts` and named in ADR-069's follow-up. It deletes copies and sets
no new rule.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- `TldwApiClient extends TldwApiClientBase` with an empty body. The domain mixins are applied with
  `Object.assign(TldwApiClient.prototype, …)`, so for any name both define, the mixin is what runs.
- The merged type is built the other way round: `TldwDomainMethods<T>` omits every
  `keyof TldwApiClientBase`, so for a name both define the base class's signature is what callers
  see. Deleting a base method therefore changes caller-visible types to the mixin's; each batch
  has to be type-checked against a baseline, not assumed safe.
- 76 names are defined on both. Compared after stripping comments and whitespace, 18 base copies
  are identical to their mixin (12 in `media`, 6 in `collections`) and 58 differ. Most of the 58
  are one-line delegating wrappers typed with `Parameters<typeof xMethods.name>`.
- Three of those wrappers are not in `TRANSITIONAL_DOMAIN_OVERLAPS` (`createMediaFileStreamToken`,
  `getDocumentNavigation`, `listAllAnnotations`), which is why
  `tldw-api-client.ownership-guard.test.ts` fails on `dev`.
- Tests reach the base prototype for three names only: `createChatCompletion` (the composition
  root re-pins it), `getCharacter` and `listChatMessages`. None is in this batch.

## Stage 0 — Baseline
**Goal**: Know the starting point before changing anything.
**Success Criteria**: the guard's failure recorded; the UI package's typecheck errors recorded as a
list to diff against.
**Status**: Complete. The guard fails with exactly the three unlisted names. The UI package's typecheck
lists 69 errors (55 distinct file and message pairs, all in test files), none in the client or its
domains.

## Stage 1 — Delete the batch
**Goal**: Remove the 18 identical base copies and the 3 unlisted wrappers from
`TldwApiClientBase`; remove the 18 names from `TRANSITIONAL_DOMAIN_OVERLAPS`.
**Success Criteria**: the ownership guard passes; no new typecheck error in the UI package, the
WebUI typecheck or the strict typecheck; no source still reads these names off
`TldwApiClientBase.prototype`.
**Tests**: `tldw-api-client.ownership-guard.test.ts`; the media and collections domain suites;
the client's own suites.
**Status**: Complete (493a0797ca1). 554 lines leave `TldwApiClient.ts`. One fixture needed a change that a
literal search for `TldwApiClientBase.prototype.<name>` had missed: `TldwApiClient.request-scope.test.ts`
picks the base prototype through a variable (`methods = implementation === "base" ? …`), and its
"base" variant called five of the deleted methods. Reading progress now comes from the mixin, its
only implementation; the Data Table writes test has one variant. No production source reads these
names off the base prototype.

## Stage 2 — Verification
**Goal**: Evidence the batch is safe to merge.
**Success Criteria**: six static gates pass; the affected suites pass; the UI package's typecheck
error list equals the baseline's.
**Status**: Complete.

- UI package typecheck, error list diffed against the baseline: 69 before, 69 after, none new, none gone.
- `bunx vitest run src/services` in the UI package: 356 files, 7,773 tests, 7,770 pass. The 3 failures
  (one each in `background-proxy.web-clipper-scope`, `tldw-auth.logout`, `ui-settings.sidebar-shortcuts`)
  fail the same way in isolation on the untouched base.
- Six static gates pass. Two needed one prescribed step first: the shared-UI lint freezes the count of
  pre-existing `no-explicit-any` uses per file, and the deletion removed 18 from `TldwApiClient.ts`,
  so `bun run lint:ui --prune-suppressions` updated the count from 184 to 166.
- Not run: the complete UI package suite (3,118 files). On this machine, at load average 95 to 109
  from other sessions, a wide run produced wholesale timeouts and was stopped; the `services` tree
  above is the regression net.

## Out of scope
- The other 55 overlapping names: later batches, each type-checked against a baseline.
  `getCharacter` and `listChatMessages` need their test fixtures moved first.
- `createChatCompletion`: deliberately kept on the base by the composition root.
