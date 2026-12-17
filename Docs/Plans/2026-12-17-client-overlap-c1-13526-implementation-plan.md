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
**Status**: Not Started

## Stage 1 — Delete the batch
**Goal**: Remove the 18 identical base copies and the 3 unlisted wrappers from
`TldwApiClientBase`; remove the 18 names from `TRANSITIONAL_DOMAIN_OVERLAPS`.
**Success Criteria**: the ownership guard passes; no new typecheck error in the UI package, the
WebUI typecheck or the strict typecheck; no source still reads these names off
`TldwApiClientBase.prototype`.
**Tests**: `tldw-api-client.ownership-guard.test.ts`; the media and collections domain suites;
the client's own suites.
**Status**: Not Started

## Stage 2 — Verification
**Goal**: Evidence the batch is safe to merge.
**Success Criteria**: six static gates pass; the affected suites pass; the UI package's typecheck
error list equals the baseline's.
**Status**: Not Started

## Out of scope
- The other 55 overlapping names: later batches, each type-checked against a baseline.
  `getCharacter` and `listChatMessages` need their test fixtures moved first.
- `createChatCompletion`: deliberately kept on the base by the composition root.
