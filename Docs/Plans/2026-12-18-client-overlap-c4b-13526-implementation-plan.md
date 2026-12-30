# Implementation Plan: Third batch of shadowed base methods, the rest of chat-rag and media (TASK-13526)

Branch: `codex/13526-client-overlap-c4b` (stacked on `codex/13526-dispositions`, PR #5876)
ADR check: **ADR required: no.** Continues the ownership program recorded in
`services/tldw/client-ownership.ts`; sets no new rule.

## Read of the current code (2026-12-18, on top of PR #5875)

- `TRANSITIONAL_DOMAIN_OVERLAPS` lists 35 names after PR #5875: chat-rag 28, media 6,
  `getCharacter`.
- Signatures compared through the TypeScript AST this time (each parameter and the return type,
  base class member against mixin member, with the mixin's leading `this` parameter dropped):
  32 pairs are the same. Two differ, and one differs only in spelling:
  - `listMedia` and `searchMedia`: the mixin's first parameter accepts one optional field the
    base copy's type lacks, `collection_id?: number`. The code that runs takes it; the type
    callers see does not. Deleting the base copy widens the type by that one optional field, so no
    caller can break, and the field stops being hidden.
  - `translate`: the base copy types its last parameter as
    `Parameters<typeof mediaMethods.translate>[2]`, which is the mixin's own parameter type.
- Two tests reach a base copy directly, and both change with this batch:
  - `TldwApiClient.image-artifact.test.ts` runs its cases through `TldwApiClientBase` and through
    `TldwApiClient`. The base `createImageArtifact` is one of the 32, so it now runs through
    `TldwApiClient` only.
  - The three `adapter` tests for `getCharacter` and `listChatMessages` are untouched: both stay.
- `createChatCompletion` stays as the documented carve-out.

## Stage 1 — Delete 32
**Goal**: Remove from `TldwApiClientBase` the 26 chat-rag methods (every listed one but
`listChatMessages` and `createChatCompletion`) and the 6 media methods. `TRANSITIONAL_DOMAIN_OVERLAPS`
then holds three names: `getCharacter`, `createChatCompletion`, `listChatMessages`.
**Success Criteria**: the ownership guard passes; the shared UI typecheck error list is identical
to before (69 lines); the services tree gives the same results as on the commit below, less the
base variants of the image-artifact cases; both WebUI typechecks pass.
**Tests**: the guard, the typecheck diff, `bunx vitest run src/services`, the WebUI typechecks.
**Status**: Complete.

- 32 members removed by parser: `TldwApiClient.ts` goes from 3,958 lines to 3,319. The inventory
  holds three names.
- Three test files follow. Besides the image-artifact suite named above, `TldwApiClient.request-scope.test.ts`
  had two cases that ran through both classes (conversation lookup; streaming with a frozen
  payload), and `tldw-api-client.rag-query-length.test.ts` called `ragSearchStream` on a base
  instance. Each now goes through the one implementation.
- The ownership guard with the three tests that switch on the base copy, and the two touched
  client suites: 311 tests in 6 files.
- Shared UI typecheck: 69 error lines before and after, sorted lists identical. A first run
  showed one new error, the `ragSearchStream` case, before that file was changed.
- `bunx vitest run src/services`: 356 files, 7,770 tests, 7,767 pass; before, 7,775 tests, 7,772
  pass. The five missing are base variants: three in the image-artifact suite, two in
  request-scope. The 3 failures are the same three on both runs.
- WebUI typecheck and the strict typecheck: 0 errors each.

## Stage 2 — State what is left
**Goal**: A note on the task: the three that stay and why, and that the overlap program is
otherwise complete.
**Success Criteria**: the note is on TASK-13526.
**Status**: Complete. On TASK-13526, in the result note for this batch.

## Out of scope
- Rewriting the three `adapter` tests and lifting the `createChatCompletion` carve-out. That
  removes the last three, and it is a change to what those tests assert.
