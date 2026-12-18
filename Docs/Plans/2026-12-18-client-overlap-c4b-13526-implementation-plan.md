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
**Status**: Not Started.

## Stage 2 — State what is left
**Goal**: A note on the task: the three that stay and why, and that the overlap program is
otherwise complete.
**Success Criteria**: the note is on TASK-13526.
**Status**: Not Started.

## Out of scope
- Rewriting the three `adapter` tests and lifting the `createChatCompletion` carve-out. That
  removes the last three, and it is a change to what those tests assert.
