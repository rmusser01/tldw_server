# Implementation Plan: Second batch of shadowed base methods, the ones with a twin signature (TASK-13526)

Branch: `codex/13526-client-overlap-c4a` (stacked on `codex/13526-vitest-shared-config`, PR #5872)
ADR check: **ADR required: no.** Continues the ownership program recorded in
`services/tldw/client-ownership.ts`; sets no new rule.

## Read of the current code (2026-12-18, on top of PR #5872)

- `TRANSITIONAL_DOMAIN_OVERLAPS` in `client-ownership.ts` still lists 55 names that are defined
  on both `TldwApiClientBase` and a domain mixin: characters 9, chat-rag 33, collections 2, media
  11. At run time the mixin always wins, because `Object.assign(TldwApiClient.prototype, …)`
  runs after the class is defined. The base copies are dead code, and they decide what callers
  see: the merged type takes each overlapping name from the base class.
- A signature survey of all 55 (script: the text from each method's name to the body's opening
  brace, compared between `TldwApiClient.ts` and `domains/<domain>.ts`): every pair has the same
  parameters and return type once the mixin's leading `this: TldwApiClientCore` parameter is
  ignored. The differences are spelling: `;` against a newline inside an object type, and base
  wrappers typed as `Parameters<typeof xMethods.y>`, which is the mixin's own parameter type.
- Three tests compare the two copies of `getCharacter` and `listChatMessages` on purpose, through
  an `adapter` switch that picks `TldwApiClientBase.prototype.getCharacter` or the mixin:
  `entries/__tests__/background.quick-ingest-authority.test.ts` (two places),
  `services/__tests__/server-chat-profile.private-scope.test.ts`, and
  `services/tldw/__tests__/TldwApiClient.domain-cache-ownership.test.ts`. This is why deleting
  `getCharacter` broke 28 tests in the 2026-10-19 bisect and its "root cause" was unknown: the
  tests exercise the base copy directly.
- `createChatCompletion` is a documented carve-out: `TldwApiClient.ts` keeps
  `createChatCompletion: TldwApiClientBase.prototype.createChatCompletion`.

## Stage 1 — This batch: 20 methods whose deletion changes no type
**Goal**: Delete from `TldwApiClientBase`:
- characters, 8: `exportCharacter`, `filterCharactersByTags`, `importCharacterFile`,
  `listCharacterMessages`, `listCharacterVersions`, `searchCharacters`, `sendCharacterMessage`,
  `streamCharacterMessage`;
- collections, 2: `listNotes`, `searchNotes`;
- chat-rag, 5: `deleteMessage`, `editMessage`, `getMessage`, `listChatsWithMeta`,
  `persistCharacterCompletion`;
- media, 5: `createAnnotation`, `deleteAnnotation`, `listAnnotations`, `syncAnnotations`,
  `updateAnnotation`.
And shrink `TRANSITIONAL_DOMAIN_OVERLAPS` to the 35 names left.
**Success Criteria**: `tldw-api-client.ownership-guard.test.ts` green; the shared UI typecheck
error list identical to before (69 lines); the services tree gives the same results as on the
commit below.
**Tests**: the guard, the typecheck diff, `bunx vitest run src/services`.
**Status**: Not Started.

- Removal is done with the TypeScript parser (find the class member by name, cut from its leading
  comment to the end of its line), not with regular expressions: the bodies contain template
  literals and nested braces.

## Stage 2 — Record why the last three stay
**Goal**: A note on the task naming the three that this and the next batch leave, and why:
`getCharacter` and `listChatMessages` (three tests switch on the base copy), and
`createChatCompletion` (the documented carve-out).
**Success Criteria**: the note is on TASK-13526.
**Status**: Not Started.

## Out of scope
- The other 35 overlaps: chat-rag 28 (including `listChatMessages`), media 6, and `getCharacter`.
  The next batch, after this one's typecheck diff is read.
- Rewriting the three `adapter` tests to drop their base arm.
