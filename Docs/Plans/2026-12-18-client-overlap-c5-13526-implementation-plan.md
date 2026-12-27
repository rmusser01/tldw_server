# Implementation Plan: Last batch of shadowed base methods, the two behind the adapter tests (TASK-13526)

Branch: `codex/13526-client-overlap-c5` (stacked on `codex/13526-client-overlap-c4b`, PR #5881)
ADR check: **ADR required: no.** Continues the ownership program recorded in
`services/tldw/client-ownership.ts`; sets no new rule.

## Read of the current code (2026-12-18, on top of PR #5881)

- `TRANSITIONAL_DOMAIN_OVERLAPS` lists three names: `getCharacter` (characters), and
  `createChatCompletion` and `listChatMessages` (chat-rag). They are two different things.
- `createChatCompletion` stays, and this batch does not touch it. The composition root applies the
  mixins and then pins the composed class's `createChatCompletion` back to the base copy
  (`TldwApiClient.ts`, `Object.assign(TldwApiClient.prototype, { createChatCompletion:
  TldwApiClientBase.prototype.createChatCompletion })`). So for this one name the base copy is
  what runs: 14 call sites in `packages/ui/src`, in nine files, go through
  `tldwClient.createChatCompletion`.
  Which of the two implementations is canonical is a behavior decision, already made on purpose.
- `getCharacter` and `listChatMessages` are the same kind of dead twin as the 52 names removed by
  PR #5849, #5875 and #5881. Nothing outside `TldwApiClient.ts` and its tests names
  `TldwApiClientBase`, so no production code holds a base instance or the base prototype.
- Signatures compared through the TypeScript AST (each parameter and the return type, mixin's
  leading `this` dropped): both pairs are the same. Deleting the base copies changes nothing a
  caller can see.
- Bodies, line by line after trimming:
  - `getCharacter`: the same statements as the mixin's, which has one comment more.
  - `listChatMessages`: the base copy is an older twin. It lacks what the mixin has: the check
    that throws when the server returns incomplete saved chat attachments, the reading of saved
    chat files and complete message images, and the image verification when `include_images` is
    set. It also calls `this.buildQuery` where the mixin calls the imported `buildQuery`.
  - The mixin's copies are the ones that have always run on the composed class.
- Why October could not remove `getCharacter` ("bisect-isolated as not safely shadowed"): three
  suites run each case through three adapters, `public`, `base` and `domain`, and the `base`
  adapter calls `TldwApiClientBase.prototype.getCharacter` and `.listChatMessages` directly.
  - `src/entries/__tests__/background.quick-ingest-authority.test.ts` (two places)
  - `src/services/__tests__/server-chat-profile.private-scope.test.ts` (one `describe.each`)
  - `src/services/tldw/__tests__/TldwApiClient.domain-cache-ownership.test.ts` (top-level
    `describe.each` over the adapters)
- No base member calls `this.getCharacter` or `this.listChatMessages`.

## Stage 1 — Delete the two, drop the `base` adapter
**Goal**: Remove `getCharacter` and `listChatMessages` from `TldwApiClientBase`. The three suites
keep their `public` and `domain` adapters and lose the `base` one. `TRANSITIONAL_DOMAIN_OVERLAPS`
then holds one name, `createChatCompletion`.
**Success Criteria**: red first: with the two deleted and the tests unchanged, the `base` variants
of the three suites fail. Then: the ownership guard passes; the shared UI typecheck error list is
identical to before (69 lines); the services tree gives the same results as on the commit below,
less the `base` variants; both WebUI typechecks pass.
**Tests**: the three suites, the guard, the typecheck diff, `bunx vitest run src/services`, the
WebUI typechecks.
**Status**: Complete.

- Red, the two deleted and no test changed: 4 files, 66 failed and 169 passed of 235.
  - `domain-cache-ownership`: 57 of its 58 `base` cases fail, and no `public` or `domain`
    case does. The one `base` case that passes never calls the adapter.
  - `background.quick-ingest-authority`: 4 fail. The three "hydrates %s" cases stop in their
    loop at `base`, and "base rejects mismatched worker authority" fails.
  - `server-chat-profile.private-scope`: 4 fail. Its two `base` cases throw a TypeError, then
    the two `domain` cases after them inherit the fetch responses the `base` cases had queued.
  - The guard: 1 fails, because the inventory lists names the base class no longer has.
- Green: the same four files, 174 tests pass. The 61 fewer are `base` variants: 58, 1 and 2.
- `TldwApiClient.ts` by `wc -l`: 3,318 before, 3,078 after. 214 of the 240 lines are the two
  methods. The rest are blank lines: this deletion leaves one blank line where each method stood.
- Shared UI typecheck: 69 error lines before and after, sorted lists identical.
- `bunx vitest run src/services`: 356 files, 7,710 tests, 7,707 pass. Before, 7,770 tests,
  7,767 pass. The 60 fewer are the `base` variants of the two suites inside that tree, 58 and 2;
  the third suite is under `src/entries/__tests__`. The 3 failures are the same three on both
  runs.

## Stage 2 — Make the inventory's comment true
**Goal**: The two doc comments above `TRANSITIONAL_DOMAIN_OVERLAPS` both date from the October
sweep and disagree with each other; one says every recorded copy was deleted, the other that
`getCharacter` is the one survivor. Replace them with one comment that states what is left and
why, and fix the October attribution of `getCharacter`: it was never unsafe to shadow, its base
copy was held by the three suites' `base` adapter.
**Success Criteria**: the comment matches the inventory; the guard still passes.
**Status**: Complete. One comment sits above the inventory now. It names the one method
left and why it is a keep, and it says where the October note on `getCharacter` came from.

## Stage 3 — Make the guard watch every mixin
**Goal**: Found while checking Stage 2's comment. The guard compared eight of the fourteen mixins
with the base class, so a name that landed on both the base class and one of the other six would
have gone unflagged. The guard now lists all fourteen, and the inventory has a row for each. A
second case fails when a name on the composed prototype comes from no watched mixin, so a fifteenth
mixin cannot be added to the composition root and left out of the guard.
**Success Criteria**: red first: the new case lists the names of the six unwatched mixins. Then both
cases pass, and a mutation that puts a base name on one of those six mixins fails the guard.
**Tests**: `tldw-api-client.ownership-guard.test.ts`.
**Status**: Complete.

- Red, the new case with the old eight-row list: 55 names on the composed prototype come from no
  watched mixin. That is the member count of the six: prototype-workspace 7, setup-onboarding 18,
  web-clipper 3, visual-identity 17, service-prompt 4, personal-context 6.
- Green: both cases pass.
- Mutation: `getConfig`, a name the base class has, added to `personalContextMethods` makes the
  inventory case fail with `"personal-context": ["getConfig"]`. Reverted.
- At runtime, across all fourteen mixins, `createChatCompletion` is the only name the base class
  shares.

## Out of scope
- Lifting the `createChatCompletion` pin, or deleting the mixin's copy instead. That changes
  which implementation runs, or what the `domain` adapter tests exercise.
- Removing `TRANSITIONAL_DOMAIN_OVERLAPS` and its guard. The guard catches a new name
  landing on both the base class and any mixin the composition root applies.
