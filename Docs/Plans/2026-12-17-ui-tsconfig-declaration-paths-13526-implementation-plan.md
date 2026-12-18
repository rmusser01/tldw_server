# Implementation Plan: Shared UI tsconfig paths stop pointing at declaration files (TASK-13526)

Branch: `codex/13526-ui-tsconfig-declaration-paths` (stacked on `codex/13526-fonts-woff2`, PR #5864)
ADR check: **ADR required: no.** Two redundant path mappings are removed from one tsconfig; no
rule changes.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- Item 13 (the `@tldw/ui` package `exports` map) is resolved. Its residual, reconfirmed on
  2026-12-11, is that extension unit tests under `bun test` fail at module load on `wxt/browser`:
  "Export named 'browser' not found in module …/wxt/dist/browser.d.ts". The record attributes
  this to Bun picking the package's `types` condition and asks for a shim module or a Bun fix.
- The cause is narrower. `apps/packages/ui/tsconfig.json` has two `paths` entries that map a
  package to a declaration file:
  - `"wxt/browser": ["../node_modules/wxt/dist/browser.d.ts"]`
  - `"@plasmohq/storage/hook": ["../node_modules/@plasmohq/storage/dist/hook.d.ts"]`
  Bun honors tsconfig `paths` at run time. Any module whose nearest tsconfig is that one, which
  is every file under `packages/ui/src`, therefore imports the declaration file, which has no
  run-time exports. From `apps/extension`, whose tsconfig has no such mapping, Bun resolves
  `wxt/browser` through the package's `exports` to `browser.mjs`. Measured with `bun -e`:
  from `packages/ui` the module exports nothing; from `apps/extension` it exports `browser`.
- 44 non-test source files under `packages/ui/src` import `wxt/browser`.
- Both mappings are redundant for TypeScript. The tsconfig uses `"moduleResolution": "Bundler"`,
  which reads package `exports`; `wxt`'s `./browser` entry has a `types` condition pointing at the
  same `browser.d.ts`, and `@plasmohq/storage`'s `./hook` entry has one pointing at the same
  `hook.d.ts`. Both lines arrived in one sweeping commit, `3b8cbe16350`.
- Measured in a scratch worktree on this stack, `cd apps/extension && bun test tests/unit`:
  - with the mappings: 122 pass, 26 fail (150 tests, 33 files);
  - without them: 125 pass, 23 fail. `resolve-api-path.test.ts` goes from 0 of 3 to 3 of 3.
  - The 23 that still fail, in 7 files, call `vi.resetModules` or `vi.doMock`, which `bun test`
    does not provide. A different cause; not touched here.
- A third mapping in the same file, `"react-router-dom"`, targets a directory and is harmless.

## Stage 1 — Test first (red)
**Goal**: State the rule that keeps the cause from coming back.
**Changes**: new `apps/extension/tests/unit/shared-ui-tsconfig-paths.test.ts`. It reads
`packages/ui/tsconfig.json` and fails if any `paths` target ends in `.d.ts`, saying why.
**Success Criteria**: red today on the two targets.
**Tests**: that suite.
**Status**: Complete. Red on the two mappings; green after Stage 2.

## Stage 2 — Remove the two mappings
**Goal**: Delete the two `paths` entries from `apps/packages/ui/tsconfig.json`.
**Success Criteria**: Stage 1 green; `resolve-api-path.test.ts` 3 of 3 under `bun test`.
**Tests**: both suites.
**Status**: Complete.

- `resolve-api-path.test.ts`: 3 of 3 under `bun test`.
- `cd apps/extension && bun test tests/unit`: 134 pass, 23 fail (159 tests, 35 files); before,
  on this branch, 130 pass, 26 fail (158 tests, 34 files). The one added file is the guard.
- The 23 that still fail all come from three calls: `vi.doUnmock` (13 error lines), `vi.doMock`
  (9) and `vi.resetModules` (6).

## Stage 3 — Prove TypeScript needs nothing back
**Goal**: The shared UI typecheck error list is identical before and after; the WebUI typechecks
pass.
**Success Criteria**: error lists equal, line for line.
**Tests**: `cd apps/packages/ui && bun run typecheck`, diffed against the run made before the
change; the two WebUI typechecks.
**Status**: Complete.

- `cd apps/packages/ui && bun run typecheck`: 69 error lines before and after, and the sorted
  error lists are identical. TypeScript reads both packages through their `exports`.
- The two vitest configs that alias `wxt/browser` never used these mappings. Two suites run through
  `vitest.extension.config.ts` four times, twice with the mappings and twice without: 15 of 15
  each time. An earlier run under load had failed two of them on that config's default 5 s timeout;
  that is load, not the mappings.
- WebUI typechecks: see the PR; `frontend-required` runs them too.

## Out of scope
- The 23 failures under `bun test` that come from vitest-only `vi` APIs.
- The other two vitest configs, which alias `wxt/browser` explicitly and never used these mappings.
