# Implementation Plan: One definition for what the three vitest configs share (TASK-13526)

Branch: `codex/13526-vitest-shared-config` (stacked on `codex/13526-ui-tsconfig-declaration-paths`, PR #5865)
ADR check: **ADR required: no.** The three config files stay where they are, with the same
defaults; what they share moves to one module. No boundary, API or workflow changes.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- Item 4: "Consolidate the three vitest configs that each run the same 2,230 packages/ui test
  files; the alias resolution map is duplicated across ~6 files."
- The three are `apps/packages/ui/vitest.config.ts`, `apps/tldw-frontend/vitest.config.ts` and
  `apps/tldw-frontend/vitest.extension.config.ts`. `vitest list --filesOnly` today:
  - the shared UI package's config collects 3,268 test files;
  - the WebUI's config collects 3,499: those same 3,268 and 231 of its own;
  - the WebUI's extension variant collects 3,268: the same files as the first, to the file.
- What each config says about the shared UI source is the same and is written out three times:
  where `packages/ui/src` is; that `@`, `~` (and `@tldw/ui` in two of them) point there; where the
  one installed copy of a package lives (`tldw-frontend/node_modules/<name>`); and, in two of them,
  the two glob patterns that select the shared UI test files. The coverage block with
  `reportOnFailure: true` and its audit-F4 comment is written out twice.
- What genuinely differs, and stays in each file: which packages the extension-only imports
  resolve to. The shared package's config resolves `wxt/browser` and `@plasmohq/storage` to the
  real packages; the WebUI's config maps them to its shims; the extension variant maps neither and
  lets them resolve on their own. Setup files differ too (298, 223 and 34 lines).
- CI does not run all three. The unit-test job runs two: the WebUI's config with the shared files
  excluded, and the shared package's own. Each through `Helper_Scripts/ci/vitest_deterministic.config.ts`,
  which imports the package's `./vitest.config` and merges a sequencer on top. So each package's
  config must stay a default-exported config at the same path. The extension variant is a local
  tool (`bun run test:extension`).
- Precedent for a module shared across the apps: `apps/scripts/resolve-build-profile.mjs`.

## Stage 1 — Move what is shared
**Goal**: `apps/scripts/vitest-shared.mjs` (with a `.d.mts`) holds the shared UI source path, the
aliases that point at it, the one-installed-copy helper, the WebUI's shim aliases, the shared test
file patterns and the report-only coverage block. Each of the three configs takes from it and
keeps only its own part, in its previous key order.
**Success Criteria**: nothing a runner sees changes. For each of the three configs, the alias map
and the test options resolve to the same values as before, and `vitest list --filesOnly` prints
the same files. There is no red test for a move like this; the proof is equality.
**Tests**: a before-and-after dump of what each config resolves to, and the three file lists.
**Status**: Not Started.

## Stage 2 — Keep them agreeing
**Goal**: a small contract test, `apps/tldw-frontend/__tests__/vitest-configs-contract.test.ts`,
  that the three configs point `@` and `~` at one directory and that the two WebUI configs select
  the shared UI test files.
**Success Criteria**: it passes before and after Stage 1 (it records an existing agreement).
**Tests**: that suite.
**Status**: Not Started.

## Stage 3 — Run what CI runs, and what the third config runs
**Goal**: Confirm the CI ratchet config still loads on top of each package's config, and run a
sample of suites under each of the three configs.
**Success Criteria**: the ratchet config lists the same files as the package config beside it;
the sample suites give the same results before and after.
**Tests**: listed in the PR.
**Status**: Not Started.

## Out of scope
- The three setup files. They prepare genuinely different environments.
- Merging the three runs into fewer. The shared files run three times only when a developer asks
  for all three; CI runs each shared file once.
- The WebUI's default 5 s test timeout in the extension variant, which makes its first test
  sensitive to machine load (seen during slice D). A separate one-line change; recorded.
