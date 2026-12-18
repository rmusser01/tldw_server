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
**Status**: Complete.

- What each config resolves to, dumped before and after: identical for all three, with one
  intended difference. The extension variant's `include` now takes the two patterns the WebUI's
  config uses instead of its own one-pattern spelling of the same files.
- `vitest list --filesOnly`, before and after: the shared package's config 3,268 files, the same
  list; the WebUI's config 3,499 and 3,500, the one added file being the contract test; the
  extension variant 3,268, the same list.

## Stage 2 — Keep them agreeing
**Goal**: a small contract test, `apps/tldw-frontend/__tests__/vitest-configs-contract.test.ts`,
  that the three configs point `@` and `~` at one directory and that the two WebUI configs select
  the shared UI test files.
**Success Criteria**: it passes before and after Stage 1 (it records an existing agreement).
**Tests**: that suite.
**Status**: Complete. Two tests. It runs under the node environment: loading the configs brings Vite's own
globals, and under jsdom the two disagree about what a Uint8Array is.

## Stage 3 — Run what CI runs, and what the third config runs
**Goal**: Confirm the CI ratchet config still loads on top of each package's config, and run a
sample of suites under each of the three configs.
**Success Criteria**: the ratchet config lists the same files as the package config beside it;
the sample suites give the same results before and after.
**Tests**: listed in the PR.
**Status**: Complete.

- CI's ratchet config, copied beside each package config as the unit-test job copies it, loads on
  top of the new configs and lists the same files as each package's own: 3,268 and 3,500.
- Sample suites, old configs against new:
  - shared package's config: 4 files, 115 tests, both times;
  - WebUI's config: 4 files, 135 tests before; 5 files, 137 after, the two being the contract test;
  - extension variant: 3 files, 27 tests, both times.
- The six static gates pass from `apps/tldw-frontend`: WebUI typecheck and the strict typecheck,
  0 errors each; shared-UI lint and hook enforcement, 6,988 files, 0 failures; import-cycle
  ratchet, 6,817 files, 4 cycles against 4 baselined, 2 boundaries, 0 violations; WebUI lint,
  0 errors, 198 warnings, unchanged; `lint:ui`.

## Out of scope
- The three setup files. They prepare genuinely different environments.
- Merging the three runs into fewer. The shared files run three times only when a developer asks
  for all three; CI runs each shared file once.
- The WebUI's default 5 s test timeout in the extension variant, which makes its first test
  sensitive to machine load (seen during slice D). A separate one-line change; recorded.
