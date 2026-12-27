# Implementation Plan: The extension package ships only Chrome's message catalogs (TASK-13526)

Branch: `codex/13526-extension-locales-package` (stacked on `codex/13526-providers-status-cache`, PR #5855)
ADR check: **ADR required: yes**, `Docs/ADR/348-extension-package-ships-only-chrome-message-catalogs.md`
(Proposed). Reason: it sets a durable extension-packaging convention, and the slice that retires
the tracked mirror files rests on it.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- Item 8 of the task names "slim `_locales` (11MB domain JSONs)". The files are
  `packages/ui/src/public/_locales`: 256 tracked files, 17,507,224 bytes, in 21 language
  directories (`en` has 16 files, the others 12).
- WXT builds with `publicDir` set to `packages/ui/src/public` (`apps/extension/wxt.config.ts`),
  so every one of those files is copied into each of the three build targets and each zip.
- Chrome reads one file per language, `_locales/<lang>/messages.json`. The other 235 files,
  15,147,778 bytes, are read by nothing at runtime:
  - The UI loads its catalogs from the bundle: `src/i18n/index.ts` through
    `import.meta.glob("../assets/locale/*/*.json")` and the `src/i18n/lang/*.ts` imports.
  - Chrome's own API is used at 43 call sites in 2 files, all with literal keys: 32 keys, all
    present in `en/messages.json`. No call site builds a key from a catalog.
  - No runtime module under `apps/` mentions `_locales`. The mentions are three scripts
    (`sync-public-locales.js`, `check-locale-coverage.mjs`, `check-duplicate-keys.mjs`), one lint
    exclusion (`design-system-product-state-rules.mjs`) and the e2e path utilities.
- The e2e staging utility already treats the rest as unnecessary:
  `apps/extension/tests/e2e/utils/extension-paths.ts` copies the built tree without `_locales`
  and then copies only the default language's directory.
- The 235 files do have consumers, all of them checks: about 22 suites under `packages/ui` read
  them as flattened mirrors of the nested catalogs, `apps/packages/ui/scripts/check-chat-notes-copy.test.mjs`
  reads the `en` directory, and five workflow path filters name `public/_locales/en/watchlists.json`.
  They are also stale against their generator: `node scripts/sync-public-locales.js --dry-run`
  would rewrite 60 of them, and `en/watchlists.json` carries 45 keys, and 19 values, that differ
  from `assets/locale/en/watchlists.json`. Retiring them is a separate slice, because each suite
  needs its own decision.
- WXT 0.20.13 offers the hook for this: `build:publicAssets` receives the list of public files
  "by reference to add or remove" before `copyPublicDirectory()` copies any of them
  (`dist/core/utils/building/build-entrypoints.mjs`). `wxt zip` runs the same build
  (`dist/core/zip.mjs`), and so does the dev server (`dist/core/create-server.mjs`).

## Stage 1 — Test first (red)
**Goal**: State the rule against code that does not exist yet.
**Changes**: new `apps/extension/tests/unit/wxt-config-locale-assets.test.ts`. It names `vitest`
and uses only the APIs both runners provide, so it runs under `bun test` and under vitest.
**Success Criteria**: the suite fails because the module is missing. It covers: the rule on path
strings, including Windows separators and a `messages.json` that is nested too deep; the hook as
wired in `wxt.config.ts`, removing in place and leaving every other file; and, against the real
public directory, that what survives is exactly one `messages.json` per language directory on
disk.
**Tests**: the suite above.
**Status**: Complete. Red on the missing module; 8 tests after Stage 2.

## Stage 2 — Filter the copy list
**Goal**: `scripts/locale-assets.mjs` holds the rule, and the `build:publicAssets` hook in
`wxt.config.ts` applies it. A `.d.mts` beside the script types it for the config, as
`post-build-tasks.d.mts` does.
**Success Criteria**: Stage 1 green under both runners; `post-build-tasks.test.ts` unchanged and
still green under vitest (4 tests); `bun run compile` passes.
**Tests**: both suites.
**Status**: Complete. 12 tests pass under `bun test` with `wxt-config-public-dir.test.ts`, and
12 under vitest with `post-build-tasks.test.ts`.

- First design, discarded before it was committed: a post-build script that deleted the files
  from `.output/<target>/_locales`, registered in `getPostBuildTasks`. Its unit tests passed, and
  the first real build proved it wrong: WXT records each public file it copies and stats them all
  for its build summary, so the build ended with `ENOENT … .output/chrome-mv3/_locales/ar/collections.json`.
  The hook filters the list before the copy, so nothing is copied and then removed.

## Stage 3 — Prove it on a real build
**Goal**: One production Chrome build with the hook, then list what the package carries.
**Success Criteria**: the build succeeds; `_locales` in the exported package holds 21 files, all
`messages.json`; the manifest still declares `default_locale`; `check:i18n:coverage` passes.
**Tests**: the build and the listing, below.
**Status**: Complete.

- `bun run build:chrome:prod`: exit 0, WXT total 47.08 MB. The exported package `build/chrome-mv3`
  holds 1,254 files, 47,075,812 bytes (44.89 MiB). With the 235 files copied it would hold
  62,223,590 bytes (59.34 MiB).
- `_locales` there holds 21 files, all `messages.json`, 2,359,446 bytes, and each is byte-identical
  to its tracked source. WXT's own build summary lists the same 21 `_locales` entries.
- `manifest.json` still declares `default_locale: en`; `check:i18n:coverage` passes; `bun run
  compile` passes.
- Loaded the exported package in headless Chromium through Playwright, twice: as built, and with
  the 235 files copied back into a second copy of it. Both answered alike. `chrome.i18n.getMessage`
  returned the English text for three keys the source uses, the Arimo face loaded, and the options
  page rendered.
- Not exercised: a catalog other than English. Headless Chromium on this macOS host keeps the
  system application language, so a minimal control extension with English and German catalogs
  also answered in English under a German launch. The catalogs are byte-identical and their layout
  is unchanged, so the copy list is the only difference between the two packages.

## Out of scope
- Retiring the 235 tracked mirror files and deciding what happens to the suites that read them.
- Fonts.
