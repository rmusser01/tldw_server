# ADR-348: The extension package carries only Chrome's per-language message catalogs

**Status:** Proposed
**Date:** 2026-12-17
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (direction given via TASK-13526 remainder burndown)
**Related task:** TASK-13526
**Related spec/plan:** `Docs/Plans/2026-12-17-extension-locales-package-13526-implementation-plan.md`

## Decision

An extension package carries exactly one file under `_locales` per language, `messages.json`, the
catalog Chrome's own i18n API reads. Every other user-facing string reaches the extension from the
bundled `packages/ui/src/assets/locale` catalogs. The extension's WXT configuration drops
everything else from the list of public files before WXT copies them, so a file placed under
`_locales` cannot ship by accident.

## Context

`packages/ui/src/public/_locales` holds 256 tracked files, 17.5 MB, in 21 languages. WXT copies
all of `packages/ui/src/public` into each package, so each build target and each zip carried the
whole directory. Chrome reads 21 of those files. The other 235, 15.1 MB, are flattened copies of
the nested catalogs, written by `apps/extension/scripts/sync-public-locales.js`.

Nothing at runtime reads the flattened copies. The UI loads its catalogs from the bundle, and
every call to Chrome's i18n API in the repository (43 call sites, 32 literal keys) names a key
that lives in `messages.json`. The e2e staging utility already copies the built extension without
`_locales` and then copies only the default language's directory.

The copies are also out of step with their source: a dry run of the sync script would rewrite 60
of them, and `en/watchlists.json` differs from `assets/locale/en/watchlists.json` in 45 keys and
19 values. Their only readers are test suites that use them as mirrors, and they have taught
those suites a file that the shipped UI does not use.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep shipping the directory; it is only disk space | 15.1 MB in every package and zip, for files no code path can read. A store package and every user download carry it. |
| Delete the files from the output after the build, as a post-build task | WXT records each public file it copies and stats them all for its build summary. Tried first; the build ended with `ENOENT` on a file the task had removed. Filtering the copy list leaves nothing to clean up. |
| Delete the tracked files now, in the same change | About 22 suites and five workflow filters read them, each needing its own decision about whether it tests a mirror or looks copy up. That is a separate change with the same rule behind it. |
| Exclude the files from Vite's `publicDir` copy | WXT copies the public directory itself, after the entrypoints are built, through its own `build:publicAssets` hook. That is the one place the list can be changed. |

## Consequences

- Every package is 15.1 MB smaller before compression, with no change to what a user sees.
- `_locales/<lang>/messages.json` is the whole contract between the extension and Chrome's i18n.
  `check-locale-coverage.mjs` already checks it for the keys the extension builds
  (`tools_*`, `commandPalette_*`, `chatSidebar_*`).
- A developer who drops a file into `_locales` expecting Chrome to read it will not find it in
  the package. The unit test against the real public directory names what the rule removes.
- The dev server copies through the same list, so it no longer copies the 235 files either.
- The tracked flattened copies stay in the repository for now, still read by their suites and
  still stale against their source. That debt is unchanged by this decision and is named below.

## Follow-up

- TASK-13526: retire the tracked flattened catalogs under `packages/ui/src/public/_locales`
  (all but `messages.json`), move each suite that reads one to the nested catalog or retire it
  when it only tests the mirror, repoint the five workflow path filters, and take
  `locales:sync` out of the build and zip scripts.
- TASK-13526: three language directories duplicate another one under a spelling that is not on
  Chrome's documented list: `ja-JP` beside `ja`, `zh-TW` beside `zh_TW`, and `zh` beside `zh_CN`
  (the list gives `ja`, `zh_CN`, `zh_TW`; region codes use an underscore). The duplicates carry
  much smaller catalogs (`zh-TW/messages.json` is 41 KB against 102 KB for `zh_TW`). Whether
  Chrome selects a duplicate was not verified. If it does not, its `messages.json` is dead
  weight and its translations never reach users; if it does, the larger catalog is the one going
  unused. Check it in a real browser before changing either.
