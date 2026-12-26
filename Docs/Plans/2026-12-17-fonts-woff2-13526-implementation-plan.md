# Implementation Plan: Self-hosted fonts ship as WOFF2, one copy per shell (TASK-13526)

Branch: `codex/13526-fonts-woff2` (stacked on `codex/13526-extension-locales-package`, PR #5862)
ADR check: **ADR required: no.** A file-format conversion and the removal of a duplicate nobody
references; it sets no rule about boundaries, APIs or workflow.

## Read of the current code (2026-12-17, against dev `3f95571cfb`)

- Item 8 of the task names "subset 2.4MB TTF fonts to WOFF2 (both shells)". There are 24 TTF files,
  6,466,936 bytes, in three places:
  - `packages/ui/src/public/fonts`: 9 files, 2,430,596 bytes. This is the number in the task.
  - `apps/tldw-frontend/public/fonts`: the same 9 files, byte for byte (same git blob ids).
  - `packages/ui/src/assets/fonts`: 6 of them, byte for byte, 1,605,744 bytes.
- All nine are referenced by nine `@font-face` rules in `packages/ui/src/assets/tailwind-shared.css`,
  as root-relative `/fonts/<Name>.ttf`. `tailwind.css` imports that file; the WebUI imports
  `tailwind.css` from `styles/globals.css`. Each shell serves `/fonts/` from its own `public/`.
- The browser does request them: `Docs/Reviews/assets/2026-08-21-shared-research-workspace-recipient-uat/evidence.json`
  records `/fonts/Arimo.ttf`, `/fonts/Inter-SemiBold.ttf` and `/fonts/Inter-Medium.ttf`.
- Nothing references `packages/ui/src/assets/fonts`. The only mention is the extension's
  `docs/design-guide.md` checklist, which also names the wrong loading path ("load via
  `src/assets/tailwind.css`", while the rules point at `/fonts/`). All three directories arrived
  in two sweeping commits (2026-02-27 and 2026-07-11).
- Three families are user-selectable as the interface font (`ThemeAdvancedEditor.tsx` and
  `ThemeQuickEditor.tsx`: Inter, Space Grotesk, Arimo), so their coverage is user-facing. Arimo
  has 3,237 glyphs, Inter 2,871, JetBrains Mono 1,743, Space Grotesk 818.
- `apps/extension/tests/unit/wxt-config-public-dir.test.ts` already checks that every `/fonts/`
  file the shared stylesheet names exists in the shared public directory. Nothing checks the
  WebUI's copy.
- `apps/tldw-frontend/scripts/shared-research-workspace-cdp-uat.mjs` declares four font requests
  under `/fonts/` as `.ttf` paths, in lower case. That is its convention: it lower-cases the
  declared paths and the request paths before comparing. Its test fixtures use the same paths.
- Converter available in the project virtual environment: fontTools 4.59.1 with brotli 1.2.0
  (`fontTools.ttLib.woff2.compress`).
- Measured on the nine shared files, before any change:
  - TTF: 2,430,596 bytes.
  - WOFF2, every table kept: 885,572 bytes (36.4% of the TTF).
  - WOFF2, Latin-only subset (for the record, not adopted): 176,228 bytes.

## Stage 1 — Test first (red)
**Goal**: State the font contract from the WebUI side, where nothing checks it today.
**Changes**: new `apps/tldw-frontend/__tests__/fonts-contract.test.ts`.
**Success Criteria**: two cases fail today, because TrueType files ship and the third copy exists;
two pass today and become the regression guard. The cases: every `/fonts/` file the shared stylesheet names exists in both
public directories; the WebUI's copy of each is byte-identical to the shared package's; only WOFF2
ships (no `.ttf`, `.otf` or `.woff` under either public fonts directory); the unreferenced
`packages/ui/src/assets/fonts` directory is gone.
**Tests**: that suite.
**Status**: Complete. Two cases failed before the conversion ("ships WOFF2 only", "keeps no third copy
under the shared package's source") and two passed; all four pass after Stage 2.

## Stage 2 — Convert
**Goal**: Replace the 18 public TTFs with WOFF2 made without subsetting, point the nine
`@font-face` rules at them, delete `packages/ui/src/assets/fonts`, move the CDP UAT script's four
declared paths and its fixtures to `.woff2`, and correct the design guide line.
**Success Criteria**: Stage 1 green; `wxt-config-public-dir.test.ts` green; the CDP UAT suite and
the shared-token checks green.
**Tests**: those suites.
**Status**: Complete.

- WebUI: `fonts-contract.test.ts` with `shared-research-workspace-cdp-uat.test.ts`, 106 tests pass
  (4 new, 102 existing).
- Extension: `wxt-config-public-dir.test.ts`, 3 tests pass.
- One claim in "Read of the current code" was corrected while implementing: the UAT script's
  lower-case font paths are its convention, not a defect. It lower-cases both sides before
  comparing.

- Why no subsetting: dropping glyphs changes which characters the three pickable interface fonts
  can show. It would save another 709,344 bytes per shell and take Cyrillic, Greek, Vietnamese and
  the rest out of fonts users may choose for their whole interface. That is a behavior decision,
  recorded on the task, not made here.
- Lossless claim, checked per font: after decoding the WOFF2, every glyph outline (coordinates,
  contour ends, flags), every advance width, the code-point map and every `head` field equal the
  TTF's. Only `head.checkSumAdjustment` differs, as it must for a different byte stream.

## Stage 3 — Prove it in both shells
**Goal**: A WebUI production build and a Chrome extension build, then a browser.
**Success Criteria**: both builds pass; the browser requests each font once as `.woff2` with
status 200; the three faces load; no request for a `.ttf`.
**Tests**: the builds and the browser run, below.
**Status**: Complete.

- WebUI, `bun run build:prod`: exit 0; the token check passes against the built CSS
  (`.next/static/chunks/05ce33d22f11ce8b.css`); bundle budget ok, shared `_app` 599.3 KB gzip of
  604.0 KB.
- WebUI in headless Chromium (`next start`, `/login`): nine font requests, each
  `/fonts/<Name>.woff2` with status 200 and `font/woff2`; no request for a `.ttf`; none failed;
  all nine faces loaded and `document.fonts.check` true for each.
- Extension, `bun run build:chrome:prod`: exit 0, WXT total 45.53 MB (47.08 MB on the commit
  below); the exported package holds 1,254 files, 45,530,798 bytes (43.23 MiB) where it held
  47,075,812 (44.89 MiB); `fonts/` holds the nine WOFF2 files, 885,572 bytes.
- The exported extension package loaded unpacked in headless Chromium: nine `/fonts/*.woff2`
  responses, each 200; the same nine faces loaded.
- The six static gates pass from `apps/tldw-frontend`: WebUI typecheck and the strict typecheck, 0
  errors each; shared-UI lint and hook enforcement, 6,988 files, 0 failures; import-cycle ratchet,
  6,817 files, 4 cycles against 4 baselined, 2 boundaries, 0 violations; WebUI lint, 0 errors,
  198 warnings, unchanged; `lint:ui`.
- Found while listing the package, recorded on the task and not changed: KaTeX's stylesheet brings
  59 font files, 1,072,948 bytes, the same 20 faces as TTF, WOFF and WOFF2. The TTF and WOFF
  copies are 816,780 bytes that a browser able to run the extension never requests.

## Out of scope
- A Latin-only or per-script subset.
- Collapsing the two per-shell copies into one served directory. Each shell serves its own
  `public/`; sharing would need a build-time copy step and its own check.
- A license file beside the fonts. All four families are under the SIL Open Font License, as
  each font's `name` table says; no license text ships beside the files today, and this change
  does not alter the licensing of what ships. Worth its own small change.
