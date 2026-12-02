---
id: TASK-15757
title: Page the Repo2Txt file selection tree
status: Done
labels:
- webui
- repo2txt
- performance
- accessibility
references:
- TASK-15723.325
- https://github.com/rmusser01/tldw_server/pull/3766
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address TASK-15723.325 on /repo2txt. A supported 5,000-file input mounted 5,000 checkbox rows on dev 99bb66c1ae. Bound the visible file rows while retaining whole-source selection and generation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A 5,000-file source renders a bounded page of native checkboxes. A keyboard user can reach later pages and return.
- [x] #2 Filtering or replacing the source shows valid results immediately, with correct source totals. Selection persists by path across pages and filters; generated output includes checked hidden files.
- [x] #3 Keep full-input extension-based automatic selection, provider cancellation, Unicode text exports and binary handling intact. The current product has no bulk Select All button.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Current dev 99bb66c1ae mounted exactly 5,000 rows and checkboxes for 5,000 files. Three tracked shipping-route regressions failed on that revision and passed after the change. The list reuses the existing keyboard-accessible pagination control with 50 native checkboxes per page. Changing page moves focus to the file list. Filtering and replacing the source return to page one. The memoized source file list supplies the full count and export selection. Existing extension-based default selection applies to the full input. The current workflow has no bulk Select All button.
Verification covered the complete Repo2Txt unit and route suites and shared pager (51 checks), the Next.js page wrapper (1), and independent mounted provider, UTF-8 and binary controls (9). Three Chromium journeys on the actual /repo2txt page used controlled GitHub tree and blob responses and a real local ZIP. The 5,000-file journey bounded actual DOM rows at 50, reached the second and last pages, returned by keyboard, retained all three checked paths while filtered to one and read exactly their three blobs for generation. The real downloaded multilingual file contained the expected 135 bytes. Current TypeScript, ESLint and formatting checks passed on the changed scope. Bandit found zero Python files in this TypeScript-only feature. Existing user guidance still describes whole-source selection and export correctly.
Dev implementation and tests are in https://github.com/rmusser01/tldw_server/pull/3766.
The optional wider shared UI run passed 11,752 tests before stopping at its bail limit. Four suites encountered local import failures for postcss, js-yaml or Monaco. On unchanged dev 99bb66c1ae the same four suites independently reproduced those import failures. All Repo2Txt, shared pager and native browser checks passed.
Rechecked the four wider UI suites that stopped early with the reused dependency installation. On a clean frozen 99bb66c1 lockfile, all three previously import-blocked suites ran, for 271 passing assertions across the four files. Two Monaco scenarios still failed on an unimplemented jsdom canvas context property (webkitBackingStorePixelRatio) on unchanged dev. These suites are outside the file picker. The original broad run stopped after 11,752 passing assertions; the remainder of that broad run was not evaluated.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Large sources now show up to 50 native file checkboxes at once. Keyboard users can move between pages and then select files directly. Filtering and pagination affect the visible list. Output includes every checked file from the source.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
