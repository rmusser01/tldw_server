---
id: TASK-16391
title: 'GitHub #3132: Align Chat composer control label and radius'
status: Done
labels:
- frontend
- design-system
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use a named 13 px typography utility and the existing theme 8 px corner for labeled and icon-only Chat composer toolbar controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared toolbar labels use a Tailwind typography token that resolves to 13 px at the standard root size.
- [x] #2 Labeled and icon toolbar controls use the 8 px default theme radius. Preserve compound-button seams and the 32 px desktop and 44 px touch targets.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
N25 and CC-07. Both WebUI and extension full-page Chat consume the shared toolbar styles and Tailwind config. Reuse the existing large radius token, which defaults to 8 px. The owner decision on desktop and coarse-pointer targets still applies. No ADR is needed because this applies the current typography and shape scale through the existing shared theme.
Issue: https://github.com/rmusser01/tldw_server/issues/3132. Verified 82 focused toolbar, composer, accessibility and model selector tests. Chromium ran six fixture scenarios over the compiled WebUI and extension CSS. It measured the default 13 px labels, 8 px outer corners, square attachment seams, 32 px desktop mouse controls, and 44 px narrow and wide touch targets. A 10 px custom radius also reached the labeled control. ESLint and the shared UI typecheck matched dev. The design detector found no findings and the advisory drift report completed successfully. Bandit found no Python in the touched scope. The issue records the standard and this change preserves the existing toolbar layout and design settings.
Draft PR: https://github.com/rmusser01/tldw_server/pull/4235. Trial merges with the Chat foundations, advisory type scale, and surface color report drafts were clean.
Consolidates the named typography token from draft #4211 (TASK-16005) with the composer radius work in #4235. The toolbar reads the shared typography registry. The combined draft retains Send and model selector regression coverage, the 82 focused tests passed again, and Chromium reconfirmed typography, corners, split seams and pointer-specific sizing in both builds.
Rebased #4235 onto fefbdfe348. Renumbered from TASK-16015 because dev uses that ID for another task. New ID TASK-16391. Checked the shared composer size tokens and scoped CSS class use. 17 tests and scoped ESLint passed. No Python code changed.
Confirmed PR #4235 merged into dev at 2fce259ce99. The composer now consumes the shared toolbar tokens. From apps/packages/ui, ./node_modules/.bin/vitest run ChatModelSelectorDropdown.text-size PlaygroundSendControl.emphasis composer-toolbar-size-tokens.guard passed 20 tests as part of the 485-test #3132 rerun. ADR required: no. Uses existing typography and radius tokens.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Named composer labels use the shared 13 px Tailwind utility. Icon and labeled toolbar controls use the theme radius that defaults to 8 px. Existing desktop and touch target rules and split-button seams are preserved.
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
