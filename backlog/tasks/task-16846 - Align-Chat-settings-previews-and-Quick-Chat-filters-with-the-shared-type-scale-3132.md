---
id: TASK-16846
title: Align Chat settings previews and Quick Chat filters with the shared type scale
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep preview titles and applied media IDs readable and fit project filters in narrow settings panes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared caption sizing and allow long preview labels and media IDs to wrap.
- [x] #2 Keep both Quick Chat project fields inside the settings row at narrow widths and verify edits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing caption tokens and opts two rows into flex wrapping. bunx vitest run --maxWorkers=1 src/components/Option/Settings/__tests__/ChatSettings.test.tsx passed 17 after two red assertions. Playwright Chrome mounted the affected JSX with SettingRow, Ant inputs, production ID helpers and Tailwind at 320, 375, 768, 1024 and 1920px. Verified edits, reset, 12px captions and no overflow with 20 IDs and a long translated title. Fixture initially missed array reset normalization and used a single numeric string, which the current parser drops. Shared lint, strict and scoped TS, strict ratchet, copy lint plus five tests and diff checks passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared captions for preview labels and applied media IDs. Let wide project fields wrap below their descriptions with room for Reset.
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
