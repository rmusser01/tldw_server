---
id: TASK-16330
title: 'GitHub #3132: Use shared typography in the Chat Workspace Binding panel'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4640
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 typography and control scale migration in the Workspace Binding panel in the Chat workbench inspector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The workspace title uses the shared 14 px body style. Readiness, input, and staging labels use shared 12 px captions.
- [x] #2 Workspace, scratch, and staging controls use the shared compact sizes and fit inside a narrow inspector.
- [x] #3 Keyboard workspace selection, scratch start and promotion, source filtering, and staging continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base a9c8ed75fc598b17459ae321704500ba5acc19d5. No new ADR required. ADR-151 governs placement in the Chat workbench and ADR-140 covers the existing workspace and scratch lifecycle.

The Workspace Binding panel uses the shared 14 px title, 12 px captions, 32 px compact controls and a 28 px checkbox label. The workspace, scratch, and source controls can reflow at narrow widths. A focused typography assertion failed before implementation. Chromium also measured 10–11 px metadata and 26 px controls on the baseline.

After implementation, 14 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 480 and 900 × 760 px verified typography, target sizes, contrast, native workspace type-ahead, keyboard scratch start and promotion, and source filtering, staging and send preference in both themes. The independent route assertion from PR #3071 still applies cleanly to the shared test file. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
