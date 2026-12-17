---
id: TASK-16389
title: Use shared backgrounds on Chat and macro run controls
status: Done
labels:
- frontend
- chat
- design-system
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4227
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace the unresolved background token on Chat research status rows, inactive persona options, macro run status rows and the macro detail drawer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each affected Chat surface uses an appropriate background token from the shared theme.
- [x] #2 WebUI and extension builds both generate the revised class names.
- [x] #3 Existing interaction and display tests pass for the affected controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This applies current shared background tokens to existing Chat controls. Related load-failure and workspace shell replacements are already in the overlapping drafts. Plan: reproduce missing classes in focused tests, correct the tokens, and verify generated CSS and component behavior.
Verification: 68 focused component tests passed. Tailwind generated the background utilities in both app bundles. Chromium checked the base, tinted base, drawer surface and hover colors in the light and dark themes. Scoped ESLint reported no issues and shared typecheck matched the dev baseline. Bandit found no Python in the touched scope.
Rebased #4227 onto fefbdfe348. Renumbered from TASK-16012 because dev uses that ID for another task. New ID TASK-16389. Checked semantic backgrounds for research, character selection, macro status and details. 15 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Used the existing shared palette on research run rows, inactive persona options and macro run controls. The macro detail drawer has an opaque surface and a distinct Close hover color.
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
