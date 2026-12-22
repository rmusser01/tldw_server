---
id: TASK-15981
title: Use shared typography in Chat model recommendations
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4185
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 in the Chat composer model recommendations panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The heading, titles, reasons, and actions use shared type roles and controls.
- [x] #2 Long model text and translated actions wrap at narrow widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing recommendations panel reuses shared type roles and Button variants while keeping its current actions.
Verification. The updated integration test failed on the old heading size. Chromium reproduced overflow, undersized controls, and low dark-theme contrast before the change. All 96 final cases passed at 200, 240, 320, and 768 px in both client styles and themes with standard and enlarged text. Rendered text met 4.5:1 contrast. The six focused Vitest files passed 31 tests. Strict scoped ESLint, WebUI typecheck, and extension compile passed. The shared UI typecheck and product-state guard matched the 12 existing diagnostics and 27 baseline exceptions. Bandit found no Python files in the touched scope. No documentation changes were needed.
Opened draft PR #4185 against dev. Publication verification repeated 31 focused Vitest tests and 96 Chromium layout and contrast cases successfully.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared label, body, and caption typography to the model recommendations panel. The shared small buttons and wrapping keep translated actions, model identifiers, and recommendation reasons readable in narrow composers.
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
