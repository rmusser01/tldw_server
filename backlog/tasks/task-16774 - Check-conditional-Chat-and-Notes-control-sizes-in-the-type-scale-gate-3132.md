---
id: TASK-16774
title: Check conditional Chat and Notes control sizes in the type-scale gate (#3132)
status: Done
labels:
- frontend
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tailwind media and feature queries keep the utility on the control. Reject off-scale heights and radii there while preserving child selector and touch target exceptions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show failing fixtures for off-scale conditional controls and valid child styles.
- [x] #2 Use the shared analyzer for the drift report and both client gates without flagging approved sizes.
- [x] #3 Verify the live Chat and Notes scans for both clients and the analyzer suite.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve the current type scale and extend the existing analyzer to recognize conditional styles on the same element.
Red fixture returned zero of four violations. From apps/packages/ui, vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift- passed 219 tests. Tailwind generated all nine conditional selectors for both clients in a PostCSS probe. Scoped tsc, shared hooks (7035 files), strict tsc, strict ratchet (37 files) and diff checks passed. node --test apps/packages/ui/scripts/check-chat-notes-copy.test.mjs passed 21 tests and the origin/dev mirror comparison passed. python -m pytest -q tldw_Server_API/tests/CI/test_frontend_required_workflow.py -k chat_and_notes passed 2 checks. No runtime UI change or Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep media, container and feature queries in the control scale check for Chat and Notes while exempting nested selectors and preserving larger touch targets.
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
