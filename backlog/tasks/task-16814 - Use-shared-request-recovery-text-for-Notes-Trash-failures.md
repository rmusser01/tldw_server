---
id: TASK-16814
title: Use shared request recovery text for Notes Trash failures
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace raw request errors from permanent deletion and Empty Trash with action-specific recovery text. Refs #3132 Q14.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both failures explain scope changes without leaking raw server messages.
- [x] #2 Preserve current-operation guards and specific version-conflict recovery.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses existing Notes mutation guards and shared request classification. Four red regressions then vitest run NotesManagerPage.nl15.trash-polish server-error-message.test passed 45 tests. Playwright Chrome verified the English locale with the formatter and Ant messages at 320/390/1280 using simulated failures. Copy lint, five copy tests, shared lint after reducing two stale any suppressions, strict and scoped TS and ratchet passed. No Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced raw Trash errors with action-specific messages and recovery guidance, including version conflicts and uncertain deletion outcomes.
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
