---
id: TASK-16821
title: Give Notes Dock request failures shared recovery guidance
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared error formatter for Notes Dock reads and uncertain writes in #3132 Q14.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Load and open errors suggest recovery for the current request without raw error details.
- [x] #2 Save and task errors guide users to check changes before retrying while preserving version conflicts and stale-operation guards.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared request formatter and existing scope and conflict handling. bunx vitest run --maxWorkers=2 NotesDockPanel. server-error-message.test passed 105 tests. Copy lint and five copy tests passed. Strict TS, ratchet and scoped tsc passed. Scoped ESLint matched the existing baseline. Bandit found no Python in Notes Dock. Playwright rendered localized Ant Design messages at 320, 390 and 1280px with no overflow or raw details. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain how to recover from Notes Dock request errors and check uncertain writes before retrying. Keep dirty drafts and existing version-conflict handling.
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
