---
id: TASK-16825
title: Give Notes task actions and Studio diagram updates shared recovery messages
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove raw error messages from Notes task writes, task reconciliation and Studio diagram notifications under #3132 Q14. Preserve the task announcement and conflict behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All seven Tasks workspace writes and both Notes page notifications use localized summaries and shared recovery advice.
- [x] #2 Scope changes, conflicts and uncertain writes have actionable recovery. Failed changes never announce success or show raw errors.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing request formatter and localization pattern. bunx vitest run --maxWorkers=2 NotesTasksWorkspace.announcements NotesManagerPage.nl15.trash-polish NotesManagerPage.stage22.accessibility-regression server-error-message.test notes-studio.test notes-tasks.test passed 66 tests. bunx vitest run NotesUxRemediation.adr142 passed 19 tests. Copy lint and five tests, strict TS, strict ratchet, scoped tsc, shared hooks and diff checks passed. Bandit found no Python in the UI paths. Playwright mounted Notes Tasks at 320 and 1024px with 409, 412 and 503 fixtures and verified the task stays unchecked without a success announcement or raw message. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Explain uncertain task and diagram changes in plain language with guidance for the current failure. Removed nine obsolete any suppressions.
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
