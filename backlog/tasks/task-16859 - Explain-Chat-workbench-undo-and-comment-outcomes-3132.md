---
id: TASK-16859
title: Explain Chat workbench undo and comment outcomes (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Changes panel exposes raw undo failures, drops failed feedback requests and cannot distinguish an accepted write from an unavailable refresh. Use shared recovery copy and accessible outcomes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Undo conflicts and failed writes provide safe recovery without raw backend text. Preserve drafts on failure and avoid duplicate submissions.
- [x] #2 Separate confirmed writes from refresh failures, keep outcomes scoped to the current target and verify keyboard and screen-reader behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the existing request classifiers, status and alert semantics, and confirmed reverted paths. Five regression cases and a pending focus test failed before fixes. bunx vitest run --maxWorkers=2 Workbench agent-workbench server-error-message.test.ts chat-notes-color-classes.guard.test.ts passed 63 tests. Playwright Chrome at 320/375/768/1024/1920 with a seeded workbench store and simulated API transport checked keyboard submission, retained focus, duplicate prevention, rejected and accepted comments, conflicts, failed refresh after accepted undo and width. Live initial turn population was not verified. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Changes reports undo and feedback outcomes with recovery guidance, keeps drafts scoped to each file and distinguishes a successful write from a failed refresh.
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
