---
id: TASK-16776
title: Share the Notes and Chat workspace frame and keyboard skip links
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement #3132 S6 shared workspace layout and keyboard access to content across Notes and Chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use a shared shrinkable page frame with visible-on-focus skip navigation on both pages.
- [x] #2 Keep Notes list and editor focus behavior and let Chat users bypass panels without changing routes or remounting the conversation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing responsive layout, rail and focus conventions without changing shell ownership. Verify keyboard focus, overlay dismissal and retained layout preferences.
Two new Chat tests failed before implementation. 138 Vitest checks passed across 11 suites. Scoped ESLint, strict TypeScript on the shared frame and Chat shell, copy lint and diff checks passed. Chrome verified Tab, Enter, focus and URL at 320, 1024 and 1440px using the bundled shell with test content. Scoped Bandit found zero Python lines. No user documentation change needed.
Formerly task-16471 on the #3132 branch. Renumbered by TASK-16775 to preserve the unrelated dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes and Chat share a shrinkable workspace and skip links. Skip to chat dismisses covering panels without losing desktop preferences or replacing the transcript.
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
