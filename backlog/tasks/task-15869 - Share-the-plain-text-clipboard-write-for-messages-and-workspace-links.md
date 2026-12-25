---
id: TASK-15869
title: Share the plain-text clipboard write for messages and workspace links
status: Done
labels:
- webui
- clipboard
- reuse
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15723.236. Both callers already await the browser on dev. Share their support check and plain-text write through a lightweight helper. Workspace URLs must remain literal; reasoning cleanup and rich HTML belong to the message path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Raw workspace links and the plain fallback for messages use the same awaited browser write while rich writes retain their current behavior.
- [x] #2 Absent and denied clipboard access reach the caller. Neither UI confirms an outstanding write; the generated share URL remains available for manual copy on refusal.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reconcile the remaining shared implementation after 811c15ba548a fixed message outcomes and 34ba99552742 fixed workspace outcomes. Existing platform and feedback contracts apply. No new ADR is required.
On dev the message fallback threw a generic TypeError when the clipboard was absent. After the change all 30 cases in six clipboard and share suites pass, including a literal generated link, an outstanding write, unavailable clipboard, and refused rich and plain writes. The WebUI TypeScript check passed. ESLint reported only the existing any in the message formatter. The changed implementation is TypeScript and Bandit has no Python code to analyze.
Review https://github.com/rmusser01/tldw_server/pull/3838 targets dev. Two native Chromium checks passed on the integrated WebUI with controlled API responses and real clipboard permission. Enter copied the generated workspace URL exactly and the UI confirmed it. Space and pointer copied the second evaluation and run IDs without changing the selected first records.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Message plain-text writes and workspace share links now use the same awaited browser operation. A generated URL stays available when copying fails. Message reasoning cleanup and rich HTML formatting remain in the message formatter.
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
