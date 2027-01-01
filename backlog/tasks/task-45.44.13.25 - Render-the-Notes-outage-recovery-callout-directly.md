---
id: TASK-45.44.13.25
title: Render the Notes outage recovery callout directly
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up on TASK-45.44.13.14 and remove the remaining NotesServerUnavailableBanner guard finding under https://github.com/rmusser01/tldw_server/issues/1670. Keep the Notes outage copy, action, and persistent live region.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the canonical recovery callout at the only editor call site without a single-use wrapper.
- [x] #2 Keep the same localized polite status region across healthy, unavailable, and retried states.
- [x] #3 Remove only the Notes recovery finding without baseline or guard rule changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Notes editor now renders the canonical degraded RecoveryCallout directly and keeps one separate, persistent polite status region. Removed the single-use banner wrapper. The localized copy, Retry action, and offline draft behavior are unchanged.

The strengthened outage test passed before and after the refactor. It verifies that the localized announcement stays on the same DOM node through an outage and clears on successful retry. All 74 focused Notes and guard tests passed, including offline drafting and save recovery.

Changed-file ESLint, focused TypeScript with UI project settings, task normalization, and git diff --check passed. Bandit skipped because no Python files changed.

The full guard removed only the NotesServerUnavailableBanner finding (62 to 61 blocked repo-wide and 5 to 4 in the long-tail area). It still exits 1 for other findings; 21 active exceptions and 16 stale rows remain unchanged. No edits to guard rules or its baseline.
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
