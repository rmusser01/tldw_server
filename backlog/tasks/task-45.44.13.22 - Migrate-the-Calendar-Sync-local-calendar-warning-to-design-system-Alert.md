---
id: TASK-45.44.13.22
title: Migrate the Calendar Sync local-calendar warning to design-system Alert
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove the CalendarSyncSettings product-state guard finding tracked by https://github.com/rmusser01/tldw_server/issues/1670. Preserve the existing missing-local-calendar condition, message, and alert role.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared warning Alert when no local calendars exist.
- [x] #2 Cover the warning through the rendered alert role and design-system marker.
- [x] #3 Remove only the Calendar Sync guard finding without baseline changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced the missing-local-calendar AntD warning with the shared warning Alert. Its trigger, message, and alert role are unchanged. Added coverage through the rendered alert role and design-system marker.

The new regression failed before the migration. All 88 Calendar Sync, Calendar Page, and guard tests passed serially without changing their timeouts. The initial concurrent run timed out in five existing tests; no assertions failed on the serial rerun. Changed-file ESLint and git diff --check passed.

Compared with dev, the full product-state guard removes exactly the Calendar Sync finding (62 to 61 blocked). The 21 active exceptions and 16 stale rows are unchanged. The guard still exits 1 for the remaining repo-wide findings.

TypeScript completed with the same 32 diagnostics as the verified dev baseline, none in the touched files. Bandit was skipped because no Python files changed.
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
