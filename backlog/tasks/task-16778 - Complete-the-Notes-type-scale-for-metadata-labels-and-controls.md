---
id: TASK-16778
title: Complete the Notes type scale for metadata, labels and controls
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve remaining #3132 N25 fixed pixel typography in Notes, including shared hints, attachment and task metadata, knowledge history, Studio and sync conflict display.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Notes product components use the shared type scale instead of arbitrary pixel sizes. Reserve 11 px for uppercase section labels.
- [x] #2 Preserve narrow layouts, keyboard access, and readable muted labels without Ant Design overrides.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Follow ADR-142 Notes workspace conventions and existing type roles. Keep the ADR-098 drift report advisory. Verify role usage, narrow layouts and interactive states.
Vitest 204 passed across 29 suites. Shared UI lint, strict project, strict ratchet, scoped TypeScript and diff checks passed. Chrome with generated Tailwind at 320, 390 and 1280 px verified type sizes, keyboard tabs, long attachment metadata, conflict titles and URLs. Bandit found no Python files in these UI paths.
Formerly task-16476 on the #3132 branch. Renumbered by TASK-16775 to preserve the unrelated dev record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared role sizes to Notes metadata, labels and controls. Removed conflicting component defaults and covered rendered roles in regression tests.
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
