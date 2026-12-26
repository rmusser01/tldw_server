---
id: TASK-16923
title: Exercise owner-scoped router quota reads with legacy usage records
status: Done
labels:
- tests
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both SQLite and PostgreSQL legacy router tests fail on dev because the temporary API key table lacks the owner used by the existing quota query.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Supply the real key owner and show only usage inside the permitted organizations.
- [x] #2 Keep the legacy dimension fallbacks and verify both databases on dev and with #5089.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced two missing-column failures on a326fc751b3. Test-only work. ADR-064 and ADR-067 are unchanged because neither quota behavior nor usage recording changes.
The two router cases failed with missing k.user_id on SQLite and PostgreSQL on dev and on #5089. All 40 tests across six Admin suites passed with both key owners present. All 102 integrated cases passed with #5089 including the same two router cases. Ruff and formatting passed. Bandit only flagged ordinary test assertions. No API or documentation change and no skipped tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give keys 8 and 9 their matching owners. Check the entire quota and token lists so the second organization cannot appear, while retaining unknown-value checks for missing router dimensions.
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
