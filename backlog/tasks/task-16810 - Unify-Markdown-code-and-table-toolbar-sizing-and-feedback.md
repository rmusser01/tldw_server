---
id: TASK-16810
title: Unify Markdown code and table toolbar sizing and feedback
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N25 and N26 toolbar typography in shared code blocks, table controls and live copy feedback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared caption and control sizes in both slim and full toolbars.
- [x] #2 Keep long language names, copy feedback, table actions and keyboard controls usable at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing role tokens to the shared Markdown controls and preserve live announcements.
Six red assertions reproduced toolbar sizing issues. Vitest final run passed all 97 tests in 12 suites with existing frontend PostCSS linked for both client themes. Chrome with actual TableBlock and CodeBlockToolbar verified Enter, exact clipboard payload, status, long language label, View table action and touch sizes at 320/390/1280 px. Strict project, strict ratchet, scoped TypeScript, shared lint and diff checks passed. Bandit found no Python files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared typography to Markdown code and table actions, wrapped narrow controls and copy feedback, and retained keyboard and live-region behavior.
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
