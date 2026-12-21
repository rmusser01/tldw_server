---
id: TASK-15969
title: Use shared typography in the saved role-play setups panel
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4120
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to saved role-play setup names, summaries, and guidance.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Setup names, metadata, empty guidance, and delete confirmation use shared typography.
- [x] #2 Save and rename fields, long summary values, and confirmation controls fit narrow drawers with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This change reuses shared type roles in one existing panel. No new ADR is needed.
Verification. Two new typography assertions failed on the old classes before the change. The final focused Vitest suite passed 76 tests. Local Chromium passed 48 layout cases at 240, 320, and 768 pixels with standard and enlarged typography in both client stylesheets. The WebUI typecheck, extension compile, and scoped ESLint with zero warnings passed. The shared UI typecheck and product typography guard reproduced the 12 and 27 existing dev findings respectively. Bandit found no Python code in the touched paths. No documentation changes were needed for the existing saved setup flow.
Published draft PR #4120 against dev. The publish check passed 77 focused Vitest tests and 48 Chromium layout cases.
Rebased #4120 on 49b6f1ecbe. The current label uses role-play and the queued Chat revision shortens it. Reproduced two failing typography cases on a combined export. Match only the two full accessible labels and keep every typography, preview and deletion check. Both standalone tests and all 1,006 tests across 57 suites on the combined export passed. ESLint and diff checks passed. No Python change for Bandit. No ADR change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared body and caption roles to saved setup names, summaries, guidance, and deletion confirmation. Long summaries and confirmations wrap, and the save and rename fields fit narrow drawers.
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
