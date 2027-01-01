---
id: TASK-16337
title: 'GitHub #3132: Use shared typography in the Chat agent plan strip'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4703
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to the agent plan disclosure. Keep the progress count visible and wrap long expanded task titles and details in the composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The plan disclosure and task details use shared caption typography. The progress count uses tabular numerals and the disclosure has a 32 px minimum height.
- [x] #2 The collapsed plan keeps its progress count and single-line active step. Long task titles and details wrap in the expanded list.
- [x] #3 Verify keyboard expansion and collapse, progress counts, and the completed and empty states with synthetic plan data.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-140 governs agent plan updates and ADR-151 governs the adaptive Chat workbench. The presentation update follows those decisions. Base 7afe0a73fc93d020aaea2fb8e8a35a0a94ef4442.
The plan disclosure uses shared caption typography and the compact 32 px control height. The progress count uses tabular numerals and stays visible alongside the single-line current step summary. Expanded task titles and details wrap in the composer.

The new Vitest assertion and the 320 px Chrome fixture check failed on the dev base. All 20 focused tests and scoped ESLint passed after the update. Chrome fixture checks passed at 320 px and 760 px in light and dark themes, with additional checks for completed and empty plans. The fixture covered long titles and details, count legibility, contrast, and keyboard expansion and collapse.

The UI type checker reports the same 32 diagnostic messages as the dev base. One pre-existing diagnostic in the test file moved two lines with the new assertions. Bandit completed on the touched scope and reported zero Python lines. The requester waived the human change summary.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
