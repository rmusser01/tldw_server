---
id: TASK-16617
title: Add screen reader smoke steps to Chat release checklists (#3132 AX-11)
status: Done
labels:
- documentation
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
AX-11 requests a release smoke check for actual screen-reader speech. Document how to verify streaming, focus, headings and message labels on the WebUI and side panel with one shared procedure.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both client release checklists link to a shared manual procedure covering the transcript and reply announcements.
- [x] #2 The procedure distinguishes listening results from automated evidence and records environment, expected speech and defects.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Documents existing WebUI and extension transcript behavior. Confirmed missing screen reader checks before changes. Used Node fs.statSync to verify both checklist links resolve to the shared procedure and all three local references resolve. Checked labels and shortcuts against source, reviewed the five listening steps and ran git diff --check. Documentation only, no Python or runtime code. Actual screen reader listening is untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Link both release checklists to a common listening test and distinguish recorded speech from automated evidence.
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
