---
id: TASK-18652
title: Remove files written for a note that is deleted during the save
status: To Do
labels:
- notes
- privacy
- web-clipper
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A Web Clipper save commits its note and then writes the attachment files one by one without checking again that the note exists. If the note is permanently deleted meanwhile (data-subject erasure or a trash purge), private files stay on disk with no note pointing to them. The older upload endpoint has the same gap between its note check and creating the folder. Follow-up from TASK-18615.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No files remain for a note permanently deleted during a Web Clipper save, on SQLite and PostgreSQL
- [ ] #2 No files remain for a note permanently deleted during an older attachment upload
- [ ] #3 Normal saves and re-saves, and saves of a note moved to Trash meanwhile, keep their files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
