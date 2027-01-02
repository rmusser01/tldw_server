---
id: TASK-18652
title: Remove files written for a note that is deleted during the save
status: Done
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
- [x] #1 No files remain for a note permanently deleted during a Web Clipper save, on SQLite and PostgreSQL
- [x] #2 No files remain for a note permanently deleted during an older attachment upload
- [x] #3 Normal saves and re-saves, and saves of a note moved to Trash meanwhile, keep their files
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reason: applies the existing permanent-delete rules to files that are still being written.
Both writers check the note after their last write, also after an error, and remove that note's folder when the note is gone. A clip save then ends in a conflict (409) and an upload in 404. A note only moved to Trash keeps its files. The folder cleanup no longer stops at a file that another cleanup has already taken.
Reproduced first: on the old code files stayed after a trash purge and after erasure, on SQLite and PostgreSQL.
Verification: 1,519 tests of the affected suites passed with none skipped, including the PostgreSQL cases on PostgreSQL 18. Pre-commit, Bandit and the mypy ratchet: no new findings. Opus review: two rounds, nothing left open for this change.
Known limits:
- If the database read of the check itself fails, the files stay and that error replaces the original one.
- A clip saved again under the same id between the check and the folder removal loses its new files. A trash purge already had the same window.
- The confirmed Sync purge does not remove this folder. An older upload that overlaps it could leave files, and the owner's Notes reads would be refused until they are removed. Traced by reading, not reproduced.
TASK-18615 (PR 6106) skips files that a save removes during an erasure, so the two changes can land in either order. The second one should update the Web Clipper comment in `_erase_notes`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A note that is permanently deleted while a Web Clipper save or an older attachment upload is writing its files no longer leaves those files on disk, on SQLite and PostgreSQL. Normal saves, re-saves and notes in Trash keep their files.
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
