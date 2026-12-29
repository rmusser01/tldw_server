---
id: TASK-18615
title: Remove older note attachment files during data-subject erasure
status: Done
labels:
- notes
- privacy
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data-subject erasure of Notes deletes the notes but leaves the files that the older attachment upload path and the Web Clipper store in the user's `notes_attachments` folder, and still reports the request as completed. Follow-up from ADR-373 (TASK-18590). The Sync v2 attachment store is out of scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Erasing Notes removes the subject's older attachment files on SQLite and PostgreSQL
- [x] #2 Other users' attachment files are unchanged
- [x] #3 A failure while files are removed fails the category, and the next attempt finishes the job
- [x] #4 A file that another cleanup removes first does not fail the category
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reason: applies the existing erasure rules to one more folder of the same category.
The Notes handler removes the user's whole `notes_attachments` folder after the notes are gone. The folder holds only note attachments, so this also covers files left by an earlier failed trash cleanup. The category is checkpointed only after the files are gone, so an interrupted or failed request can be executed again and finishes the job.
Reproduced first: on the old code the files stayed on SQLite and PostgreSQL, and the request still reported completed.
Verification: 130 of 131 erasure, admin and semantic erasure tests passed in the last wide run, including the PostgreSQL cases on PostgreSQL 18; 3 existing SQLite-only tests skip. The one failure, `test_timeout_waits_for_backend_quiescence_before_returning`, has a 0.2 second limit that the loaded Mac missed; it passed on a rerun, and this change does not touch the code it covers. Ruff, Bandit and the mypy ratchet: no new findings. The new tests fail when removal errors are swallowed or vanished folders are not tolerated, and pass with the `rmtree` variant that Windows uses (forced on macOS). Opus review: four rounds, no open findings except the Web Clipper gap below.
Known gaps:
- A Web Clipper save already running during the erasure can write files again, because it does not recheck that its note still exists. TASK-18652 (branch `claude/web-clip-deleted-note-files`) fixes this in the writers; those can then remove the same files as an erasure, so the erasure skips files that are already gone. A normal upload has the same gap only between its note check and creating the folder.
- After a failed file removal, the retry records zero deleted notes. The server log keeps the number.
- Users whose Notes were erased earlier need a new Notes erasure. Its preview counts notes, not files.
- ADR-373 (PR 6102) lists these files as a follow-up; that sentence is out of date once both changes land.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Erasing a user's Notes now also removes the attachment files that the older upload path and the Web Clipper store beside the Notes database, on SQLite and PostgreSQL. Other users' files stay, and a failed removal fails the category so that the next attempt finishes it.
<!-- SECTION:FINAL_SUMMARY:END -->
