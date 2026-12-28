---
id: TASK-18590
title: Erase Sync history and unlink devices during data-subject erasure
status: In Progress
labels:
- sync
- privacy
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data-subject erasure removes notes, chats and media but leaves their Sync v2 copies readable, and linked devices can upload erased content again. Add a Sync history category that runs first, unlinks devices and removes the subject's Sync store, attachment files, chat continuity store and unsent queue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Erasing notes, chats or media removes the subject's Sync envelopes, object states, conflicts, keys, attachments and uploads on SQLite and PostgreSQL
- [ ] #2 Other users' Sync rows and files are unchanged, including an attachment file two users share
- [ ] #3 An unlinked device is refused until the user links again, and an interrupted erasure resumes to completion
- [ ] #4 The chat continuity store and unsent Sync queue are cleared for the subject only
- [ ] #5 Erasure without Notes stops before deleting anything when the subject has note files stored only in Sync
- [ ] #6 Both admin screens offer the category and explain that devices are unlinked
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/373-data-subject-erasure-of-sync-history.md. Reason: sets a durable rule for privacy, persistence and device access. Plan: Docs/superpowers/plans/2026-12-28-dsr-sync-history-erasure.md
Renumbered from TASK-18551, which PR 6097 already uses. Covers what TASK-18531 in PR 6095 (erase synced copies of chats) asks for.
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
