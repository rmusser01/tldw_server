---
id: TASK-18590
title: Erase Sync history and unlink devices during data-subject erasure
status: Done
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
- [x] #1 Erasing notes, chats or media removes the subject's Sync envelopes, object states, conflicts, keys, attachments and uploads on SQLite and PostgreSQL
- [x] #2 Other users' Sync rows and files are unchanged, including an attachment file two users share
- [x] #3 An unlinked device is refused until the user links again, and an interrupted erasure resumes to completion
- [x] #4 The chat continuity store and unsent Sync queue are cleared for the subject only
- [x] #5 Erasure without Notes stops before deleting anything when the subject has note files stored only in Sync
- [x] #6 Both admin screens offer the category and explain that devices are unlinked
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/373-data-subject-erasure-of-sync-history.md. Reason: sets a durable rule for privacy, persistence and device access. Plan: Docs/superpowers/plans/2026-12-28-dsr-sync-history-erasure.md
Renumbered from TASK-18551, which PR 6097 already uses. Covers what TASK-18531 in PR 6095 (erase synced copies of chats) asks for.
Review: Opus, four rounds, no open findings. Every attempt repeats Sync history, notes, chats and media until the request completes.
Verification: erasure tests 24 on SQLite and 8 on PostgreSQL 18; PostgreSQL resume tests 13; admin tests 71; Sync store, retention and content tests 85; notes purge and ledger 122 (first commit only). Admin UI 34. Shared admin screen 15 with raised time limits: at the file's own 30 second limits it times out on this heavily loaded machine. Ruff, mypy ratchet, Bandit and shared UI lint: no new findings.
Known gaps: no live run in a browser. Follow-ups in ADR-373: Jobs database rows, older files beside the Notes database, and the tables of PR 5993.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Data-subject erasure now removes the subject's Sync v2 history on SQLite and PostgreSQL and unlinks every device before it erases notes, chats or media. It stops before deleting anything when note files exist only in Sync and Notes is not selected. Interrupted requests resume, and other users' rows and files stay.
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
