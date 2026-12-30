---
id: TASK-18660
title: Erase embeddings messages and Jobs audit entries during data-subject erasure
status: In Progress
labels:
- jobs
- embeddings
- privacy
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a data-subject erasure two stores still hold the user's text or records. Handled embeddings messages are acknowledged but never removed from the Redis streams, failed ones stay in the dead-letter streams, and requeue keys have no expiry. The optional jobs_audit.db keeps the user's entries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A handled embeddings message leaves its stream, and workers remove those that earlier versions left
- [x] #2 An erasure deletes the user's messages, dead letters, checkpoints and requeue keys from Redis
- [x] #3 An erasure deletes the user's entries in jobs_audit.db, also when auditing is off by now
- [x] #4 Other users' messages are unchanged and their waiting work still runs
- [x] #5 A Redis that is set up but unreachable fails the erasure, and a server without Redis can still erase
- [x] #6 ADR-374 no longer lists the two gaps
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/374-data-subject-erasure-of-background-jobs.md (points 8 to 10). Reason: extends its rule for privacy to two more stores.
Lands after TASK-18620 (PR 6108), which adds the background_jobs category.
The user chose on 2026-12-29 that an erasure deletes failed messages.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
