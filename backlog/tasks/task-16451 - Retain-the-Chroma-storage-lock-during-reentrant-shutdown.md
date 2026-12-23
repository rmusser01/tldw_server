---
id: TASK-16451
title: Retain the Chroma storage lock during reentrant shutdown
status: In Progress
labels:
- embeddings
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Re-entering the storage session during SDK shutdown overwrites its file descriptor. Reject re-entry while cleanup owns the handle and let the next caller acquire the lock once shutdown finishes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A cleanup callback cannot overwrite or leak the original lock.
- [x] #2 Ordinary nested calls still share a session, and failed shutdown remains quarantined.
- [x] #3 A fresh reader can enter after successful shutdown.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found while checking PR #5394. Proposed ADR-095 requires full SDK lifetime exclusion and quarantine on failed shutdown. This restores that contract without a new decision.
The regression failed at the next independent reader on unchanged dev c3286600d73 with vector_busy. The guard rejects depth-zero re-entry before descriptor replacement. Standalone regression passed. ChromaDB unit plus Claims existing-only and round-one suites had 176 passes, 2 skips, 15 expected failures and 2 unexpected passes. Ruff and formatting clean. Bandit reported only five B101 test assertions.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve the outer file descriptor while SDK callbacks run, keep ordinary nesting available and leave shutdown quarantine intact.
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
