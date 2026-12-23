---
id: TASK-17737
title: Erase native workspaces when an account's data is erased
status: To Do
created_date: 2026-12-23 00:28
labels:
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data subject erasure removes media, chats, notes, embeddings and audit events, but no workspace rows. Private claim reviews and comparisons are removed with their workspace, so today they remain after an erasure request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An erasure request removes the owner's workspaces with every private child on SQLite and PostgreSQL.
- [ ] #2 Other owners' workspaces are untouched.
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
