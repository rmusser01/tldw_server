---
id: TASK-16153
title: Converge native Notes and Chat sync database histories
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-10T17:17:00Z'
updated_date: '2026-12-10T17:20:21Z'
labels:
  - sync
  - migrations
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve populated current-dev and sync-checkpoint home databases when serving Notes, Chat, files and Reading List together.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both native SQLite and PostgreSQL installations upgrade each authentic history to the same supported schema with intact records, indexes, ownership policies and sync receipts.
- [ ] #2 Unknown and mixed catalogs or failed upgrades preserve the original contents and version.
- [ ] #3 Notes, Chat and file sync work through product routes while Reading-only enrollment preserves its scope.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: Docs/ADR/152-converge-native-notes-chat-sync-histories.md
Reason: installed SQLite and PostgreSQL histories reused schema numbers.
Reconcile native migrations and runtime routes, verify against populated versions, test rollback and role enforcement, then exercise the paired products.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->
<!-- SECTION:NOTES:END -->
