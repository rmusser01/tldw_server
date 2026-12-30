---
id: TASK-16142
title: magic-link/request's first lookup scans users on every anonymous request
status: To Do
labels:
- authnz
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15685 #3 indexed the previous-address lookup (idx_users_previous_email_lower), but magic-link/request's first lookup, lower(username) = ? OR lower(email) = ?, has no index on either backend, so every anonymous magic-link request still scans users once. ADR 104 records it. Decide between expression indexes on LOWER(username) and LOWER(email) (SQLite migration plus a PostgreSQL ensure, as TASK-15685 #3 did) and a lookup that uses the existing indexes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An anonymous magic-link request for an unknown address reads users by index on both backends, proven by an EXPLAIN test per backend that fails without the change
- [ ] #2 ADR 104's note that magic-link/request still scans for its first lookup is removed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Covered by TASK-15721.1763 (#5734), which adds idx_users_username_lower and idx_users_email_lower; PR D dropped its duplicate (dry run D, 2026-12-18).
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
