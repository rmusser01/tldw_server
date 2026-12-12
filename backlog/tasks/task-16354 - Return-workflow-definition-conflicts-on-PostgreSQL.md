---
id: TASK-16354
title: Return workflow definition conflicts on PostgreSQL
status: Done
labels:
- workflows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give callers the existing duplicate name and version refusal when the PostgreSQL content backend reports a uniqueness violation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Create and version return the existing HTTP 422 duplicate response on SQLite and PostgreSQL and leave the original definition intact.
- [x] #2 Verify the behavior at the authenticated API boundary against both real backends.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This restores the existing HTTP 422 contract across the content backends covered by Docs/ADR/020-db-management-per-user-paths-and-content-backend.md. Plan: reproduce both duplicate routes with the existing dual-backend fixture, map the typed unique exception at both routes, and verify adjacent API and authorization cases.
The real PostgreSQL request reproduced the uncaught uniqueness error, while SQLite returned its existing duplicate response. After mapping UniqueConstraintError at create and version, seven targeted API cases passed, including duplicate preservation on SQLite and PostgreSQL, regular versioning and authenticated account scoping. Changed test file passes Ruff and formatting. Three existing endpoint lint diagnostics match the base. Bandit found zero issues in the endpoint using the installed Chatbook environment because the server environment lacks Bandit. The Chatbook companion branch documents compatibility with older servers.
PR #4610 previously shared TASK-16190 with #4609. Verified five workflow version tests including duplicate preservation on PostgreSQL and SQLite. No new ADR required because the API keeps its existing 422 response.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Both workflow definition write routes now return their existing HTTP 422 duplicate response on either backend and preserve the original row.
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
