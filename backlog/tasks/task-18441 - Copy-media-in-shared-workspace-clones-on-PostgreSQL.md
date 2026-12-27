---
id: TASK-18441
title: Copy media in shared-workspace clones on PostgreSQL
status: In Progress
labels:
- sharing
- postgresql
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Shared-workspace clones publish as succeeded/partial without documents when the content database is PostgreSQL. The clone worker opens Media sessions without a content scope, so row-level security refuses the copied rows. Run every Media call of the clone job as the session's own user.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each Media call of the clone job runs with the scope of the session's own user and is_admin false: source owner for source reads, recipient for target calls
- [ ] #2 A PostgreSQL test runs the worker path under a NOSUPERUSER NOBYPASSRLS role with no surrounding scope, and fails without the fix
- [ ] #3 On a live server with a restricted role the recipient can read the copied documents, another user cannot, and permission removed mid-copy cleans up
- [ ] #4 Other out-of-request callers of managed_media_db_for_owner are checked and any gap is listed as a follow-up
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fix binds the existing content scope at the clone worker's existing Media session boundary; no new boundary, schema or policy.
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
