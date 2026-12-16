---
id: TASK-16433
title: Disambiguate user roles in organization-filtered admin lists and exports
status: Done
labels:
- admin-ui
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16425 found HTTP 500 when combining org_id and role=user on the real admin user list or export. The user and membership tables both have a role column.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify user role and organization filters work together for lists and exports, including counts, when the membership role differs from the platform role.
- [x] #2 Exercise the relevant repository paths for both database dialects.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Recovered HTTP 500 from both mounted list and JSON export endpoints on migrated SQLite and disposable PostgreSQL. Four regression cases red before the fix. After qualifying users.role, test_admin_user_org_role_filter, test_admin_user_directory_filters, test_admin_user_api, test_admin_users_role_consistency and test_admin_users_single_user_uuid_sqlite passed (25 tests, no skips). Ruff lint, changed-range formatting, diff check and Bandit passed (0 findings). Unrelated baseline formatting differences outside changed lines retained. ADR required: no. Exercises existing contracts without changing architecture or CI policy (ADR-106).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Qualified the user table's role predicate in both dialects. Counts and returned IDs match platform role and organization membership together.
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
