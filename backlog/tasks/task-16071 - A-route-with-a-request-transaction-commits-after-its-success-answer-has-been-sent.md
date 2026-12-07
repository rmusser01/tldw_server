---
id: TASK-16071
title: A route with a request transaction commits after its success answer has been
  sent
status: To Do
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682, not reproduced. get_db_transaction (API_Deps/auth_deps.py) commits when the dependency exits, which for the default dependency scope is after the response has been sent: a commit that fails (for example after a SQLite busy timeout) raises when the client already has its success answer for a write that did not happen. Depends(get_db_transaction, scope="function"), used by admin_registration's create_registration_code since dev 1e8841d06a, ends the transaction before the response.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test shows a write route answering success while its commit fails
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
