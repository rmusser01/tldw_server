---
id: TASK-18001
title: Say that the server failed when a sign-in cannot be checked
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the live check of PR 6035; the same on dev. While PostgreSQL is down, signed-in requests answer 401 with 'Could not validate credentials' or 'Token has been revoked'. Access is refused safely, no internals are shown, and the same sign-in works again afterwards, because the refresh answers 500. But the text is wrong and other clients may sign people out. is_token_blacklisted already takes strict=True to tell an outage from a revocation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Requests during a database outage answer 503 and never let anyone in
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
