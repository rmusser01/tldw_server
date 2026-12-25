---
id: TASK-16135
title: An API key created by a request checked before a take-back, committed after
  its last sweep, survives it
status: To Do
labels:
- authnz
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR 104 known limit (the API-key half of the in-flight limit, out of scope for TASK-15685 part a by its Bound): a request whose lock check passed while the intruder's newer address had unlocked can create an API key that commits after the winning take-back's last sweep; the key survives because keys carry no issue time to compare with credentials_valid_after. TASK-15685 part a closed the SSO-link half by writing the link under the identity-write guard (assert_identity_write_allowed with the request's credential_checked_at).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An API key created by a request whose lock check preceded a completed take-back is refused at creation, or is suspended by the take-back, on SQLite and PostgreSQL
- [ ] #2 ADR 104's known limit for API keys is removed or narrowed to what remains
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
