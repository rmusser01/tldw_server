---
id: TASK-16482
title: A TOTP code is accepted more than once within its window
status: In Progress
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the live check of 2026-12-15 (TOTP note, live-c/report.md line 164; investigation inv-L-totp). A TOTP code stays valid for its whole window and can be reused at sign-in and on emailed links.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A TOTP code accepted once (at sign-in, on an emailed link, or turning MFA on) is refused at /auth/mfa/login and /auth/magic-link/verify for the rest of its window, answered as a wrong code, on SQLite and PostgreSQL.
- [ ] #2 Concurrent uses of one code sign in at most once.
- [ ] #3 ADR 104's known limit is removed and the API guide says a code works once.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no — F4 adds a guard inside ADR-104's accepted design and removes the known limit the ADR states; its rationale is unchanged, as with the earlier in-place amendments listed on its Related task line. F1-F3 are client defects.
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
