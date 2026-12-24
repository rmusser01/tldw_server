---
id: TASK-15632
title: Session cap, new-sign-in alert and account lock
status: Done
labels:
- authnz
- security
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Limit each user to 4 signed-in sessions, alert a user's other sessions when a new one is created, and let the user lock the account (sign out everything, suspend API keys, re-entry only by emailed link). Where no email can be sent the alert offers sign-out-others instead of lock. Motivated by the unbounded single-user cookie session minting found on 2026-11-23 (TASK-15628) and by account-takeover response. This task covers the design; implementation ships as three PRs (cap; alert + sessions page; lock + email link).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Design doc approved by the owner
- [x] #2 ADR drafted for the session cap and account lock rules
- [x] #3 Implementation plan written from the approved design
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
DoD #4: records only, no code changed. #1: Docs/Design/2026-11-23-session-cap-alert-lock-design.md, 'Status: Approved by the owner 2026-11-23', merged in PR #3582 (2026-11-25 UTC). #2: Docs/ADR/104-account-security-lock.md, added in ca884d860b and merged with PR #3664 (2026-11-28 UTC). #3: the plans Docs/superpowers/plans/2026-11-23-session-cap.md (PR #3582), 2026-11-25-sign-in-alert-and-sessions-page.md, 2026-11-26-account-lock-backend.md and 2026-11-28-account-lock-webui.md. Implementation PRs: #3615 session cap (TASK-15628); #3635 sign-in alert and Active sessions page; #3664 lock backend; #3712 lock WebUI; with the follow-ups #3703, #3811 (background pause) and #3967 (take-back sweep); all eight PRs confirmed MERGED with gh pr view.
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
