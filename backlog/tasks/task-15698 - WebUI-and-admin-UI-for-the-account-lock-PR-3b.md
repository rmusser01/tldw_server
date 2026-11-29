---
id: TASK-15698
title: WebUI and admin UI for the account lock (PR 3b)
status: To Do
labels:
- authnz
- webui
- security
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI half of ADR-104: redeem unlock links by a click, react to account_locked, lock from Active sessions, restore suspended keys, set a password from the reset link, admin unlock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 /auth/magic-link names the address the link signs in to (and what an unlock or take-back link does) before the button, says when this browser is signed in to another account, removes the token from the address bar on load, redeems only on a click, and lands on Active sessions with a one-time notice after an unlock link or on / otherwise; a refused link offers Send me a new link
- [ ] #2 /auth/* pages are served with Referrer-Policy no-referrer, and the browser Sentry config (loaded by webpack builds with NEXT_PUBLIC_SENTRY_DSN) replaces token= values
- [ ] #3 A 423 account_locked at sign-in shows the locked panel with Send me a new link; the Settings and onboarding forms show a locked sentence
- [ ] #4 A 423 account_locked on a signed-in WebUI request ends the session once, with no refresh and no retry, and the sign-in page shows the locked notice
- [ ] #5 Active sessions offers Lock account where available, with a confirmation that states what happens and where the link goes, says why not otherwise, and confirms a lock whose answer was lost
- [ ] #6 Active sessions lists suspended API keys with Restore and shows the after-unlock notice once
- [ ] #7 /auth/reset-password sets a new password from the mailed link and the sign-in page has Forgot password
- [ ] #8 The Server Admin users table shows Locked and an Unlock action on the step-up dialog
- [ ] #9 ADR 104, the design, the API guide, the WebUI user guide and CHANGELOG describe the WebUI; the Docs/Published mirror is refreshed
- [ ] #10 A live walk-through on a local multi-user server with SMTP passes every step; screenshots are in the PR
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
