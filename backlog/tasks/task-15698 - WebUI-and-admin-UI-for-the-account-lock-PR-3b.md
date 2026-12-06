---
id: TASK-15698
title: WebUI and admin UI for the account lock (PR 3b)
status: Done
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
- [x] #1 /auth/* pages are served with Referrer-Policy no-referrer, and the browser Sentry config (loaded by webpack builds with NEXT_PUBLIC_SENTRY_DSN) replaces token= values
- [x] #2 A 423 account_locked at sign-in shows the locked panel with Send me a new link; the Settings and onboarding forms show a locked sentence
- [x] #3 A 423 account_locked on a signed-in WebUI request ends the session once, with no refresh and no retry, and the sign-in page shows the locked notice
- [x] #4 Active sessions offers Lock account where available, with a confirmation that states what happens and where the link goes, says why not otherwise, and confirms a lock whose answer was lost
- [x] #5 Active sessions lists suspended API keys with Restore and shows the after-unlock notice once
- [x] #6 /auth/reset-password sets a new password from the mailed link and the sign-in page has Forgot password
- [x] #7 The Server Admin users table shows Locked and an Unlock action on the step-up dialog
- [x] #8 ADR 104, the design, the API guide, the WebUI user guide and CHANGELOG describe the WebUI; the Docs/Published mirror is refreshed
- [x] #9 /auth/magic-link names the address the link signs in to (and what an unlock or take-back link does) before the button, says when this browser is signed in to another account, removes the token from the address bar on load, redeems only on a click, and lands on Active sessions with a one-time notice after an unlock link or on / otherwise; a refused link offers Send me a new link where a new link can help
- [x] #10 A live walk-through on a local multi-user server with SMTP passes every step; the PR lists each step's result, and the screenshots are attached to the PR or named in it
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verification, local (a PR to dev gets static checks only, ADR-106), on the branch rebased on dev 99ecd0404c. Python: tests/AuthNZ_SQLite 719 passed; test_account_lock_postgres.py and test_magic_link_flow_integration.py on a local PostgreSQL container 57 passed, none skipped; tests/AuthNZ/unit and tests/AuthNZ_Unit 3885 passed, 1 skipped (test_byok_runtime.py:2704, installed aiosqlite has no InterfaceError); tests/lint and tests/Docs 682 passed; test-quality triage, OpenAPI fingerprint and shard coverage OK. Frontend: shared UI directories 705 files passed, 2 failed (chat-document-processing fails the same on dev; ServicePromptsSettings is flaky on dev); web app 3174 files passed, 22 failed, all shared-UI files the web config also picks up, and the same 45 tests fail with apps at the dev version; extension config passed; web and strict type-checks 0 errors; shared UI type-check 2 errors in Watchlists tests that came from dev; lint, hooks, import cycles and i18n clean; design-system count 102, unchanged. Playwright against the local app: hosted-placeholder-routes 6 passed, route-heading-governance 8 passed. Live walk-through run twice: the first found six defects (CSRF refused the four email-link routes; a browser that never connected could not use a link in default or quickstart mode; an empty address field; times eight hours off; a stale spec), all fixed; the second, with CSRF on, passed Steps 1 to 14 and six added checks. Not run: Bandit (not installed locally); the hosted branch of hosted-placeholder-routes; the page-inventory smoke; stage4-axe on /login; the request budget. Follow-ups: TASK-15699 (admin-ui), TASK-15700 (minors).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The WebUI half of the account lock (ADR 104). /auth/magic-link names the account and signs in on a click; /auth/reset-password and Forgot password are real; a locked account shows a locked panel at sign-in and ends a signed-in browser session once, with a notice; Active sessions locks the account, lists suspended API keys with Restore and shows the after-unlock notice; Server Admin shows Locked and unlocks. A browser that never connected can use a mailed link. Server: the lock mail names the Settings token field, and the four email-link routes are exempt from the CSRF check. /auth pages send no Referer and the browser Sentry config scrubs token values.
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
