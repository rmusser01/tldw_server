---
id: TASK-15700
title: Account lock WebUI minors
status: Done
labels:
- authnz
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Minor findings the reviews and the live walk-through of the account lock WebUI (TASK-15698, PR 3b) left open. None blocks. The pull request's section 'Minors left open' has the full list with files.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A 423 account_locked answered to the retry that follows a token refresh ends the session at once (background-proxy.ts onAccountLocked, request-core.ts 423 branch), and the !hostedMode guard of that branch has a test
- [x] #2 Link page and email forms: focus moves to the message after a refusal; the Sign in button recovers when navigation rejects after a redemption; a repeated token parameter is removed from the address bar; no 'signed in to X' line for an expired session
- [x] #3 Reset page: the password fields are cleared after success, a username field lets a password manager save the new password, and a 400 without detail still shows the password rules
- [x] #4 Server Admin: the Locked badge's screen-reader text shows a formatted time; unlock refusals other than 403 have tests
- [x] #5 routes/link-connection.ts checks again for a stored connection right before it writes one (two tabs)
- [x] #6 The Sentry scrub redacts a value stored under a token key; the server and edge Sentry configs get the scrub if they are ever loaded
- [x] #7 Test hygiene from the PR 3b reviews: the double-click tests reach the ref guards, the cancel test fails when the dialog stays open, confirm mocks are restored in afterEach, the web-refresh tests print no warnings
- [x] #8 The sessions and API-key answers carry a zone designator on created_at and last_activity, so clients need no read-as-UTC rule
- [x] #9 Unrelated, found on the way: bun run verify:openapi in apps/packages/ui works in a clean install (its script resolves @tldw/api-types from apps/extension, which does not depend on it)
- [x] #10 Reset page: the mismatch and length errors are tied to their fields (aria-invalid, aria-describedby), as EmailLinkForm does
- [x] #11 Active sessions: an emptied suspended-keys section hides its heading; keys with the same name get distinguishable Restore names; an empty sent_to list is not rendered; a 401 or 403 from the lock request points at signing in again; the page asks for the sessions list once per load (concurrent identical requests already share one through bgRequest, and the new-sign-in banner and the notification subscription fetch on their own schedule by design); the page has one h1
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-01: criterion 4 reworded (it is now the last one, and the criteria after it moved up by one). "The sessions list is fetched once per load" already held for the page; a shared promise in listAuthSessions would merge nothing more and is not keyed by account. A test pins that the page asks once. Criterion 2's "expired session" is built as: the stored access token has expired and the refresh token is missing or expired too.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Backend: SessionResponse and APIKeyMetadata use one annotated type, UtcDatetime, so session and API-key times leave as UTC with Z on both backends (PostgreSQL sent them without a zone too). Shared UI: a 423 answered to the retry after a token refresh signs the browser out, and never another account (another user, or the same user id on another server); Server Admin formats the lock time; verify:openapi resolves from the shared UI package; Active sessions hides an emptied keys heading, names same-name keys apart, leaves out an empty address line, points 401 and 403 at signing in again and uses h2. Web app: refusals take the keyboard focus on the link page and in the mail form, except while the two-factor code field shows; after a sign-in whose navigation fails the button only navigates; a repeated token parameter leaves the address bar; no session line for a session that is over; the reset page clears its fields, offers the link's address to a password manager, shows the rules on a bare 400 and ties its errors to their fields; a mailed link's connection is checked again before it is written; the Sentry scrub redacts a token key, also in a JSON string and in a list of pairs, and the server and edge configs pass it. Test hygiene: the double-click tests reach the ref guards and the Cancel test fails when the dialog stays (each proven by removing the rule once); the web-refresh tests print nothing and fail on unexpected console output.
Tests: Local runs (CI on a pull request to dev runs no test suite). Full runs on dev 35f50512d5: tests/AuthNZ_SQLite 805 passed; PostgreSQL, every test file that uses the changed fixture (tests/AuthNZ/integration, tests/AuthNZ_Postgres and 12 files elsewhere) 1208 passed and 27 skipped, the two skipped Claims files 57 passed with RUN_JOBS=1, tests/Jobs 4146 passed, tests/MCP_unified and tests/Resource_Governance 1624 passed; AuthNZ unit, Admin and Utils 5953 passed, with 6 failures and 1 error that are dev's own; lint, Docs and the Backlog format ratchet 808 passed; frontend: shared UI 11096 passed, web app 37825 passed, admin-ui 800 passed, and every failing frontend test also fails on plain dev (compared by name). After the rebase onto dev bed3886c14: the Python tests this change touches 93 passed on SQLite and 71 on PostgreSQL (the lock module among them); lint and Docs 806 passed, with 2 ratchet failures that plain dev has too; the frontend test files this change touches and the Settings and Admin folders pass, except two timing-sensitive files that fail under machine load and pass 6 of 6 on plain dev and on the branch when run alternately. The pull request lists every run.
Documentation: ADR 104, the design document, the AuthNZ API guide, the CHANGELOG.
Known skips: not checked in a browser or with a screen reader (focus on the link page, the announcement of the keys section's status line, a password manager picking up the Account email field); a clean-install verify:openapi was not reproduced. Bandit is not installed locally; ruff's S rules on the touched application files report nothing on a line this change added or changed. Follow-up TASK-15976.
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
