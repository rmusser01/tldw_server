---
id: TASK-15700
title: Account lock WebUI minors
status: To Do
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
- [ ] #1 A 423 account_locked answered to the retry that follows a token refresh ends the session at once (background-proxy.ts onAccountLocked, request-core.ts 423 branch), and the !hostedMode guard of that branch has a test
- [ ] #2 Link page and email forms: focus moves to the message after a refusal; the Sign in button recovers when navigation rejects after a redemption; a repeated token parameter is removed from the address bar; no 'signed in to X' line for an expired session
- [ ] #3 Reset page: the password fields are cleared after success, a username field lets a password manager save the new password, and a 400 without detail still shows the password rules
- [ ] #4 Active sessions: an emptied suspended-keys section hides its heading; keys with the same name get distinguishable Restore names; an empty sent_to list is not rendered; a 401 or 403 from the lock request points at signing in again; the sessions list is fetched once per load; the page has one h1
- [ ] #5 Server Admin: the Locked badge's screen-reader text shows a formatted time; unlock refusals other than 403 have tests
- [ ] #6 routes/link-connection.ts checks again for a stored connection right before it writes one (two tabs)
- [ ] #7 The Sentry scrub redacts a value stored under a token key; the server and edge Sentry configs get the scrub if they are ever loaded
- [ ] #8 Test hygiene from the PR 3b reviews: the double-click tests reach the ref guards, the cancel test fails when the dialog stays open, confirm mocks are restored in afterEach, the web-refresh tests print no warnings
- [ ] #9 The sessions and API-key answers carry a zone designator on created_at and last_activity, so clients need no read-as-UTC rule
- [ ] #10 Unrelated, found on the way: bun run verify:openapi in apps/packages/ui works in a clean install (its script resolves @tldw/api-types from apps/extension, which does not depend on it)
- [ ] #11 Reset page: the mismatch and length errors are tied to their fields (aria-invalid, aria-describedby), as EmailLinkForm does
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
