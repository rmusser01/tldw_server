---
id: TASK-15800
title: Use the verified share password for imports and prototype collaboration
status: Done
labels:
- webui
- sharing
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Public Share route verifies a password, but the ordinary import omits it and the prototype route loses it in the WebUI navigation shim. Reuse only the password verified for the selected token. Follow-up to TASK-15723.10 and .207.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Signed-in protected import submits the verified password once. An unprotected import sends an empty body and an unrelated or replaced token cannot reuse verification.
- [x] #2 The prototype exchange uses the verified password after one entry. It stays out of URLs, browser history, and persisted storage, and direct visits and reloads can re-prompt.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Dev already accepts a password on the authenticated import endpoint. Open PR #3020 still submits an empty object. Check ordinary protected and unprotected flows plus the complete normal prototype handoff and direct entry. Recipient library persistence is a separate backend concern because public_import currently returns the owner resource ID after claiming a use. No new ADR is required for the existing password and navigation contracts.
The authenticated WebUI imports a protected resource using the password accepted for that token and server, sends an empty body for unprotected imports, suppresses a duplicate submission, invalidates Shared With Me after success, and allows retry after a transient failure. A server change requires fresh verification. The prototype entry consumes the matching password from volatile memory. Its public URL, browser history, session storage and local storage carry no password. Reload or direct entry allows manual input. Late verification or exchange cannot replace the current link or collaborator session.
At the original behavior four component regressions failed, and a delayed first exchange also erased a newer established session. On the final tree all 56 tests passed in 10 relevant suites. Two shipping Chromium journeys with controlled loopback HTTP each passed three consecutive times, including wrong-password recovery, keyboard import, prototype exchange and fresh entry on reload. Scoped TypeScript, ESLint and diff checks passed. TypeScript and Markdown only, so the patch has no Python for Bandit. Public Share uses the existing API contract and introduces no new architecture decision.
The owner specified a link to the owner resource that follows its access and revocation rules. TASK-15801 owns the backend recipient-library link, verified separately with two accounts. The preview and password changes here also apply to existing links.
Published for dev in https://github.com/rmusser01/tldw_server/pull/3809. The full WebUI TypeScript project also passed after generating Next route types.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The ordinary and prototype public share flows reuse one verified password with its token and server. Protected imports retry safely, the library refreshes on success and a prototype handoff is consumed in memory. Account-library persistence and revocation are tracked in TASK-15801.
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
