---
id: TASK-18614
title: Show a retryable state when the admin UI cannot verify a session
status: Done
labels:
- admin-ui
- auth
- bug
updated_date: 2026-12-29 18:59
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
admin-ui/middleware.ts treats a timeout, network error or 5xx from the /users/me check exactly like a rejected credential: a signed-in admin is redirected to /login and the false result is cached for 5 seconds. Seen as a likely cause of provider-keys.spec.ts ending on the sign-in page on a heavily loaded Mac during release 0.1.48 checks. Separate could-not-check from rejected, keep failing closed, and offer Retry instead of the sign-in page.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only a 401 or 403 from the backend check, or a failed local JWT check, sends the browser to /login
- [x] #2 A timeout, network error or other non-success answer shows a retryable session-unavailable page with a 503 status and never renders the protected page
- [x] #3 An inconclusive check is not cached, so the next request checks again
- [x] #4 Tests cover a slow backend and an unreachable backend, failing before the change and passing after
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This restores the intended fail-closed page check and changes no durable boundary; FastAPI still enforces API access.

The first attempt rewrote to a /session-unavailable route. It passed unit tests but looped on a real server addressed as 127.0.0.1, because Next.js normalises that host to localhost and then proxies the rewrite to itself. The middleware now answers with its own 503 page.

Red: the slow, unreachable, 404/429/5xx and uncached-retry cases were redirected to /login before the change.

Live check (production build, stub backend, Chromium): slow, dropped and 500 answers give 503 with Cache-Control no-store at the requested address; Retry returns 200 once the backend answers; 401 goes to /login; an in-app link during an outage lands on the retry page.

Kept as specified: only 401 and 403 count as signed out. The backend answers 400 for a deactivated user and 423 for an owner-locked account, so those sessions see the retry page, with access still blocked and Sign in again available.
Renumbered from TASK-18551, which PR #6098 also uses. The first commit message keeps the old number.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The admin UI middleware now separates valid, rejected and unavailable session checks. A timeout, network error or any answer other than success, 401 or 403 gives a 503 page with Retry and Sign in again at the requested address, is not cached and never lets the request in. Verified with 17 new middleware tests, the admin-ui unit suite, typecheck, lint and a browser check on a production build against a stub backend.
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
