---
id: TASK-15724
title: Repair keyboard recovery and membership controls in the organization WebUI
status: Done
labels:
- webui
- admin
- audit
references:
- TASK-15723.501
- TASK-15723.504
- TASK-15723.505
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Deliver the organization roster recovery and membership contract fixes from PR #3732 (TASK-15723.501, .504 and .505) on a separate dev branch. Local WebUI evidence shows lost focus after a successful scoped Retry and no recovery from a route-wide denial. The canonical membership roles and returned fields also differ from the displayed controls.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both rosters clear denied data, permit keyboard recovery after permission is restored, and keep focus on a meaningful control. Continued directory denial keeps protected rows hidden.
- [x] #2 All four role controls accept only supported API roles. Canonical member rows render real user identities and organization join dates with legacy compatibility.
- [x] #3 Focused regressions pass and keep scope changes, denied states, and paging intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. These corrections consume the existing membership API and retain the established authority boundary. ADR-085 governs membership writes. The three stages are regression reproduction, UI correction, and verification on the receiving dev branch.
The real WebUI and local FastAPI returned canonical organization envelopes in four Chromium scenarios. For both rosters, the API-key tests sent a rejected key on one scoped GET to obtain a real 401, then one Tab and Enter restored the row and focus to Refresh. The PostgreSQL JWT tests signed in using the form, revoked the same principal’s role through the supported admin endpoint, then observed nested and directory 403 responses. While denied, Enter issued one directory-only GET. After role restoration, Enter refetched the directory and expanded selection, restored the authorized member and focused Refresh without reloading. No JWT responses or headers were substituted. PostgreSQL used the team serialization from PR #3736.
24 component tests passed, including initial denial, successful empty states, stale rows, repeated denial, keyboard recovery, all four add/update selectors and submitted roles, dates, optional identities and pagination. All four Pydantic schemas accepted owner/admin/lead/member and rejected viewer. Scoped TypeScript and ESLint passed. Package-wide TypeScript still reports missing unrelated optional test dependencies and pre-existing Watchlists fixture diagnostics. No Python implementation changed. ADR-085 continues to govern writes.
Published for review in https://github.com/rmusser01/tldw_server/pull/3740.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Organization and team memberships now recover locally when the directory remains accessible. Directory-wide denials keep protected rows hidden and offer a keyboard retry that restores the authorized selection. The four role controls and member identity columns use the fields and roles the API supports.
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
