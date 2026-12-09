---
id: TASK-15875
title: Report unavailable admin billing when the hosted schema is absent
status: Done
labels:
- billing
- webui
- api
references:
- TASK-15738
- TASK-15723.14
- TASK-15723.323
- TASK-15877
- https://github.com/rmusser01/tldw_server/pull/3751
- https://github.com/rmusser01/tldw_server/pull/3845
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A fully migrated self-hosted SQLite installation advertises /api/v1/admin/billing but Overview, Subscriptions and Events each return HTTP 500. The official AuthNZ migrations deliberately omit hosted billing tables. Use the existing unavailable response for this capability and preserve supported subscription reads and authorization.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An authorized request for optional billing on a fresh OSS schema receives the established unavailable response rather than a database error; ordinary authorization still applies.
- [x] #2 A provisioned hosted billing schema continues to return truthful data and unrelated database errors stay visible.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced a 500 response with the mounted FastAPI regression and with real Chromium on the published WebUI. The authorized OSS profile had all official AuthNZ migrations. Each of the three reads failed because the hosted billing tables were absent.

The router checks its admin role before looking up the optional dashboard relations in SQLite or PostgreSQL. When none exist, it returns the existing 404 unavailable response. When the hosted schema is partially present, working independent reads still succeed and damaged queries surface operational errors. The governing deployment boundary remains the retired public billing migrations. No new ADR is required.

With the fix, Chromium displayed “Not available on this server” on OSS. All three reads returned 404. The same live FastAPI process then picked up the repository hosted-schema fixture with one synthetic subscription. All three reads returned 200. Overview showed USD 33.25 and one active subscription, and Subscriptions displayed the active plan-92 row. The independent admin endpoint returned 200 and an invalid API key returned 401. No external payment provider was involved. TASK-15877 tracks the separate hosted organization identity and action mismatch.

All 248 Billing tests passed across SQLite and an isolated official PostgreSQL 18 fixture. The PostgreSQL availability case independently passed twice and detected hosted provisioning after startup on the same pool. The focused Billing/Admin matrix passed 21 cases and all four Backlog ratchet tests passed. Ruff and bytecode compilation passed. Bandit reported zero findings on both changed production modules and on the test module with pytest assertions excluded.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Admin billing reads return 404 to authorized administrators on an OSS-only schema. Provisioned deployments continue to serve their data, and broken partial schemas retain independent reads and operational error reporting.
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
