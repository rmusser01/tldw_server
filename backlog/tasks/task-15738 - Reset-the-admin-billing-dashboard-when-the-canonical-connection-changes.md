---
id: TASK-15738
title: Reset the admin billing dashboard when the canonical connection changes
status: Done
labels:
- webui
- admin
- billing
references:
- TASK-15723.14
- TASK-15198
- TASK-15875
- TASK-15877
- https://github.com/rmusser01/tldw_server/pull/3751
- https://github.com/rmusser01/tldw_server/pull/3845
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up on TASK-15723.14. Keep capability discovery, runtime guards and tab data owned by the active billing connection. Preserve optimistic billing reads when schema discovery is unavailable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An unsupported server followed by a supported or unknown server immediately evaluates the new connection and uses its billing overview.
- [x] #2 Settled or late guards and child data from a previous connection cannot determine the new dashboard, including A to B to A.
- [x] #3 StrictMode, inline route-absence feedback, forbidden feedback and runtime fallback settle correctly on the current connection.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The shared OpenAPI cache and StrictMode replay already worked on 0cb8fe10f7 following 9c56497036 and 4400443b98 (TASK-15198). The billing page still retained the previous connection’s guards, capability and mounted child reads. The new regression suite produced eight failures and twelve passes against byte-identical dev sources. The three StrictMode controls passed there. At review time none of the 100 open PRs changed the dashboard, its tests or either route wrapper. The final dashboard suite passed all 20 tests. The eight directly related suites passed 66 tests. All 463 tests across the 62 Admin and adjacent suites passed with two Vitest workers and unchanged timeouts. The first default-concurrency run timed out in six unrelated Admin suites. Targeted shared-UI ESLint, TypeScript, the task normalizer and all four Backlog format CI tests passed. Bandit skipped the two TSX inputs because it parses Python. This change requires no API, configuration or documentation updates.
Implementation and verification are available in PR https://github.com/rmusser01/tldw_server/pull/3751 against dev.

Real Chromium exercised the published WebUI and a local FastAPI server using ordinary single-user admin authentication. An independent admin read returned 200 and an invalid key returned 401. With only the official OSS AuthNZ migrations, Overview, Subscriptions and Events each returned 500. TASK-15875 and PR #3845 corrected that behavior. All three now return 404 and the browser displays “Not available on this server”. With the repository’s hosted-schema fixture provisioned on that same running FastAPI server, all three returned 200. Overview displayed USD 33.25 and one active subscription. Subscriptions displayed the active plan-92 row and its creation date. The API identified organization 70123, Billing Browser Fixture. The published table showed blank user identity cells and per-user actions for that organization. TASK-15877 tracks the hosted row correction. All data was synthetic and local.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The billing dashboard creates fresh capability, guard and tab state for each resolved connection. Switching servers or credentials discards completed and pending state from the former connection. During connection resolution, the tabs remain visible and withhold reads. Once the connection is ready, the overview can load immediately even when OpenAPI discovery fails. Regression coverage includes delayed subscription denials and missing-route responses, A to B to A, a same-server API key change, and StrictMode.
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
