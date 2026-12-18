---
id: TASK-16173
title: Align standalone admin webhook browser fixtures with server contracts
status: Done
labels:
- admin-ui
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Align the standalone admin webhook browser fixtures with the current server contract. Exercise the real local receiver under the default outbound policy and verify the mocked lifecycle, including recovery after a lost rotation response.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The real-JWT Chromium scenario registers and delivers to a disposable loopback receiver under the standard outbound policy.
- [x] #2 The full standalone browser projects clearly report mode-specific skips and pass their applicable workflows.
- [x] #3 The complete mocked Chromium project runs the webhook lifecycle with the versioned event catalog and paginated directory returned by the server.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Supplemental verification for admin audit PR #4497. Recorded the HTTP 422 and the local audit outcome for the rejected destination. Production webhook and outbound policy files are identical to dev. ADR assessment: browser fixture selection only.
Tracked in PR #4497. Renumbered before first commit after checking all open pull requests.
The real JWT browser registered the loopback endpoint, exercised its signing-secret and incident-delivery flows, inspected delivery history and removed the endpoint. Across all 17 real-backend spec files, JWT passed 33 applicable cases and skipped one single-user scenario. API-key mode passed nine and skipped 25 JWT-only scenarios. README documents port 8080. The change touches the TypeScript fixture and its documentation.
The full mocked Chromium run passed nine workflows and stopped at the webhook event selector. The mock returned API version 1 and two out-of-order events. The real endpoint and the client agree on version 2026-07-01 and six ordered events. The shared mock also missed the paginated organization request.
The mocked test uses the versioned six-event catalog and returns disposable rotation values in the server’s hexadecimal format. The shared organization fixture now serves the paginated directory request. All ten Chromium smoke scenarios passed, including retrying and recovering a rotation after its response was lost.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The real JWT webhook test registered and delivered to a permitted loopback receiver on port 8080. Both real-backend projects passed all applicable cases (33 JWT and 9 API-key). All 10 mocked Chromium cases passed with the versioned event catalog, valid synthetic rotation values and paginated organization directory. PR #4497.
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
