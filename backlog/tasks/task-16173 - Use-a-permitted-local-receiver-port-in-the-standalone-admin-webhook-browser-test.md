---
id: TASK-16173
title: Use a permitted local receiver port in the standalone admin webhook browser
  test
status: Done
labels:
- admin-ui
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The full real-JWT suite binds its webhook receiver to an arbitrary ephemeral port. Both the repository default and the active outbound policy reject that port at registration. Exercise the webhook lifecycle on the isolated loopback receiver using an existing default permitted port.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The real-JWT Chromium scenario registers and delivers to a disposable loopback receiver under the standard outbound policy.
- [x] #2 The full standalone browser projects clearly report mode-specific skips and pass their applicable workflows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Supplemental verification for admin audit PR #4497. Recorded the HTTP 422 and the local audit outcome for the rejected destination. Production webhook and outbound policy files are identical to dev. ADR assessment: browser fixture selection only.
Tracked in PR #4497. Renumbered before first commit after checking all open pull requests.
The real JWT browser registered the loopback endpoint, exercised its signing-secret and incident-delivery flows, inspected delivery history and removed the endpoint. Across all 17 real-backend spec files, JWT passed 33 applicable cases and skipped one single-user scenario. API-key mode passed nine and skipped 25 JWT-only scenarios. README documents port 8080. The change touches the TypeScript fixture and its documentation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Bound the disposable browser-test receiver to loopback port 8080, which the default webhook policy permits. Verified the full webhook lifecycle and both real-backend Chromium projects. PR #4497.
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
