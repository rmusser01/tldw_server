---
id: TASK-15877
title: Show hosted organization subscriptions and target billing actions to users
status: Done
labels:
- webui
- billing
- accessibility
references:
- https://github.com/rmusser01/tldw_server/pull/3848
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The hosted subscriptions endpoint returns organization IDs and names. The billing dashboard renders two blank user columns for these rows and opens per-user mutation dialogs without a user target.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The subscriptions table identifies the organization returned by the hosted API alongside its plan and status.
- [x] #2 Per-user controls are offered only for subscription rows carrying a valid user target and preserve the target for both mutations.
- [x] #3 Mounted regressions and authenticated Chromium against the hosted billing fixture verify the subscription workflow.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Independent follow-up to the WebUI organization audit. PR #3751 covers connection lifecycle and TASK-15875 covers missing hosted tables on OSS. ADR assessment: this consumes the existing hosted billing contract and existing action routes, with no new durable architecture decision.
The canonical FastAPI subscription response has id, org_id, org_name and plan data. The OSS route-table contract explicitly excludes per-user override and credit writes. Check each POST capability only for user-identity payloads from compatible deployments. Verify organization, missing identity and positive user-target cases.
On dev the three initial mounted regressions failed: organization identity was missing, a positive numeric user target had no subscriber label, and a GET-only override path still exposed the override button. Final verification: 42 mounted billing, admin client, row-key and capability tests passed across 7 files. Nine FastAPI hosted billing and OSS route-table contract tests passed. Scoped ESLint, repository pre-commit and git diff --check passed. Bandit applies to Python; the code changes are TypeScript only.
Authenticated Chromium used an isolated migrated SQLite database and the repository hosted billing fixture. The overview displayed 33.25 USD and one active subscription. The server and UI agreed on Organization 70123, Billing Browser Fixture, plan 92, active, and Read only. The live server advertised neither per-user mutation, the row had zero buttons and an incorrect credential returned 401. Mounted forms verified both writes against a simulated compatible user API. Separate OSS missing-schema fix: https://github.com/rmusser01/tldw_server/pull/3845.
Published https://github.com/rmusser01/tldw_server/pull/3848 against dev. TypeScript checked the affected page, client domain and mounted test with the workspace ambient declarations and Node types. A second authenticated Chromium run verified the final table and its zero row buttons.
When selected for the dev merge queue, integrated dev b10d669a67b3 and verified the generated OpenAPI fingerprint 3077d44332e4 and its committed path list. The dashboard keeps its connection identity key and passes the resolved canonical connection to the subscriptions tab. The OSS unavailable notice, read-only organization subscriptions, and per-user controls for supported POST operations are preserved. On the combined source head b5476b45af45, 36 mounted billing, row-key, admin client and capability tests passed, along with nine SQLite/API contract cases. The three touched TypeScript files passed scoped type checks. ESLint reported zero errors and no increase in warning counts over dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The subscriptions table displays the subscriber name, kind and ID. Organization rows are read-only. A user row must have a positive, safe user ID and an advertised POST operation before its plan override or grant-credits control is available.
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
