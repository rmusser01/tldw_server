---
id: TASK-15654
title: Keep cold-start chat and model discovery responsive
status: Done
labels:
- bug
- chat
- api
references:
- https://github.com/rmusser01/tldw_server/issues/3135
- https://github.com/rmusser01/tldw_server/pull/3632
- Docs/ADR/069-frontend-api-contract-package.md
- Docs/ADR/025-llm-provider-adapter-routing-and-overrides.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish the remaining cold-start catalog and startup discovery fixes around the existing server OpenAPI warm-up.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Model metadata degrades safely when provider policy cannot be read, retaining the credential enforcement boundary.
- [x] #2 The shared chat model catalog retries transient discovery failures and retains manual recovery.
- [x] #3 The live UX harness verifies fresh startup requests and first composer send without prewarming the API.
- [x] #4 Background startup skips the separate OpenAPI drift probe.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Existing decisions cover this fix. ADR-069 governs the OpenAPI contract artifacts and ADR-025 governs the LLM routing and provider policy boundary. The existing server lifespan prepares OpenAPI in a worker thread. The redundant startup drift probe was removed. Chat and clipper capability checks can fetch the schema on cache misses.
Verification passed for 220 focused backend tests, 71 shared UI tests, shared UI type checking, scoped ESLint, and the existing OpenAPI fingerprint and path union. Scoped Ruff and Bandit found zero new findings against dev.
The browser test reproduced an 8.82-second first model read before the MLX directory check moved ahead of the tokenizer import. Run issue-3135-cold-03 streamed a reply on the first send and measured a 1.19-second catalog read in server logs. One repeat reached the reply but hung in Playwright waiting for stream closure. A later repeat measured 6.26 seconds in Chromium while the host CPU was fully busy. The regression times the first rendered reply and compiles the HTML route before opening Chromium.
Run issue-3135-cold-06 was stopped after Next.js spent more than two minutes compiling the initial page on the loaded host. The runner stopped its isolated services. Live confirmation of the final timing test remains pending.
Rebased #3632 onto 10c80b7800. Replayed the cold-start changes with the current endpoint policy checks and catalog warnings. Fixed incorrect active counts (nine versus one), stale cloud defaults and loss of local entries on a signed-in key lookup outage. 169 backend and 66 UI tests passed. The #3491 combination passed 102 backend tests. The isolated #3135 Chromium scenario passed twice (cold3632a and cold3632b, 9.3s and 9.8s overall) with fresh Next builds, a loopback mock provider, no request interception, retries or skips, and healthy shutdown. The first streamed reply and startup requests met the five-second checks. Scoped ESLint passed, no new Ruff or Bandit findings. This was targeted verification, not a full UX qualification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Removed the redundant background schema probe and deferred MLX tokenizer loading until a local artifact exists. The catalog retries transient failures, offers manual refresh and keeps configured local models available during credential outages. The final Chromium cold-start test passed twice with the existing five-second budgets for initial requests and the first streamed reply.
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
