---
id: TASK-16544
title: 'Cookie lifecycle e2e: preserved-remote recheck fails after logout (single-user-cookie-lifecycle.spec.ts:655)'
status: To Do
labels:
- bug
- e2e
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The single-user cookie lifecycle e2e fails at apps/tldw-frontend/e2e/single-user-cookie-lifecycle.spec.ts:655: after logging out of a cookie session and pressing Recheck, the test expects an authenticated request to the preserved manual server within 15 s and gets none. Reproduced identically on untouched dev checkouts on 2026-12-16 and 2026-12-17 (dev 6aa66903be and 3f95571cfb eras) on a machine under heavy load; it is not caused by the config-service extraction (PR #4629). Found while verifying TASK-13526; tracked here because it is a product or test bug, not an architecture refactor.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 One instrumented run records, at the moment of failure, the settings form values, the requests the page sent to /api/v1/health, and localStorage tldwConfig.serverUrl, and the result is written to this task
- [ ] #2 The step passes locally three runs out of three
- [ ] #3 If a stale form value or a clobbered preserved server URL is confirmed, a unit test pins the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-16477: the creator could not read open PRs within its timeout and allocated an id that open PR 5822 already holds. TASK-16533 is one above the highest id on origin/dev (16476) and across every open PR, including the eleven whose file lists need paging (highest 16532, PR 5832).
Diagnosis, 2026-12-17: a static read of the code at dev 3f95571cfb, not an instrumented run. Every cause below is a hypothesis until the first acceptance criterion is met.
Why the step is fragile: in quickstart mode no store-driven request can reach the preserved remote fixture. The store's checkOnce rewrites and persists cfg.serverUrl to the WebUI page origin (apps/packages/ui/src/store/connection.tsx:713-731) and the request transport forces same-origin (apps/packages/ui/src/services/tldw/recipe-request-snapshot.ts:131-190). The only path that can satisfy the poll is the settings page's own direct cross-origin probe: testConnection reads the form values (apps/packages/ui/src/components/Option/Settings/tldw.tsx:625-661) and probeServerHealth fetches <serverUrl>/api/v1/health with the manual key (apps/packages/ui/src/components/Option/Settings/server-health-probe.ts:35-110).
Candidate 1 (most likely): at click time the form still holds cookie-era values, so the probe goes to the WebUI origin. Hydration after logout depends on loadConfig surviving its generation guard (tldw.tsx:215-241).
Candidate 2: checkOnce's quickstart rewrite replaces the preserved manual serverUrl with the page origin.
Candidate 3: under heavy machine load the probe fires after the 15 s poll (the probe's own fetch timeout is 10 s).
History: the step was added 2026-07-12 (dd61c4493067). Later changes on that path: dca4653ce90 (generation-guarded loadConfig), fd907edee80 (useSession branch in testConnection), 1c50e2b79ef (query-client replacement on account changes). The config-service extraction ff3051d21a6 (PR #4629) preserves behaviour on the traced paths, and the failure reproduces on dev without it.
Candidate fixes once the cause is confirmed: probe the configured server instead of the raw form draft; exempt non-cookie manual configs from the quickstart rewrite; or make the spec await the probe instead of racing a fixed poll.
PR #5832 now holds TASK-16533 and its RPG subtasks. Renumbered the unrelated cookie lifecycle follow-up for #5845. Its scope, open status and acceptance criteria are unchanged.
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
