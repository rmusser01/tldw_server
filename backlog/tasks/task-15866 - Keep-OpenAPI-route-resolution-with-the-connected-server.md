---
id: TASK-15866
title: Keep OpenAPI route resolution with the connected server
status: Done
labels:
- webui
- api-client
- reliability
references:
- https://github.com/rmusser01/tldw_server/pull/3834
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the WebUI audit finding TASK-15723.322. Delayed OpenAPI path or resolution reads from a previous connection must not replace the current server’s supported paths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve the new server’s discovered paths and resolved candidates after a delayed success or failure on the old server.
- [x] #2 Deduplicate concurrent reads for the current server, allow retries after failure, and test both orderings through the client.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit source: TASK-15723.322 on PR #3732. ADR required: no. This repairs the existing connection-local client cache without changing the API or adding a persistence rule.
Verification: the four added regressions failed on dev, then passed alongside the TldwApiClient tests under the WebUI Vitest configuration (320/320). WebUI tsc --noEmit --incremental false, scoped ESLint and git diff --check passed. Bandit was invoked on the TS scope and reported no analyzable Python files. No API or documentation contract changed.
Implementation PR #3834 targets dev. Native Chromium verified an actual WebUI client changing between two loopback HTTP schema servers: each received exactly one GET, the older caller finished with the first route, and subsequent lookups and the path set contained the second route. CI found 1,457 impacted WebUI files, triggering its direct-test rule; all four directly changed tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Each server selection owns its OpenAPI path promise and resolved-route map. Callers from a previous selection can finish without publishing into the new selection. A temporary schema failure allows a subsequent lookup of the same route to retry.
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
