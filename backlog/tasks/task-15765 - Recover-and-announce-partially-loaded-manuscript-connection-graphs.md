---
id: TASK-15765
title: Recover and announce partially loaded manuscript connection graphs
status: Done
labels:
- webui
- manuscripts
- accessibility
references:
- TASK-15723.406
- TASK-15723.407
- TASK-15732
- https://github.com/rmusser01/tldw_server/pull/3743
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The manuscript Connection Web currently treats failed reads as successful empty data. It omits relationship failures on a populated graph and its pending spinner is silent. Repair the shipping analysis modal using the canonical list handling already present on PR 3743.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening a pending graph produces one localized announcement. Successful empty, populated and failed results remove the pending status.
- [x] #2 Distinguish denied and unavailable sources, retain verifiable graph nodes on partial failures, and let keyboard retry refetch failed graph sources without duplicating successful reads.
- [x] #3 Keep sources and graph instances scoped to the current manuscript and connection while retrying, switching accounts or changing projects. Verify through the mounted shipping graph and current API contract.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan: trace graph authority and list envelopes, reproduce total/partial failure and pending announcements, implement owner-aware recovery, then verify through mounted and browser workflows. The existing feedback primitives and authority snapshots apply. ADR assessment: no new durable architecture rule.
On dev 99bb66c1ae and PR 3743 at 5738f2d7fb, the graph treated three failed requests as a successful empty manuscript. A relationship failure was invisible, pending reads had no accessible status, and Cytoscape threw when an edge referred to a character whose list was denied. The open-PR file census covered 122 heads, including the existing array normalization fix. No other graph repair was found.
The three reads now share the verified current account and project, abort on replacement, and retain separate cache keys. The client recognizes the existing GET for the project relationship list when using that account snapshot. Normal server authorization and the existing write restrictions still apply. Graph feedback names missing data, shows only verified nodes and edges, and retries transient failed sources from the keyboard. The loading label uses the existing common translation across 18 locales, including during reconnect and revalidation. No new ADR or server API change was required.
The frozen WebUI dependency tree (Vitest 4.0.18 and jsdom 28.1.0) passed 902 tests in 75 files, including 14 new mounted graph cases and the existing transport policy suites. The Writing API integration suite passed all 24 FastAPI and SQLite cases. Native Chromium opened the real Analysis menu with synthetic authenticated records, recovered from three 503s, refetched only the failed relationship to display three nodes and one edge, retained the permitted world node on 403, and opened a second empty manuscript. Failures were injected at the network boundary. Successful reads came from the live server. Account replacement and late replies were covered in the mounted graph tests.
Scoped TypeScript passed. ESLint found zero errors and five existing explicit-any warnings on unchanged test lines in background-proxy.web-refresh.test.ts. The duplicate-ID check and whitespace validation passed. Bandit found no Python source in the touched TypeScript scope. An older reused jsdom 27.4.0 installation produced 10 unrelated fixture failures on both the base and working tree. All of those cases passed with the project lockfile.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connection Web announces loading, distinguishes a genuinely empty manuscript from missing or inaccessible data and lets the reader retry failed sources while continuing to view the available graph. Switching manuscripts or accounts retires the previous reads and graph.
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
