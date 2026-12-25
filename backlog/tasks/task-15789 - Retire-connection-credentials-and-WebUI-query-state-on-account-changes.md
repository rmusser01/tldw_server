---
id: TASK-15789
title: Retire connection credentials and WebUI query state on account changes
status: Done
labels:
- webui
- auth
- cache
references:
- https://github.com/rmusser01/tldw_server/pull/3802
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve connection and account ownership when an operator changes the configured server or switches principals. Current dev already isolates Kanban, but a connection Save retains previous multi-user session fields and the shared WebUI query context retains personal integration data after logout. Separate synthetic storage and query-cache assertions reproduced both on 99bb66c1ae.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Saving a different configured server or auth mode retires the previous session before publishing the new configuration. Ordinary same-authority changes preserve the session; a pending old refresh cannot restore it.
- [x] #2 Protected query consumers use a fresh context after an account, server or organization boundary. A delayed old read cannot publish into the new context, and a same-identity refresh preserves useful data.
- [x] #3 Mount the shipping WebUI provider and check the established Kanban scope, readiness behavior and ordinary settings controls with synthetic fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-15723.301 and TASK-15723.303 from #3732. Kanban independently landed owner-scoped reads in eb0c8c9e52. The audited storage and logout assertions failed on 99bb66c1ae while 127 existing settings, auth and Kanban tests passed. Checked changed paths for all 147 open PRs and inspected the directly overlapping snapshots.
The connection client now discards inherited session fields on a changed normalized origin or authentication mode. The shared WebUI and extension provider replace their query client on principal, server and organization changes. Same-principal token rotation preserves fresh reads. The acknowledged first connection retains the first-run composer, and a retired settings form ignores its own completed work.
Verified separately on dev and on the fix with synthetic settings and ordinary logout callers. Final results were 309 shared tests, 98 WebUI tests, 8 direct-client consumer tests and 2 independent red-to-green tests. Two Chromium journeys exercised the shipped Settings and Integrations routes with controlled loopback HTTP and a real cross-tab storage event. The changed-scope TypeScript projects passed and ESLint added no errors or warnings. The touched files are TypeScript and TSX. Bandit found no applicable Python source.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Saving another API origin or auth mode now retires the previous session. Mounted, inactive and delayed query results are isolated across account, server and organization changes. The settings re-login, normal token rotation, first-run draft handling and existing scoped Kanban behavior were independently verified.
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
