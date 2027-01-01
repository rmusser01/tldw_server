---
id: TASK-15769
title: Run the WebUI integration command against its own terminating test suite
status: Done
labels:
- webui
- testing
- tooling
references:
- TASK-15723.12
- Helper_Scripts/tests/run-frontend-integration.test.mjs
- https://github.com/rmusser01/tldw_server/pull/3777
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address TASK-15723.12. The primary WebUI package invokes the shared integration helper, which always changes to admin-ui and can report success without running the WebUI suite. Keep direct admin and backend workflows compatible.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Invoking the primary package integration command runs the WebUI test suite once in its own package and returns its exit code.
- [x] #2 Standalone admin invocations, optional backend tests, readiness, startup and cleanup retain their established behavior.
- [x] #3 A fast controlled CLI regression verifies distinct WebUI and admin assertions, flag forwarding and failures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
On dev 99bb66c1ae, the WebUI Bun and npm package commands ran an admin-only assertion. Both failed the new regression while all three standalone/backend controls passed. The same five tests passed after the fix. The controlled backend covers reuse, readiness and provider fallback, Uvicorn and Compose ownership, keep-backend, frontend exit 23 and pytest exit 31. The Node helper suites passed 34/34. In temporary package copies with unchanged Vitest configurations, the documented Bun command ran 19 real WebUI router assertions and the root admin command ran 37 provider catalog assertions. Only backend readiness was stubbed for those package runs. Bash and Node syntax checks and git diff --check passed. The changed executable sources are Bash and JavaScript, outside Bandit’s Python AST scope.
Submitted to dev in PR #3777. The standalone admin and primary WebUI canaries exercise the documented entry points. ADR review found no new architecture rule.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The integration helper selects the WebUI package’s terminating test:run when called from that package, forwards the invoking package manager, and retains the standalone admin command from the repository root. The WebUI guide explains both invocations.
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
