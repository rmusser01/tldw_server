---
id: TASK-45.44.13.26
title: Finish Shared With Me design-system feedback
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish the Shared With Me scope of https://github.com/rmusser01/tldw_server/issues/1670. Migrate feedback on the live shared route, remove the shadowed unused folder implementation, and retire exactly its active exception. Do not adopt or alter the separate workspace draft.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared loading, error, and empty feedback on the live route and preserve the data, actions, and visible error and empty copy.
- [x] #2 Remove only the unreferenced duplicate component and its exception; verify the existing route still resolves to SharedWithMe.tsx.
- [x] #3 Record focused tests, browser evidence, the exact guard delta, and interaction with the separate workspace draft.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Review follow-up: publish the initial translated loading message through the already-mounted AppShell live announcer, rather than mounting the region and message together. The new test fails against the first migration and passes with the fix. All 64 focused tests pass; the full guard report is unchanged. Playwright verified the app-shell announcement and visible loading and empty feedback at 1440x900 and 390x844.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The live Shared With Me route uses shared LoadingState, Alert, and EmptyState and keeps its existing query, Open and Clone actions, and error and empty copy. TypeScript resolution confirms the route and both suites still use SharedWithMe.tsx after removing the shadowed folder module. The guard reports long-tail 5 blocked / 1 active / 0 stale before and 5 / 0 / 0 after; repository 62 / 15 / 19 to 62 / 14 / 19 with the same 62 blockers causing exit 1. The three state tests failed against the legacy implementation, then all 64 focused tests passed. The actual WebUI /shared route rendered loading and empty states at 1440x900 and 390x844 with mocked API data, no horizontal overflow, and no page errors. The changed files had no TypeScript diagnostics; the package-wide typecheck still reports errors elsewhere. The detector and git diff --check passed. The baseline deletion merges with all pending design-system baseline PRs; draft #3020 remains untouched and should retain the shared feedback when its independently rewritten route is reconciled. Bandit not applicable: no Python code changed.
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
