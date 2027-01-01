---
id: TASK-15771
title: Exercise the shipping Flashcards wrapper from the WebUI page and extension
  options route
status: Done
labels:
- webui
- extension
- testing
references:
- TASK-15723.13
- TASK-13950.44
- TASK-12103
- apps/tldw-frontend/__tests__/extension/option-flashcards.shared-workspace.test.tsx
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address the independently reproduced Flashcards false pass in TASK-15723.13. The parity guard reads a runtime-unused mirror while both clients load the shared Flashcards wrapper. Link the remaining mirror migration to existing TASK-13950.44.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The WebUI guard checks the actual Next Flashcards page and the extension options /flashcards registration, including the shared workspace, layout and route boundary.
- [x] #2 A blank shared wrapper or a broken client route fails the relevant check, and an unused mirror edit no longer affects it.
- [x] #3 The other mirror consumers and the existing retirement task are documented so this narrow correction can be reviewed independently.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The Next /flashcards page dynamically imports the shared option-flashcards wrapper. The WXT options entry loads the shared OptionsApp, then OptionsRouteShell and DeferredOptionsRoute. The deferred dispatcher resolves /flashcards through the shared registry. The new mounted tests execute both client paths and exercise the shared layout, workspace and real RouteErrorBoundary. On 99bb66c1ae, the old guard passed with a blank shared wrapper and failed when only the mirror was blank. Against the replacement guard, a blank shared wrapper fails all four cases. Blanking the Next page fails only its two cases. Removing the extension registration fails only its two cases. A blank mirror passes all four. All 245 neighboring assertions in 25 suites passed. Scoped ESLint and TypeScript semantic checks using the existing Vitest router alias passed. Bandit found no Python inputs. Current dev has 64 route mirror code files, 64 same-named shared files and 61 pairs that differ by bytes. Thirty test files explicitly reference the mirror. Whole-tree removal and remaining test migrations belong to TASK-13950.44. No current PR edited either Flashcards guard path among 129 checked heads.
The full WebUI package typecheck also passed using its documented 8 GiB Node heap after hydrating the pre-existing shared Playwright fixtures in this sparse worktree. Test setup, dependencies and runtime code are unchanged.
Submitted to dev in PR #3778 (https://github.com/rmusser01/tldw_server/pull/3778). TASK-13950.44 retains the remaining mirror consumers.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced the source-string guard with four mounted checks. Both shipping clients render the Flashcards workspace inside the shared layout and identify it through the genuine route error boundary. Independent mutations verify both client registrations and distinguish the active wrapper from the runtime-unused mirror. The broader legacy-tree migration remains tracked by TASK-13950.44.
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
